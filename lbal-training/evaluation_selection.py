"""Evaluation-only draft audit. Rates count legal decision opportunities, not slots."""
from collections import Counter,defaultdict
from training_workers import Actor
from pure_items import CATALOG


class SymbolSelection:
    def __init__(self):
        self.counts=defaultdict(Counter)
        self.actions=Counter()

    def observe(self,obs,action):
        if obs['decision_context']['offer_kind']!='symbols':return
        if action not in ('skip','reroll') and not action.startswith('pick:'):return
        cards=[c for c in obs['cards'] if c['selectable']]
        offered=Counter(c['type'] for c in cards)
        chosen=next((c['type'] for c in cards if action==f"pick:{c['slot']}"),None)
        forced=sum(a in ('skip','reroll') or a.startswith('pick:') for a in obs['actions'])==1
        self.actions['decisions']+=1
        self.actions['forced_decisions']+=forced
        self.actions['picked' if chosen else action]+=1
        for symbol,slots in offered.items():
            row=self.counts[symbol]
            row['offered']+=1
            row['offered_slots']+=slots
            row['picked']+=symbol==chosen
            row['forced_offered']+=forced
            row['forced_picked']+=forced and symbol==chosen
            row['rerolled']+=action=='reroll'
            row['skipped']+=action=='skip'

    def report(self):
        groups=defaultdict(list)
        for symbol,meta in CATALOG['symbols'].items():
            c=self.counts[symbol]
            row=dict(symbol=symbol,**{k:c[k] for k in ('offered','offered_slots','picked','forced_offered','forced_picked','rerolled','skipped')})
            row['pick_rate']=c['picked']/c['offered'] if c['offered'] else None
            n=c['offered']-c['forced_offered']
            row['optional_pick_rate']=(c['picked']-c['forced_picked'])/n if n else None
            groups[str(meta['rarity'])].append(row)
        for rows in groups.values():rows.sort(key=lambda r:(-r['picked'],-r['offered'],r['symbol']))
        return dict(version=1,denominator='Legal symbol decision opportunities; duplicate slots count once per symbol per decision. Each reroll creates a new opportunity. Unseen symbols have null rates.',actions=dict(self.actions),by_rarity=dict(groups))


class SelectionActor(Actor):
    """Includes folded forced picks without changing training actors or RNG."""
    def __init__(self,seed,config,audit):
        super().__init__(seed,config);self.selection_audit=audit

    def _step(self,action):
        self.selection_audit.observe(self.obs,action)
        return super()._step(action)

    def reset(self,plan):
        # Actor.step eagerly resets after terminal; exclude that unused episode.
        audit=self.selection_audit
        self.selection_audit=SymbolSelection()
        try:return super().reset(plan)
        finally:self.selection_audit=audit
