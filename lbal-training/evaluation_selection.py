"""Evaluation-only draft audit. Rates count legal decision opportunities, not slots."""
from collections import Counter,defaultdict
from training_workers import Actor,draft_band
from pure_items import CATALOG


class SymbolSelection:
    def __init__(self):
        self.counts=defaultdict(Counter)
        self.actions=Counter()
        self.by_size=defaultdict(Counter)

    def observe(self,obs,action):
        if obs['decision_context']['offer_kind']!='symbols':return
        if action not in ('skip','reroll') and not action.startswith('pick:'):return
        cards=[c for c in obs['cards'] if c['selectable']]
        offered=Counter(c['type'] for c in cards)
        chosen=next((c['type'] for c in cards if action==f"pick:{c['slot']}"),None)
        forced=sum(a in ('skip','reroll') or a.startswith('pick:') for a in obs['actions'])==1
        band=draft_band(obs)
        if band:self.by_size[band]['pick' if chosen else action]+=1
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
        return dict(version=1,denominator='Legal symbol decision opportunities; duplicate slots count once per symbol per decision. Each reroll creates a new opportunity. Unseen symbols have null rates.',actions=dict(self.actions),by_size=dict(self.by_size),by_rarity=dict(groups))


class SelectionActor(Actor):
    """Includes folded forced picks without changing training actors or RNG."""
    def __init__(self,seed,config,audit):
        super().__init__(seed,config);self.selection_audit=audit

    def _step(self,action):
        self.selection_audit.observe(self.obs,action)
        if self.board_net is not None and self.obs['decision_context']['offer_kind']=='items':
            from pure_controls import BOARD_ITEMS
            for card in self.obs['cards']:
                name=card['type']
                if card['selectable'] and name in BOARD_ITEMS:
                    self.device_stats[name]['offered']+=1
                    self.device_stats[name]['picked']+=int(action=='pick:'+str(card['slot']))
        return super()._step(action)

    def step(self,action,plan):
        stats=self.device_stats
        removal_stats=self.removal_stats
        row=super().step(action,plan)
        if 'removal_decision' in row:
            band,removed=row['removal_decision']
            removal_stats[band]['n']+=1;removal_stats[band]['removed']+=int(removed)
        if row['done'] and removal_stats:row['episode']['removal_by_size']=dict(removal_stats)
        for item,move in row.get('board_events',()):
            stats[item]['skipped' if move=='board_skip' else 'played']+=1
        if row['done'] and self.board_net is not None:row['episode']['board_by_item']=dict(stats)
        return row

    def reset(self,plan):
        self.device_stats=defaultdict(Counter)
        self.removal_stats=defaultdict(Counter)
        # Actor.step eagerly resets after terminal; exclude that unused episode.
        audit=self.selection_audit
        self.selection_audit=SymbolSelection()
        try:return super().reset(plan)
        finally:self.selection_audit=audit


def board_report(episodes,field='board_by_item'):
    totals=defaultdict(Counter)
    for ep in episodes:
        for name,counts in ep.get(field,{}).items():
            totals[name].update(counts)
    return {name:dict(c) for name,c in totals.items()}
