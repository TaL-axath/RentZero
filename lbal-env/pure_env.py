"""Scene-free Floor 1-20 decision loop with optional landlord combat.

No Godot process. Catalog items include player controls and board decisions.
Rewards are sparse terminal wins. Raw observations include queued-contract
diagnostics; StateEncoder masks their unrevealed identities for policy inputs.
"""
from collections import deque
from copy import deepcopy
from dataclasses import asdict,replace,fields
from functools import lru_cache


@lru_cache(maxsize=32)
def _record_fields(cls):
    return tuple(field.name for field in fields(cls))


def _record_snapshot(record):
    """Copy scalar records cheaply; retain asdict semantics for nested fields."""
    result={name:getattr(record,name) for name in _record_fields(type(record))}
    if any(type(value) not in (str,int,float,bool,type(None)) for value in result.values()):
        return asdict(record)
    return result
from pure_logic import BASE, Symbol, PureRun, RENTS_FLOOR1
from pure_items import Item, SUPPORTED,DATA,consume_items
from pure_draft import ForcedQueue, draw_offer, rent_guarantees, EXCLUDED_ITEMS


class PureDecisionEnv:
    def reset(self, seed=0, unlocked=False, floor=1, bossfight=None):
        self.run=PureRun(seed,floor,unlocked if bossfight is None else bossfight)
        self.unlocked=unlocked
        self.forced=ForcedQueue()
        self.revision=0
        self.just_added_items=set()
        self.credit_essence_bonus=False
        self.credit_end_items=set()
        self.pillow_rare=self.pillow_very_rare=0
        self.board_queue=[];self.board_multipliers=[]
        self.pending=deque()
        self.resume_phase='spin'
        self.offer=None
        self.rarity_multiplier=1.0
        self.taken={'cat','flower','pearl','cherry'}
        self.passed={'coin'}
        self.recently_destroyed={}
        self._destroyed_cursor=0
        return self.observe()

    def _symbol_count(self):
        mirrors=sum(i.count for i in self.run.items if i.type in ('shattered_mirror','shattered_mirror_essence') and not i.disabled)
        count=3-mirrors-int(self.run.boss.rules.has(30))
        for item in self.run.items:
            if item.type=='credit_card' and (not item.disabled or item.type in self.credit_end_items) and item.saved_value==0 and item.type not in self.just_added_items:count+=DATA[item.type]['values'][1]*item.count
        if self.credit_essence_bonus or any(i.type=='credit_card_essence' and not i.disabled and i.type not in self.just_added_items for i in self.run.items):count+=DATA['credit_card_essence']['values'][0]
        return max(0,count)

    def _queue_symbol(self, post_rent=False,force_pick=False):
        constraint=self.forced.take(self._symbol_count())
        constraint['_source']='post_rent' if post_rent else 'normal'
        if force_pick:constraint['force_pick']=True
        if post_rent:
            for rarity in rent_guarantees(self.run.rent_paid):
                if len(constraint['forced_rarity'])>=self._symbol_count():break
                constraint['forced_rarity'].append(rarity)
        self.pending.append(('symbols',constraint))

    def _next_offer(self):
        destroyed=self.run.persistent.get('destroyed_items',[])
        for t in destroyed[self._destroyed_cursor:]:self.recently_destroyed[t]=3
        self._destroyed_cursor=len(destroyed)
        self.offer=None
        if not self.pending:
            self.run.phase=self.resume_phase;self.resume_phase='spin'
            return
        kind,constraint=self.pending.popleft()
        if kind=='fine_print':
            self.run.boss.activate(self.run)
            return self._next_offer()
        self.run.phase='choose_symbol' if kind=='symbols' else 'choose_item'
        owned=[s.type for s in self.run.inventory] if kind=='symbols' else [i.type for i in self.run.items]
        from pure_draft import symbol_rarity_overrides
        overrides=symbol_rarity_overrides(self.run.items,self.run.persistent)
        if constraint.get('forced_group')=='passed':constraint['passed']=sorted(self.passed)
        cards=list(constraint['fixed_cards']) if 'fixed_cards' in constraint else draw_offer(self.run.rng,kind=kind,rent_paid=self.run.rent_paid,
                         multiplier=self.rarity_multiplier if kind=='symbols' else 1,
                         forced=constraint,owned=owned,unlocked=self.unlocked,
                         recently_destroyed=self.recently_destroyed,
                         rarity_overrides=overrides if kind=='symbols' else {},
                         count=self._symbol_count() if kind=='symbols' else 3)
        self.offer=dict(kind=kind,cards=cards,constraint=constraint,source=constraint.get('_source','effect'))
        if kind=='symbols':self.passed.update(t for t in cards if t not in self.taken)

    def _pizza_offer(self):
        item=next((i for i in self.run.items if i.type=='frozen_pizza' and not i.disabled and i.saved_value>=2),None)
        if item:
            self.run.items[self.run.items.index(item)]=replace(item,saved_value=0)
            self._queue_symbol()

    def _choices(self):
        """Build legal choices without copying the complete game observation."""
        run=self.run
        from pure_controls import item_actions,board_actions
        actions=[];cards=[]
        if run.phase=='board_modify':return board_actions(self),[]
        if self.offer:
            symbol=self.offer['kind']=='symbols'
            for index,t in enumerate(self.offer['cards']):
                reason=None
                if not symbol and t in EXCLUDED_ITEMS:reason='excluded_by_training_scope'
                elif t not in (BASE if symbol else SUPPORTED):reason='rule_not_implemented'
                cards.append(dict(type=t,slot=index,selectable=reason is None,blocked_reason=reason))
                if reason is None:actions.append(f'pick:{index}')
            if not self.offer['constraint'].get('force_pick') or not cards:actions.append('skip')
            if symbol and run.resources['rerolls']>=1+int(run.boss.rules.has(24)):actions.append('reroll')
        elif run.phase=='spin':
            actions.append('spin')
            if run.resources['removals']>=1+int(run.boss.rules.has(25)):
                actions.extend(f'remove:{i}' for i,s in enumerate(run.inventory) if run.boss.rules.removable(s.type))
        elif run.phase=='rent_due':
            actions.append('pay_rent' if run.coins>=run.rent else 'give_up')
        actions.extend(item_actions(self))
        return actions,cards

    def observe(self):
        run=self.run
        actions,cards=self._choices()
        terminal=run.phase in ('game_over','executed','won')
        return dict(revision=self.revision,phase=run.phase,terminal=terminal,
                    truncated=False,won=run.phase=='won',floor=run.floor,boss=dict(active=run.boss.active,hp=run.boss.hp,max_hp=run.boss.max_hp,fine_print=__import__('copy').deepcopy(run.boss.fine_print),queued=__import__('copy').deepcopy(run.boss.queued)),coins=run.coins,spins=run.spins,
                    rent_paid=run.rent_paid,rent=None if terminal and run.phase!='game_over' else run.rent,
                    spins_left=run.spins_left,resources=dict(run.resources),cards=cards,actions=actions,
                    history={k:list(v) for k,v in run.history.items()},
                    persistent=__import__("copy").deepcopy(run.persistent),
                    symbols=[_record_snapshot(s) for s in run.inventory],items=[_record_snapshot(i) for i in run.items],
                    decision_context=deepcopy(dict(unlocked=self.unlocked,bossfight=run.bossfight,
                        resume_phase=self.resume_phase,rarity_multiplier=self.rarity_multiplier,
                        offer_kind=self.offer['kind'] if self.offer else None,
                        offer_constraint=self.offer['constraint'] if self.offer else {},
                        offer_source=self.offer.get('source','effect') if self.offer else None,
                        forced_queue=self.forced.groups,pending_choices=list(self.pending),
                        recently_destroyed=self.recently_destroyed,taken=sorted(self.taken),passed=sorted(self.passed),
                        symbol_count=self._symbol_count(),
                        just_added_items=sorted(self.just_added_items),credit_essence_bonus=self.credit_essence_bonus,credit_end_items=sorted(self.credit_end_items),
                        pillow_rare=self.pillow_rare,pillow_very_rare=self.pillow_very_rare,
                        board_items=list(self.board_queue),board_multipliers=deepcopy(self.board_multipliers),
                        board=[dict(position=j,inventory_index=i,symbol=_record_snapshot(run.inventory[i]) if i is not None else _record_snapshot(Symbol('empty'))) for j,i in enumerate(run.pending_spin['mapping'])] if run.phase=='board_modify' else [],
                        token_costs=dict(reroll=1+int(run.boss.rules.has(24)),removal=1+int(run.boss.rules.has(25))),
                        boss_counter=run.boss.counter,boss_available=run.boss.available,
                        stolen_symbols=run.boss.stolen_symbols,stolen_items=run.boss.stolen_items)),
                    coverage_restricted=False,board_sampling='original_reels',
                    blocked_candidates=sum(not c['selectable'] for c in cards))

    def step(self, action, *, revision=None):
        if revision is not None and revision!=self.revision:raise ValueError('Stale observation')
        if action not in self._choices()[0]:raise ValueError('Illegal action')
        run=self.run
        coins_before=run.coins
        destroyed_before=len(run.persistent.get('destroyed_items',[]))
        if action.startswith('toggle:'):
            index=int(action.split(':')[1]);item=run.items[index]
            run.items[index]=replace(item,disabled=not item.disabled,
                saved_value=len(run.history['destroyed']) if item.type=='void_portal' and item.disabled else item.saved_value)
        elif action.startswith('use:'):
            from pure_controls import use_item
            use_item(self,int(action.split(':')[1]))
        elif action=='give_up':run.phase='game_over'
        elif run.phase=='board_modify':
            from pure_controls import modify_board
            modify_board(self,action)
            if not self.board_queue:
                result=run.complete_spin(board_multipliers=self.board_multipliers)
                self._after_spin(result,self._spin_before)
        elif action=='spin':
            before={i.type for i in run.items}
            self.just_added_items.clear()
            self.credit_essence_bonus=any(i.type=='credit_card_essence' and not i.disabled for i in run.items)
            from pure_controls import start_board
            if start_board(self):
                self._spin_before=before;run.prepare_spin();result=None
            else:result=run.spin()
            if result is not None:self._after_spin(result,before)
        elif action=='pay_rent':
            self._pay_rent()
        elif action=='reroll':
            run.resources['rerolls']-=1+int(run.boss.rules.has(24))
            from pure_actions import spend_trigger
            run.items,income=spend_trigger(run.items,run.persistent,'spend_reroll_token');run.coins+=income
            # v1.2.24 reroll copies forced_rarity but not or_better.
            constraint=dict(forced_rarity=list(self.offer['constraint'].get('forced_rarity',[])))
            if self.offer['constraint'].get('forced_group'):constraint['forced_group']=self.offer['constraint']['forced_group']
            constraint['_source']='reroll'
            if self.offer['constraint'].get('force_pick'):constraint['force_pick']=True
            self.pending.appendleft(('symbols',constraint));self._next_offer()
        elif action.startswith('remove:'):
            index=int(action.split(':')[1])
            run.remove_symbol(index)
        else:
            resolving_item=self.offer['kind']=='items'
            if action=='skip':
                from pure_actions import spend_trigger
                run.items,income=spend_trigger(run.items,run.persistent,'skip');run.coins+=income
                if resolving_item and 'fixed_cards' not in self.offer['constraint'] and any(i.type=='bag_of_holding_essence' and not i.disabled for i in run.items):
                    run.items=consume_items(run.items,{'bag_of_holding_essence'},run.persistent)
                    for _ in range(DATA['bag_of_holding_essence']['values'][0]):self.pending.appendleft(('items',{}))
            if action.startswith('pick:'):
                t=self.offer['cards'][int(action.split(':')[1])]
                if self.offer['kind']=='symbols':
                    run.acquire_symbols([t])
                    if t!='coin':self.taken.add(t);self.passed.discard(t)
                else:
                    from pure_items import acquire_item
                    run.items=acquire_item(run.items,t,dict(history=run.history,persistent=run.persistent))
                    self.just_added_items.add(t)
            # Pop-up.resolve_event(add_item) grants one coin at zero balance
            # after the final queued item choice, allowing the next spin.
            if resolving_item and run.coins==0 and not any(k=='items' for k,_ in self.pending):
                run.coins=1
            self._pizza_offer()
            if run.boss.queued and not any(k=='fine_print' for k,_ in self.pending):self.pending.append(('fine_print',{}))
            self._next_offer()
        if action not in ('spin','pay_rent','board_skip') and not action.startswith(('swap:','respin:')):run.boss.damage(run.coins-coins_before,run)
        if run.phase=='won':self.offer=None;self.pending.clear()
        if any(i.type=='guillotine_essence' and not i.disabled for i in run.items) and run.coins>=DATA['guillotine_essence']['values'][0]:
            run.phase='executed';self.offer=None;self.pending.clear()
        for t in run.persistent.get('destroyed_items',[])[destroyed_before:]:self.recently_destroyed[t]=3
        self._destroyed_cursor=len(run.persistent.get('destroyed_items',[]))
        self.revision+=1
        obs=self.observe()
        return obs,float(obs['won']),obs['terminal'],False,{}

    def _after_spin(self,result,before):
        run=self.run
        self.last_spin_net=result.income-1
        self.just_added_items.update({i.type for i in run.items}-before)
        for t in before-{i.type for i in run.items}:self.recently_destroyed[t]=3
        self.credit_end_items={i.type for i in run.items if not i.disabled}
        if run.phase=='game_over' and run.spins_left==0:
            from pure_controls import item_actions
            run.phase='rent_due'
            if run.coins<run.rent and not any(a.startswith('use:') for a in item_actions(self)):run.phase='game_over'
        self.rarity_multiplier=result.rarity_multiplier
        self.forced.extend(result.forced_rarities)
        self.pending.extend(result.pending_choices)
        if run.phase=='won':self.pending.clear()
        elif run.phase!='choose_symbol' and self.pending:
            self.resume_phase=run.phase;self._next_offer()
        elif run.phase=='choose_symbol':
            if result.draft_effect!='skip':self._queue_symbol(force_pick=result.draft_effect=='pick')
            if any(i.type=='frozen_pizza_essence' and not i.disabled for i in run.items):self._queue_symbol()
            if result.draft_effect=='skip':self._pizza_offer()
            self._next_offer()

    def _pay_rent(self,waived=False):
        run=self.run
        essence_count=run.resources['essences'];run.resources['essences']=0
        run.pay_rent(waived=waived)
        # Original rent_increase removes expired entries, THEN decrements.
        self.recently_destroyed={t:p-1 for t,p in self.recently_destroyed.items() if p>0}
        if run.phase!='won':
            if run.rent_paid>=3 and run.rent_paid%2==1:
                run.resources['rerolls']+=run.floor_rules['assistance'][0];run.resources['removals']+=run.floor_rules['assistance'][1]
                if self.unlocked:run.resources['essences']+=run.floor_rules['assistance'][2]
            for _ in range(essence_count):self.pending.append(('items',dict(forced_rarity=['essence']*3)))
            self._queue_symbol(post_rent=True)
            for i in run.items:
                if not i.disabled and (i.type=='frozen_pizza_essence' or i.type=='frozen_pizza' and i.saved_value>=2):
                    if i.type=='frozen_pizza':run.items[run.items.index(i)]=replace(i,saved_value=0)
                    for _ in range(i.count):self._queue_symbol()
                    break
            for n in range(1+sum(i.count for i in run.items if i.type=='bag_of_holding' and not i.disabled)):
                guarantee=(['very_rare']*self.pillow_very_rare if self.pillow_very_rare else ['rare']*self.pillow_rare) if n==0 else []
                self.pending.append(('items',dict(forced_rarity=guarantee)))
            self.pillow_rare=self.pillow_very_rare=0
            if any(i.type=='chili_powder_essence' and not i.disabled for i in run.items):
                run.items=consume_items(run.items,{'chili_powder_essence'},run.persistent)
                self.pending.appendleft(('items',dict(fixed_cards=sorted(t for t,row in DATA.items() if 'pepper' in row['groups']))))
            self._next_offer()
