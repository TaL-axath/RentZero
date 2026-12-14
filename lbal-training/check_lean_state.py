"""Regression checks for lean observations. Run with the training JSON path."""
import json,sys
from pathlib import Path
import numpy as np
from training_workers import Actor,compact
from pure_encoding import LEAN_STATE,LEAN_STATE_V1,FIELDS
from pure_draft import rent_guarantees
from copy import deepcopy


def check_tables(enc,original):
    obs=deepcopy(original)
    ctx=obs['decision_context']
    obs['rent_paid']=6
    obs['resources']['rerolls']=1
    if 'reroll' not in obs['actions']:obs['actions'].append('reroll')
    ctx.update(offer_kind='symbols',symbol_count=3,rarity_multiplier=1.3**3)
    for forced,better,expected in [([],True,1),(['rare'],False,2),
                                   (['rare'],True,3),(list(rent_guarantees(6)),True,None)]:
        ctx.update(offer_source='post_rent' if forced else 'normal',
                   offer_constraint=dict(forced_rarity=forced,or_better=better))
        enc.state_profile=LEAN_STATE_V1
        old=enc.encode(obs,array_output=True)
        enc.state_profile=LEAN_STATE
        result=enc.encode(obs,array_output=True)
        assert result['draft_distributions']==old['draft_distributions']
        a=result['_arrays']
        def rows(arr,kind,tag=None):
            mask=arr['token_kinds']==enc.kinds[kind]
            if tag:mask&=(arr['token_attributes']==enc.ids['distribution:'+tag]).any(1)
            return np.flatnonzero(mask)
        if expected is not None:assert len(rows(a,'draw_distribution'))==expected
        col=FIELDS.index('slot_index')
        assert not a['value_mask'][rows(a,'draw_slot'),col].any()
        for tag in ('ordinary','current_rule','reroll'):
            for kind in ('draw_distribution','draw_slot'):
                idx=rows(a,kind,tag)
                ref=old['_arrays']
                prior=rows(ref,kind,tag)
                assert len(idx)==(1 if kind=='draw_distribution' else 3)
                for field in ('token_values','value_mask'):
                    np.testing.assert_array_equal(np.delete(a[field][idx],col,1),np.delete(ref[field][prior],col,1))
        assert a['action_distributions'][obs['actions'].index('reroll')]==rows(a,'draw_distribution','reroll')[0]
        assert enc.encode(obs)['actions'][obs['actions'].index('reroll')]['distribution']==rows(a,'draw_distribution','reroll')[0]


def check_timers(enc,original):
    from candidate_relations import TIMERS
    from pure_generation import CYCLIC
    from pure_items import CATALOG
    obs=deepcopy(original)
    names=list(CATALOG['symbols'])
    obs['symbols']=[dict(type=t,times_displayed=12,times_coins_given=8) for t in names]
    obs['decision_context']['board']=[dict(position=i,inventory_index=i,symbol=s)
                                      for i,s in enumerate(obs['symbols'][:20])]
    copy=deepcopy(obs)
    arr=enc.encode(obs,array_output=True)['_arrays']
    assert obs==copy
    for kind in ('symbol','board_cell'):
        rows=arr['token_kinds']==enc.kinds[kind]
        for key,keep in [('times_displayed',set(TIMERS)|CYCLIC|{'thief','gambler'}),
                         ('times_coins_given',{'bubble','spirit','bar_of_soap','mine'})]:
            col=FIELDS.index(key)
            want=np.array([t in keep for t in names[:sum(rows)]])
            np.testing.assert_array_equal(arr['value_mask'][rows,col],want)
            np.testing.assert_array_equal(arr['token_values'][rows,col]>0,want)


def check(config,native):
    actor=Actor(92614,dict(config,model=dict(config['model'],state_profile=LEAN_STATE),
                           native_hotspots=native,array_only_ipc=True,state_curriculum=None))
    actor.reset(dict(floors=[20],weights=[1]))
    obs=actor.obs
    enc=actor.encoder
    ctx=obs['decision_context']
    check_tables(enc,obs)
    check_timers(enc,obs)
    obs['history'].update(removed=['coin'],destroyed=['cherry'])
    ctx.update(passed=['dog'],taken=['cat','cherry','coin'],just_added_items=['credit_card','credit_card_essence','coffee'],
               credit_end_items=['coffee','credit_card'])
    obs['persistent']['bonuses']=[dict(type='cat',bonus=1)]
    obs['boss']['fine_print']=[dict(num=4)]
    obs['boss']['queued']=[dict(num=8)]
    def get():
        state=compact(enc,obs)
        assert state['action_labels']==obs['actions']
        return state['_arrays']
    def ids(a,kind):
        return list(a['token_ids'][a['token_kinds']==enc.kinds[kind]])
    def memory(a):
        tokens=ids(a,'symbol_memory')
        assert (enc.ids['symbol:dog'] in tokens)==(enc.ids['symbol:cat'] in tokens)
        return enc.ids['symbol:dog'] in tokens
    a=get()
    assert not memory(a) and set(ids(a,'symbol_memory'))=={enc.ids['symbol:cherry'],enc.ids['symbol:coin']}
    enc.state_profile=LEAN_STATE_V1
    assert set(ids(get(),'symbol_memory'))=={enc.ids['symbol:'+t] for t in ['cat','cherry','coin']}
    enc.state_profile=LEAN_STATE
    assert not ids(a,'contract_available') and ids(a,'contract_active') and ids(a,'contract_queued')
    assert not a['value_mask'][:,FIELDS.index('order')].any()
    assert ids(a,'control_state')==[enc.ids['item:'+t] for t in ['credit_card','credit_card_essence','credit_card']]
    # The inventory pointer is only for routing. The physical board position matters.
    ctx['board']=[dict(position=2,inventory_index=0,symbol=obs['symbols'][0])]
    board=get()
    cell=board['token_kinds']==enc.kinds['board_cell']
    assert board['value_mask'][cell,FIELDS.index('slot_index')].all()
    assert not board['value_mask'][cell,FIELDS.index('order')].any()
    ctx['board']=[]
    # The physical board remains addressable after memory and table compaction.
    mod=deepcopy(obs)
    mod.update(phase='board_modify',cards=[],actions=['board_skip']+
               [f'respin:{i}' for i in range(5)]+[f'swap:{i}:{j}' for i in range(20) for j in range(i+1,20)])
    mod['decision_context'].update(offer_kind=None,offer_constraint={},
        board=[dict(position=i,inventory_index=0,symbol=obs['symbols'][0]) for i in range(20)])
    arr=enc.encode(mod,array_output=True)['_arrays']
    cells=np.flatnonzero(arr['token_kinds']==enc.kinds['board_cell'])
    assert len(cells)==20
    np.testing.assert_allclose(arr['token_values'][cells,FIELDS.index('slot_index')],np.log1p(np.arange(20)))
    for i,label in enumerate(mod['actions']):
        for pos,key in zip(label.split(':')[1:],['action_targets','action_distributions']):
            assert arr[key][i]==cells[int(pos)]
    for key in ['symbol_bomb_quantum','symbol_bomb_quantum_essence']:
        ctx['pending_choices']=[('items',dict(fixed_cards=[key]))]
        assert memory(get())
        ctx['pending_choices']=[]
        original=obs['cards'],ctx['offer_kind']
        obs['cards']=[dict(type=key,slot=k,selectable=True) for k in range(len(obs['cards']))]
        ctx['offer_kind']='items'
        assert memory(get())
        obs['cards'],ctx['offer_kind']=original
        obs['items'].append(dict(type=key,count=1,disabled=False,saved_value=0))
        assert memory(get())
        obs['items'].pop()
    ctx['pending_choices']=[('symbols',dict(forced_group='passed'))]
    assert memory(get())
    ctx['pending_choices']=[]
    ctx['offer_constraint']['forced_group']='passed'
    assert memory(get())
    del ctx['offer_constraint']['forced_group']
    assert not memory(get())
    # Reverse inventories and remap references, including a duplicate symbol with growth.
    spin=deepcopy(obs)
    spin.update(phase='spin',cards=[],items=[dict(type=t,count=1,disabled=False,saved_value=0)
                                            for t in ['coffee','symbol_bomb_small']])
    spin['symbols'].append(dict(spin['symbols'][0],permanent_bonus=3))
    spin['decision_context'].update(offer_kind=None,offer_constraint={})
    spin['boss']['fine_print'].append(dict(num=15,dynamic_icon='cat'))
    spin['persistent']['bonuses'].append(dict(type='coin',multiplier=2))
    spin['actions']=['spin','remove:0','remove:1','use:0','use:1']
    def targets(o):
        arr=compact(enc,o)['_arrays']
        assert not arr['value_mask'][:,FIELDS.index('order')].any()
        return [arr[k][arr['action_targets']] for k in ('token_ids','token_values','value_mask')]
    first=targets(spin)
    for sequence in (spin['symbols'],spin['items'],spin['boss']['fine_print'],spin['persistent']['bonuses']):
        sequence.reverse()
    n=len(spin['symbols'])
    spin['actions']=['spin',f'remove:{n-1}',f'remove:{n-2}','use:1','use:0']
    for before,after in zip(first,targets(spin)):np.testing.assert_array_equal(before,after)
    enc.state_profile=None
    b=get()
    assert memory(b) and len(ids(b,'contract_available'))==31
    print('OK',native,len(b['token_ids']),len(a['token_ids']))
    return a


if __name__=='__main__':
    config=json.loads(Path(sys.argv[1]).read_bytes())
    if config.get('board_specialist'):
        import torch
        from frozen_board import bind
        checkpoint=Path(sys.argv[2]) if len(sys.argv)>2 else Path(sys.argv[1]).with_name('u8850.pt')
        config=bind(config,torch.load(checkpoint,map_location='cpu',weights_only=True)['config'])
    slow=check(config,False)
    if config.get('native_hotspots'):
        fast=check(config,True)
        for k,v in slow.items():np.testing.assert_allclose(v,fast[k],atol=1e-6,err_msg=k)
