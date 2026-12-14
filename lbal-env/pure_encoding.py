"""Versioned, RNG-free entity/action encoding and lossless ragged batching.

No neural library is required. Numeric columns have explicit presence masks;
categorical IDs are frozen in encoding-schema.json. Padding ID is zero.
"""
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from pure_items import CATALOG
from pure_fine_print import DATA as CONTRACTS
from pure_draft import RARITIES,SYMBOL_CHANCES,ITEM_CHANCES,symbol_rarity_overrides
from pure_probabilities import draft_features

VERSION=2
KINDS=('global','symbol','item','candidate','symbol_memory','item_memory','bonus',
       'contract_active','contract_queued','contract_available','stolen_symbol','stolen_item',
       'current_offer','forced_group','forced_slot','pending_choice','pending_slot','fixed_candidate',
       'draw_distribution','draw_slot','pool_summary','board_cell','control_state')
ACTIONS=('spin','pay_rent','pick','skip','reroll','remove','toggle','use','board_skip','respin','swap','give_up')
PHASES=('spin','choose_symbol','choose_item','rent_due','game_over','executed','won','board_modify')
RAW_FIELDS={'disabled','selectable','removable','unlocked','bossfight','boss_active','terminal','won',
            'taken','passed','or_better','force_pick','is_item','minimum_mode',
            'p_common','p_uncommon','p_rare','p_very_rare',
            'at_least_common','at_least_uncommon','at_least_rare','at_least_very_rare',
            'base_symbol_uncommon','base_symbol_rare','base_symbol_very_rare',
            'base_item_uncommon','base_item_rare','base_item_very_rare'}
FIELDS=('base_value','rule_value_0','rule_value_1','rule_value_2','rule_value_3',
        'order','queue_index','slot_index','count','saved_value','times_displayed','times_coins_given',
        'permanent_bonus','permanent_multiplier','destroy_counters','disabled','selectable','removable',
        'floor','coins','rent','rent_paid','spins','spins_left','rent_margin','required_per_spin',
        'inventory_size','empty_capacity','overflow_size','item_count','rerolls','removals','essences',
        'reroll_cost','removal_cost','unlocked','bossfight','boss_active','boss_hp','boss_max_hp','boss_counter',
        'terminal','won','luck_multiplier','symbol_count','pepper_acquisitions',
        'destroyed_count','removed_count','destroyed_items_count','destroyed_types_count','cooldown','taken','passed',
        'bonus','multiplier','or_better','force_pick','is_item','minimum_mode',
        'p_common','p_uncommon','p_rare','p_very_rare',
        'expected_common','expected_uncommon','expected_rare','expected_very_rare',
        'at_least_common','at_least_uncommon','at_least_rare','at_least_very_rare',
        'base_symbol_uncommon','base_symbol_rare','base_symbol_very_rare',
        'base_item_uncommon','base_item_rare','base_item_very_rare')
ACTION_FIELDS=('reroll_cost','removal_cost')
SCHEMA_PATH=Path(__file__).with_name('encoding-schema.json')


def make_schema(previous=None):
    """Explicit build operation. Existing content IDs are append-only."""
    keys={'special:none'}
    keys.update('symbol:'+t for t in CATALOG['symbols'])
    keys.update('item:'+t for t in CATALOG['items'])
    keys.update('contract:'+t for t in CONTRACTS)
    keys.update('group:'+g for rows in CATALOG.values() if isinstance(rows,dict) for row in rows.values() if isinstance(row,dict) for g in row.get('groups',[]))
    keys.update('rarity:'+r for r in (*RARITIES,'essence','none'))
    keys.update('phase:'+p for p in PHASES);keys.update('resume:'+p for p in PHASES)
    keys.update('source:'+s for s in ('normal','post_rent','reroll','effect','none','passed','same_rarity'))
    keys.update('offer:'+s for s in ('symbols','items','fine_print','none'))
    keys.update('distribution:'+s for s in ('ordinary','current_rule','reroll'))
    vocab=list(previous['vocabulary']) if previous else ['<PAD>']
    vocab.extend(sorted(keys-set(vocab)))
    return dict(version=VERSION,vocabulary=vocab,token_kinds=['<PAD>',*KINDS],action_kinds=['<PAD>',*ACTIONS],
                numeric_fields=list(FIELDS),numeric_transforms={f:'identity' if f in RAW_FIELDS else 'signed_log1p' for f in FIELDS},
                action_fields=list(ACTION_FIELDS),attribute_padding=0,missing_reference=-1,
                notes=['No RNG state, seed, future draws or rollout outcomes.','Order is retained for inventory, items and event queues.','Counts are explicit; padding is never truncation.'])


LEAN_STATE_V1='lean-f20-v1'
LEAN_STATE='lean-f20-v2'
STATE_PROFILES=(None,LEAN_STATE_V1,LEAN_STATE)

# Match the counters read by the spin ledger. Do not mutate the rule state.
from pure_generation import CYCLIC
DISPLAY_TIMERS=frozenset(CYCLIC | {
    'coal','golem','frozen_fossil','present','dud','wine','rabbit','thief','gambler',
    *(f'matryoshka_doll_{i}' for i in range(1,5))})
PAYOUT_TIMERS=frozenset({'bubble','spirit','bar_of_soap','mine'})


def symbol_fields(symbol,trim):
    fields=symbol.copy()
    t=fields.pop('type')
    if trim:
        if t not in DISPLAY_TIMERS:fields.pop('times_displayed',None)
        if t not in PAYOUT_TIMERS:fields.pop('times_coins_given',None)
    return fields


def distribution_groups(distributions,merge):
    # At most three tables. Compare full distributions, including the joint
    # counts, pool sizes and every draw, without rounding any probabilities.
    groups=[]
    for tag,dist in distributions.items():
        if tag=='pools':continue
        if merge:
            for tags,previous in groups:
                if dist==previous:
                    tags.append(tag)
                    break
            else:
                groups.append(([tag],dist))
        else:
            groups.append(([tag],dist))
    return groups


def need_passed_pool(obs):
    # Include history before taking the item, while held, and after consumption
    # until all its outstanding draft panels have resolved.
    ctx=obs['decision_context']
    return (any(it['type'] in ('symbol_bomb_quantum','symbol_bomb_quantum_essence') for it in obs['items'])
            or any(card['type'] in ('symbol_bomb_quantum','symbol_bomb_quantum_essence') for card in obs['cards'])
            or ctx['offer_constraint'].get('forced_group')=='passed'
            or any(c.get('forced_group')=='passed' or any(t in ('symbol_bomb_quantum','symbol_bomb_quantum_essence') for t in c.get('fixed_cards',()))
                   for _,c in ctx['pending_choices']))


class StateEncoder:
    def __init__(self,schema_path=SCHEMA_PATH):
        self.schema=json.loads(Path(schema_path).read_text(encoding='utf8'))
        expected=make_schema(self.schema)
        if self.schema!=expected:raise ValueError('Schema/content mismatch; explicitly version or append the vocabulary')
        self.ids={key:i for i,key in enumerate(self.schema['vocabulary'])}
        self.kinds={key:i for i,key in enumerate(self.schema['token_kinds'])}
        self.action_kinds={key:i for i,key in enumerate(self.schema['action_kinds'])}
        self.columns={key:i for i,key in enumerate(FIELDS)}
        self.fingerprint=hashlib.sha256(json.dumps(self.schema,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        self._content_templates={}
        for namespace,rows in (('symbol',CATALOG['symbols']),('item',CATALOG['items'])):
            for name,row in rows.items():
                values=[0.0]*len(FIELDS);mask=[False]*len(FIELDS)
                numbers={f'rule_value_{i}':v for i,v in enumerate(row['values'])}
                if namespace=='symbol':numbers['base_value']=float(row['value'])
                for field,value in numbers.items():
                    if value is None:continue
                    value=float(value)
                    if not math.isfinite(value):raise ValueError(f'Non-finite {field}')
                    col=self.columns[field];values[col]=value if field in RAW_FIELDS else math.copysign(math.log1p(abs(value)),value);mask[col]=True
                self._content_templates[namespace,name]=(values,mask,tuple('group:'+g for g in row['groups']))

    def encode(self,obs,*,array_output=False):
        profile=getattr(self,'state_profile',None)
        if profile not in STATE_PROFILES:raise ValueError('Unsupported state profile')
        lean=profile is not None
        trim=profile==LEAN_STATE
        direct=None
        if array_output:
            import numpy as np
            from encoding_arrays import EncodingArrays
            direct=getattr(self,'_array_builder',EncodingArrays)(len(FIELDS))
            if not hasattr(self,'_array_templates'):
                self._array_templates={k:(np.asarray(v,np.float32),np.asarray(m,np.bool_),a)
                                       for k,(v,m,a) in self._content_templates.items()}
        c=obs['decision_context']  # old/incomplete observations fail explicitly
        from pure_items import Item
        overrides=symbol_rarity_overrides([Item.parse(i) for i in obs['items']],obs['persistent'])
        tokens=[];numeric_writer=getattr(self,'_numeric_writer',None) if array_output else None
        native_numbers=getattr(direct,'write_numbers',None)
        def emit(kind,identity='special:none',attrs=(),_base=None,**numbers):
            if native_numbers is not None:
                native_numbers(_base,numbers,self.columns,RAW_FIELDS)
                return direct.emit(self.kinds[kind],self.ids[identity],[self.ids[a] for a in attrs])
            if direct is not None:values,mask=direct.row(_base)
            else:
                values=[0.0]*len(FIELDS) if _base is None else _base[0].copy()
                mask=[False]*len(FIELDS) if _base is None else _base[1].copy()
            if numeric_writer is not None:numeric_writer(values,mask,numbers,self.columns,RAW_FIELDS,_base is not None)
            else:
                for name,value in numbers.items():
                    if value is None:
                        if _base is not None and name in self.columns:
                            col=self.columns[name];values[col]=0.0;mask[col]=False
                        continue
                    value=float(value)
                    if not math.isfinite(value):raise ValueError(f'Non-finite {name}')
                    col=self.columns[name];values[col]=value if name in RAW_FIELDS else math.copysign(math.log1p(abs(value)),value);mask[col]=True
            if direct is not None:return direct.emit(self.kinds[kind],self.ids[identity],[self.ids[a] for a in attrs])
            tokens.append(dict(kind=self.kinds[kind],id=self.ids[identity],attributes=[self.ids[a] for a in attrs],values=values,value_mask=mask))
            return len(tokens)-1
        def content(kind,namespace,t,attrs=(),**numbers):
            row=CATALOG['symbols' if namespace=='symbol' else 'items'][t]
            rarity=overrides.get(t,row['rarity']) if namespace=='symbol' else row['rarity']
            template=(self._array_templates if array_output else self._content_templates)[namespace,t]
            attrs=[*attrs,'rarity:'+(rarity or 'none'),*template[2]]
            return emit(kind,namespace+':'+t,attrs,_base=template,**numbers)
        rent=obs['rent'];required=max(0,(rent or 0)-obs['coins'])/max(1,obs['spins_left'])
        emit('global',attrs=['phase:'+obs['phase'],'resume:'+c['resume_phase']],
             floor=obs['floor'],coins=obs['coins'],rent=rent,rent_paid=obs['rent_paid'],spins=obs['spins'],spins_left=obs['spins_left'],
             rent_margin=(obs['coins']-rent)/max(1,rent) if rent is not None else None,required_per_spin=required,
             inventory_size=len(obs['symbols']),empty_capacity=max(0,20-len(obs['symbols'])),overflow_size=max(0,len(obs['symbols'])-20),
             item_count=sum(i['count'] for i in obs['items']),**obs['resources'],
             reroll_cost=c['token_costs']['reroll'],removal_cost=c['token_costs']['removal'],
             unlocked=c['unlocked'],bossfight=c['bossfight'],boss_active=obs['boss']['active'],boss_hp=obs['boss']['hp'],boss_max_hp=obs['boss']['max_hp'],boss_counter=c['boss_counter'],
             terminal=obs['terminal'],won=obs['won'],luck_multiplier=c['rarity_multiplier'],symbol_count=c['symbol_count'],pepper_acquisitions=obs['persistent'].get('pepper_acquisitions',0),
             **{f'base_symbol_{r}':p for r,p in zip(RARITIES[1:],SYMBOL_CHANCES[min(obs['rent_paid'],6)])},
             **{f'base_item_{r}':p for r,p in zip(RARITIES[1:],ITEM_CHANCES[min(obs['rent_paid'],6)])})
        symbol_refs=[]
        from pure_fine_print import FinePrint
        fine_print=FinePrint(obs['boss']['fine_print'])
        for index,symbol in enumerate(obs['symbols']):
            fields=symbol_fields(symbol,trim)
            symbol_refs.append(content('symbol','symbol',symbol['type'],order=None if lean else index,removable=fine_print.removable(symbol['type']),**fields))
        item_refs=[]
        for index,item in enumerate(obs['items']):
            fields={k:v for k,v in item.items() if k!='type'}
            if getattr(self,'item_control_scope',None):
                from pure_item_scope import OMIT_ENABLED_STATE
                if item['type'] in OMIT_ENABLED_STATE and not item['disabled'] and not fine_print.has(17,item['type']):
                    fields.pop('disabled',None)
            item_refs.append(content('item','item',item['type'],order=None if lean else index,**fields))
        board_refs={}
        for cell in c.get('board',[]):
            symbol=cell['symbol'];board_refs[cell['position']]=content('board_cell','symbol',symbol['type'],slot_index=cell['position'],order=None if lean else cell['inventory_index'],**symbol_fields(symbol,trim))
        for index,t in enumerate(c.get('board_items',[])):content('control_state','item',t,queue_index=index)
        for source,positions,multiplier in c.get('board_multipliers',[]):
            for pos in positions:content('control_state','item',source,slot_index=pos,multiplier=multiplier)
        for t in c.get('just_added_items',[]):
            if not lean or t in ('credit_card','credit_card_essence'):content('control_state','item',t,taken=True)
        for t in c.get('credit_end_items',[]):
            if not lean or t=='credit_card':content('control_state','item',t,disabled=False)
        if c.get('credit_essence_bonus'):content('control_state','item','credit_card_essence',destroyed_count=1)
        for key,t in [('pillow_rare','comfy_pillow'),('pillow_very_rare','comfy_pillow_essence')]:
            if c.get(key):content('control_state','item',t,count=c[key])
        candidate_refs={}
        namespace='symbol' if c['offer_kind']=='symbols' else 'item'
        for card in obs['cards']:
            preview={}
            if namespace=='symbol':
                from pure_logic import Symbol
                from pure_persistent import apply_bonuses
                symbol=apply_bonuses(Symbol(card['type']),obs['persistent'].get('bonuses',[]))
                preview=dict(permanent_bonus=symbol.permanent_bonus,permanent_multiplier=symbol.permanent_multiplier)
            candidate_refs[card['slot']]=content('candidate',namespace,card['type'],slot_index=card['slot'],selectable=card['selectable'],is_item=namespace=='item',**preview)
        destroyed=Counter(obs['history']['destroyed']);removed=Counter(obs['history']['removed'])
        memory=set(destroyed)|set(removed)
        reveal_history=not lean or need_passed_pool(obs)
        if not trim or reveal_history:memory.update(c['taken'])
        if reveal_history:memory.update(c['passed'])
        for t in sorted(memory):
            content('symbol_memory','symbol',t,destroyed_count=destroyed[t],removed_count=removed[t],taken=t in c['taken'],passed=t in c['passed'])
        p=obs['persistent'];destroyed_items=Counter(p.get('destroyed_items',[]));destroyed_types=Counter(p.get('destroyed_types',[]))
        for t in sorted(set(destroyed_items)|set(destroyed_types)|set(c['recently_destroyed'])):
            content('item_memory','item',t,destroyed_items_count=destroyed_items[t],destroyed_types_count=destroyed_types[t],cooldown=c['recently_destroyed'].get(t))
        for index,bonus in enumerate(p.get('bonuses',[])):
            if set(bonus)-{'type','groups','bonus','multiplier'}:raise ValueError('Unknown permanent bonus schema')
            attrs=[]
            if 'type' in bonus:attrs.append('symbol:'+bonus['type'])
            if 'groups' in bonus:attrs.append('group:'+bonus['groups'])
            emit('bonus',attrs=attrs,order=None if lean else index,bonus=bonus.get('bonus'),multiplier=bonus.get('multiplier'))
        # The engine has already sampled queued contracts, but the player has
        # not read their popup yet. Reveal only the inferable queue length.
        if obs['boss']['queued']:emit('contract_queued',count=len(obs['boss']['queued']))
        for kind,entries in [('contract_active',obs['boss']['fine_print'])]:
            for index,entry in enumerate(entries):
                target=entry.get('dynamic_icon');attrs=[]
                if target:attrs.append(('symbol:' if target in CATALOG['symbols'] else 'item:')+target)
                emit(kind,'contract:'+str(entry['num']),attrs,order=None if lean else index,**{f'rule_value_{i}':v for i,v in enumerate(CONTRACTS[str(entry['num'])]['values'])})
        # The fixed contract catalog is part of the rules. Keep active contracts above.
        if not lean:
            for index,num in enumerate(c['boss_available']):emit('contract_available','contract:'+str(num),order=index)
        for namespace in ('symbol','item'):
            for index,t in enumerate(c['stolen_'+namespace+'s']):content('stolen_'+namespace,namespace,t,order=index)
        def constraint(kind,slot_kind,index,offer_kind,constraint,source=None):
            attrs=['offer:'+offer_kind,'source:'+(source or constraint.get('_source','effect'))]
            if constraint.get('forced_group') and constraint['forced_group']!='passed':attrs.append('group:'+constraint['forced_group'])
            if constraint.get('forced_group')=='passed':attrs.append('source:passed')
            if constraint.get('all_symbols_same'):attrs.append('source:same_rarity')
            ref=emit(kind,attrs=attrs,queue_index=index,or_better=constraint.get('or_better',False),force_pick=constraint.get('force_pick',False))
            for slot,rarity in enumerate(constraint.get('forced_rarity',[])):
                emit(slot_kind,'rarity:'+rarity,queue_index=index,slot_index=slot,or_better=constraint.get('or_better',False))
            for slot,t in enumerate(constraint.get('fixed_cards',[])):
                content('fixed_candidate','symbol' if offer_kind=='symbols' else 'item',t,queue_index=index,slot_index=slot)
            return ref
        if c['offer_kind']:constraint('current_offer','forced_slot',-1,c['offer_kind'],c['offer_constraint'],c['offer_source'])
        for index,group in enumerate(c['forced_queue']):
            # ForcedQueue.take defaults missing or_better to True, unlike the
            # raw draw_offer function. Encode the queue's actual semantics.
            constraint('forced_group','forced_slot',index,'symbols',dict(group,or_better=group.get('or_better',True)))
        for index,(kind,entry) in enumerate(c['pending_choices']):constraint('pending_choice','pending_slot',index,kind,entry)
        distributions=draft_features(obs);distribution_refs={}
        for r,pool in distributions['pools'].items():emit('pool_summary','rarity:'+r,count=len(pool))
        for tags,distribution in distribution_groups(distributions,trim):
            attrs=['distribution:'+tag for tag in tags]
            ref=emit('draw_distribution',attrs=attrs,
                **{'expected_'+r:distribution['expected_counts'][i] for i,r in enumerate(RARITIES)},
                **{'at_least_'+r:distribution['at_least_one'][i] for i,r in enumerate(RARITIES)})
            for tag in tags:distribution_refs[tag]=ref
            for slot,probabilities in enumerate(distribution['slot_probabilities']):
                emit('draw_slot',attrs=attrs,slot_index=None if trim else slot,**{'p_'+r:probabilities[i] for i,r in enumerate(RARITIES)})
        actions=[]
        for label in obs['actions']:
            kind,_,index=label.partition(':');target=0;second=-1
            if kind=='pick':target=candidate_refs[int(index)]
            elif kind=='remove':target=symbol_refs[int(index)]
            elif kind in ('toggle','use'):target=item_refs[int(index)]
            elif kind=='respin':target=board_refs[int(index)]
            elif kind=='swap':
                a,b=map(int,index.split(':'));target=board_refs[a];second=board_refs[b]
            costs=[float(c['token_costs']['reroll']) if kind=='reroll' else 0.0,float(c['token_costs']['removal']) if kind=='remove' else 0.0]
            actions.append(dict(kind=self.action_kinds[kind],target=target,distribution=distribution_refs.get('reroll',-1) if kind=='reroll' else second,values=costs))
        result=dict(schema_version=VERSION,schema_sha256=self.fingerprint,revision=obs['revision'],
                    action_labels=list(obs['actions']),draft_distributions=distributions)
        if direct is not None:result['_arrays']=direct.finish(actions)
        else:result.update(tokens=tokens,actions=actions)
        return result

    def batch(self,encoded):
        """Pad a batch to observed maxima. Never silently truncate entities."""
        if not encoded:raise ValueError('Empty batch')
        if any(e['schema_sha256']!=self.fingerprint for e in encoded):raise ValueError('Mixed encoder schemas')
        nt=max(len(e['tokens']) for e in encoded);na=max(1,max(len(e['actions']) for e in encoded))
        nk=max(1,max(len(t['attributes']) for e in encoded for t in e['tokens']))
        result={k:[] for k in ('token_ids','token_kinds','token_attributes','attribute_mask','token_values','value_mask','token_mask','action_kinds','action_targets','action_distributions','action_values','action_mask')}
        for e in encoded:
            tokens=e['tokens'];pad=nt-len(tokens);actions=e['actions'];apad=na-len(actions)
            result['token_ids'].append([t['id'] for t in tokens]+[0]*pad)
            result['token_kinds'].append([t['kind'] for t in tokens]+[0]*pad)
            result['token_attributes'].append([t['attributes']+[0]*(nk-len(t['attributes'])) for t in tokens]+[[0]*nk for _ in range(pad)])
            result['attribute_mask'].append([[True]*len(t['attributes'])+[False]*(nk-len(t['attributes'])) for t in tokens]+[[False]*nk for _ in range(pad)])
            result['token_values'].append([list(t['values']) for t in tokens]+[[0.0]*len(FIELDS) for _ in range(pad)])
            result['value_mask'].append([list(t['value_mask']) for t in tokens]+[[False]*len(FIELDS) for _ in range(pad)])
            result['token_mask'].append([True]*len(tokens)+[False]*pad)
            result['action_kinds'].append([a['kind'] for a in actions]+[0]*apad)
            result['action_targets'].append([a['target'] for a in actions]+[-1]*apad)
            result['action_distributions'].append([a['distribution'] for a in actions]+[-1]*apad)
            result['action_values'].append([list(a['values']) for a in actions]+[[0.0]*len(ACTION_FIELDS) for _ in range(apad)])
            result['action_mask'].append([True]*len(actions)+[False]*apad)
        result.update(schema_version=VERSION,schema_sha256=self.fingerprint,revisions=[e['revision'] for e in encoded],action_labels=[list(e['action_labels']) for e in encoded])
        return result

    @staticmethod
    def decode_action(encoded,index,revision=None):
        if revision is not None and revision!=encoded['revision']:raise ValueError('Stale encoded observation')
        if type(index) is not int or not 0<=index<len(encoded['action_labels']):raise ValueError('Invalid action index')
        return encoded['action_labels'][index]


if __name__=='__main__':
    from pure_env import PureDecisionEnv
    encoder=StateEncoder();env=PureDecisionEnv();obs=env.reset(seed=7,unlocked=True)
    encoded=encoder.encode(obs);batch=encoder.batch([encoded])
    print(json.dumps(dict(schema_version=VERSION,vocabulary=len(encoder.ids),numeric_features=len(FIELDS),tokens=len(encoded['tokens']),actions=encoded['action_labels'],batch_shapes=dict(tokens=[1,len(encoded['tokens']),len(FIELDS)],actions=[1,len(encoded['actions'])])),indent=2))
