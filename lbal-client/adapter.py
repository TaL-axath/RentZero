"""Read-only translation of native client snapshots into policy observations."""
from copy import deepcopy
from pure_env import PureDecisionEnv
from pure_logic import BASE,Symbol
from pure_items import SUPPORTED
from pure_draft import EXCLUDED_ITEMS
from pure_fine_print import FinePrint


def observation(snapshot):
    s=snapshot
    if s.get('title') or s.get('busy'):return None
    phase=s['phase'];p=s['popup'];cards=s['cards']
    if phase not in ('spin','add_tile','add_item','removal_token_prompt'):return None
    if p.get('endless_mode'):raise ValueError('无尽模式超出当前模型训练范围')
    if p.get('current_modded_floor') is not None:raise ValueError('当前自定义楼层不受支持')
    floor=int(p['current_floor']);env=PureDecisionEnv();o=env.reset(floor=floor,unlocked=s['unlocked'],bossfight=s['bossfight'])
    symbols=[]
    for value in s['symbols']:
        t=value['type']
        if t=='empty':continue
        if t not in BASE:raise ValueError('未知符号：'+t)
        d=dict(type=t)
        for field,default in [('times_displayed',0),('times_coins_given',0),('permanent_bonus',0),('permanent_multiplier',1),('saved_value',0)]:d[field]=value.get(field,default)
        d['times_displayed']=int(d['times_displayed']);d['times_coins_given']=int(d['times_coins_given'])
        symbols.append(d)
    items=[]
    for item in s['items']:
        if item['type'] not in SUPPORTED:raise ValueError('未知物品：'+item['type'])
        items.append(dict(type=item['type'],count=int(item['count']),saved_value=int(item['saved_value']),disabled=bool(item['disabled']),destroy_counters=max(0,int(item['destroy_counters']))))
    boss=deepcopy(s['boss']);rules=FinePrint(boss['fine_print'])
    bonuses=p['rarity_bonuses']['symbols'];multiplier=float(bonuses['uncommon'])
    if any(abs(float(bonuses[k])-multiplier)>1e-8 for k in ('rare','very_rare')):raise ValueError('当前分项幸运值不在模型编码范围内')
    o.update(phase='choose_symbol' if phase=='add_tile' else 'choose_item' if phase=='add_item' else 'spin',
             coins=s['coins'],spins=int(p['spins']),rent_paid=int(p['times_rent_paid']),rent=p['rent_values'][0],
             spins_left=int(p['rent_values'][1]),symbols=symbols,items=items,boss=boss,
             resources=dict(rerolls=int(p['reroll_tokens']),removals=int(p['removal_tokens']),essences=int(p['essence_tokens'])),
             history=dict(destroyed=p['destroyed_symbol_types'],removed=p['removed_symbol_types']),
             persistent=dict(bonuses=p['permanent_bonuses'],destroyed_items=s['destroyed_items'],destroyed_types=s['destroyed_item_types'],pepper_acquisitions=int(s['total_peppers'])//2))
    context=o['decision_context'];constraint=deepcopy(s.get('constraint') or {})
    if not isinstance(constraint,dict):constraint={}
    source='reroll' if p['just_rerolled'] else 'post_rent' if phase=='add_tile' and o['rent_paid']>0 and o['spins_left']==(5+o['rent_paid']//2 if o['rent_paid']<12 else 10) and len(constraint.get('forced_rarity',[]))>=3 else 'normal'
    constraint['_source']=source
    if p['hex_of_hoarding_trigger']:constraint['force_pick']=True
    pending=[]
    for email in s['emails'][1:]:
        if email['type'] in ('add_tile','add_item'):
            extra=email.get('extra_values',{});pending.append(('symbols' if email['type']=='add_tile' else 'items',extra if isinstance(extra,dict) else {}))
    context.update(resume_phase='rent_due' if o['spins_left']==0 and not boss['active'] else 'spin',
        rarity_multiplier=multiplier,offer_kind='symbols' if phase=='add_tile' else 'items' if phase=='add_item' else None,
        offer_constraint=constraint if cards else {},offer_source=source if cards else None,
        forced_queue=p['forced_rarities'],pending_choices=pending,
        recently_destroyed={i['type']:int(i['payments']) for i in s['recently_destroyed_items']},
        taken=s['taken'],passed=s['passed'],symbol_count=max(0,int(p['symbols_to_choose_from'])),
        just_added_items=s['just_added_items'],pillow_rare=int(p['comfy_pillow_triggers']),pillow_very_rare=int(p['comfy_pillow_essence_triggers']),
        token_costs=dict(reroll=int(p['reroll_cost']),removal=int(p['removal_cost'])),
        boss_counter=s['boss_counter'],boss_available=s['boss_available'],stolen_symbols=s['stolen_symbols'],stolen_items=s['stolen_items'])
    o['cards']=[];actions=[]
    if phase in ('add_tile','add_item'):
        for i,card in enumerate(cards):
            t=card['type'];supported=t in (BASE if phase=='add_tile' else SUPPORTED) and t not in (set() if phase=='add_tile' else EXCLUDED_ITEMS)
            if not supported:raise ValueError('候选未被模型支持：'+t)
            o['cards'].append(dict(type=t,slot=i,selectable=bool(card['active']),blocked_reason=None))
            if card['active']:actions.append('pick:'+str(i))
        if 'skip' in s['buttons']:actions.append('skip')
        if 'reroll_pay' in s['buttons']:actions.append('reroll')
    else:
        actions.append('spin')
        if o['resources']['removals']>=context['token_costs']['removal']:
            actions.extend('remove:'+str(i) for i,symbol in enumerate(symbols) if rules.removable(symbol['type']))
    if not actions:return None
    o['actions']=actions
    return o


def action_label(action,o,names):
    if action=='skip':return '跳过本次选择'
    if action=='reroll':return '使用重掷'
    if action=='spin':return '继续旋转（不移除）'
    kind,index=action.split(':');index=int(index)
    if kind=='pick':return f'选第 {index+1} 张：'+names.get(o['cards'][index]['type'],o['cards'][index]['type'])
    s=o['symbols'][index];extra=f"已出现 {s['times_displayed']} 次"
    if s['permanent_bonus']:extra+=f"，永久收益 +{s['permanent_bonus']}"
    return f"移除 {names.get(s['type'],s['type'])} · #{index+1}（{extra}）"
