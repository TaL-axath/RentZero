"""Player item controls and visible, pre-settlement board decisions.

Rules transcribed from the local v1.2.24 Item/Items/Pop-up scripts. No game
source or assets are distributed. Inventory indices are observation-local.
"""
from dataclasses import replace
import math
from pure_items import DATA,consume_items

MANUAL={'symbol_bomb_small','symbol_bomb_big','symbol_bomb_very_big','symbol_bomb_quantum',
        'booster_pack','piggy_bank','swear_jar','barrel_o_dwarves','lunchbox','treasure_map',
        'adoption_papers','goldilocks','blue_suits','red_suits'}
NO_TOGGLE={'popsicle','popsicle_essence','frozen_pizza_essence'}
BOARD_ITEMS=('oil_can','oil_can_essence','swapping_device','swapping_device_essence')

def item_actions(env):
    run=env.run
    if run.phase in ('game_over','executed','won','board_modify'):return []
    actions=[]
    for index,item in enumerate(run.items):
        t=item.type
        if t not in NO_TOGGLE and not run.boss.rules.has(31):actions.append(f'toggle:{index}')
        if item.disabled:continue
        usable=t in MANUAL and env.offer is None and run.phase=='spin'
        if t in ('piggy_bank','swear_jar') and run.phase=='rent_due':usable=True
        if t in ('treasure_map','blue_suits','red_suits'):usable &= item.saved_value>=DATA[t]['values'][0]
        if t=='symbol_bomb_quantum':usable &= bool(env.passed)
        if t in ('coffee','devils_deal'):usable=run.phase=='rent_due' and env.offer is None
        if t in ('comfy_pillow','comfy_pillow_essence'):
            usable=run.phase=='spin' and env.offer is None and run.spins_left==DATA[t]['values'][0]
        if usable:actions.append(f'use:{index}')
    return actions

def consume(run,t):
    # Manual destruction of a stacked ordinary item preserves its saved value.
    item=next(i for i in run.items if i.type==t)
    run.items=consume_items(run.items,{t},run.persistent)
    if item.count>1 and not t.endswith('_essence'):
        run.items=[replace(i,saved_value=item.saved_value) if i.type==t else i for i in run.items]

def use_item(env,index):
    run=env.run;item=run.items[index];t=item.type;v=DATA[t]['values']
    original_phase=run.phase
    if t=='comfy_pillow':
        run.spins_left-=1;env.pillow_rare+=v[1]*item.count
    elif t=='comfy_pillow_essence':
        run.spins_left-=v[1];env.pillow_very_rare+=v[2]*item.count;consume(run,t)
    else:
        consume(run,t)
        if t in ('piggy_bank','swear_jar'):run.coins+=math.floor(item.saved_value*v[1]+.5)
        elif t=='coffee':
            run.spins_left+=1;run.phase='spin'
            env.pending.append(('symbols',env.forced.take(env._symbol_count())))
        elif t=='devils_deal':
            run.acquire_symbols(['dud']*v[0])
            # Waive this rent, without minting coins or dealing landlord damage.
            env._pay_rent(waived=True)
            return
        elif t in ('barrel_o_dwarves','goldilocks'):
            run.acquire_symbols([{'barrel_o_dwarves':'dwarf','goldilocks':'bear'}[t]]*v[0])
        elif t in ('treasure_map','blue_suits','red_suits'):
            run.acquire_symbols({'treasure_map':['key','treasure_chest'],'blue_suits':['clubs','spades'],'red_suits':['diamonds','hearts']}[t])
        elif t=='booster_pack':
            for rarity,n in zip(('common','uncommon','rare'),v):
                for _ in range(n):env.pending.append(('symbols',dict(forced_rarity=[rarity]*3,all_symbols_same=True)))
        else:
            for _ in range(v[0]):
                constraint={}
                if t in ('lunchbox','adoption_papers','symbol_bomb_quantum'):
                    constraint['forced_group']={'lunchbox':'food','adoption_papers':'animal','symbol_bomb_quantum':'passed'}[t]
                env.pending.append(('symbols',constraint))
    if run.spins_left<=0:
        # Pillow also triggers the rent-rescue essence before the payment menu.
        while run.coins<run.rent and any(i.type=='devils_deal_essence' and not i.disabled for i in run.items):
            run.coins+=DATA['devils_deal_essence']['values'][0];consume(run,'devils_deal_essence')
        run.phase='rent_due'
    elif original_phase=='rent_due':run.phase='spin' if t=='coffee' else 'rent_due'
    if env.pending:
        env.resume_phase=run.phase;env._next_offer()

def start_board(env):
    run=env.run;env.board_queue=[];env.board_multipliers=[]
    for t in BOARD_ITEMS:
        item=next((i for i in run.items if i.type==t and not i.disabled),None)
        if item and (t!='oil_can' or item.saved_value>=DATA[t]['values'][0]-1):env.board_queue.append(t)
    return bool(env.board_queue)

def board_actions(env):
    t=env.board_queue[0]
    if t.startswith('oil_can'):return ['board_skip']+[f'respin:{c}' for c in range(5)]
    return ['board_skip']+[f'swap:{a}:{b}' for a in range(20) for b in range(a+1,20)]

def modify_board(env,action):
    run=env.run;t=env.board_queue.pop(0);mapping=list(run.pending_spin['mapping'])
    if action.startswith('respin:'):
        col=int(action.split(':')[1]);positions=list(range(col,20,5))
        reels=run.pending_spin['reels']
        # Native mini-spin takes the selected reel and nonempty offscreen cells
        # from other reels, except their top (-1) cell. Hidden slots stay private.
        pool=[symbol for row,symbol in reels[col]]
        for c in range(5):
            if c==col:continue
            retained=[]
            for row,symbol in reels[c]:
                if row not in (-1,0,1,2,3) and symbol is not None:pool.append(symbol)
                else:retained.append([row,symbol])
            reels[c]=retained
        run.rng.shuffle(pool)
        layout=[None]*4;off=[];records=[];visible={}
        for index,symbol in enumerate(pool):
            row=(index+col+1+15)%len(pool)-1
            records.append([row,symbol])
            if 0<=row<4:layout[row]=symbol;visible[row]=index
            elif symbol is not None:off.append(index)
        for j in range(4):
            if layout[j] is None and off:
                index=off.pop(0);layout[j]=records[index][1]
                records[visible[j]][1]=layout[j];records[index][1]=None
        reels[col]=records
        for j,pos in enumerate(positions):mapping[pos]=layout[j]
        env.board_multipliers.append((t,positions,DATA[t]['values'][1]))
        counter='oil_can_essence'
    elif action.startswith('swap:'):
        _,a,b=action.split(':');a=int(a);b=int(b)
        mapping[a],mapping[b]=mapping[b],mapping[a]
        for pos in (a,b):
            for record in run.pending_spin['reels'][pos%5]:
                if record[0]==pos//5:record[1]=mapping[pos];break
        if t=='swapping_device_essence':env.board_multipliers.append((t,[a,b],DATA[t]['values'][2]))
        counter='swapping_device_essence'
    else:counter=None
    # Native essence counters count uses of either ordinary or essence device.
    if counter:
        run.items=[replace(i,saved_value=i.saved_value+1) if i.type==counter and not i.disabled else i for i in run.items]
    run.pending_spin['mapping']=tuple(mapping)
