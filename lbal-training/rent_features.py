"""Static rent budget. No sampling, future state, adjacency or action search."""
import math
import numpy as np
from pure_logic import BASE, CATALOG, Symbol
from pure_generation import CYCLIC
from pure_persistent import apply_bonuses

VERSION='budget-v1'
GLOBAL=('active','total','net_per_spin','net_period','margin','per_spin_slack','coverage')
FIELDS=GLOBAL+('direct_next','direct_period','immediate','delta_next','delta_period',
               'margin_after','slack_after','timed','matures','displays_needed')
VALUES={t:v['values'] for t,v in CATALOG['symbols'].items()}
ONCE={'hustler','chemical_seven','midas_bomb','void_creature','void_stone','void_fruit'}

def budget(obs):
    actions=obs['actions']
    rows=np.zeros((len(actions),len(FIELDS)),np.float32)
    if obs['boss']['active'] or obs['rent_paid']>=12 or not obs.get('rent'):return rows
    left=max(0,obs['spins_left'])
    items={it['type']:it.get('count',1) for it in obs['items'] if not it['disabled']}
    fast=items.get('time_machine',0)
    def flow(t,age=0,paid=0,bonus=0,mult=1):
        base=BASE[t]+bonus
        value=base*mult if base>0 else base
        first=value;period=value*left;due=0
        if t in ('coal','wine','rabbit'):
            if t=='coal':
                due=max(1,20-5*fast-age) if not items.get('time_machine_essence') else 1
                extra=BASE['diamond']-value
            else:
                extra,at=VALUES[t][:2]
                due=max(0,at-age);extra*=mult
            if due:
                first+=extra*(due==1)
                period+=extra*max(0,left-due+1)
        elif t in CYCLIC:
            payout,cycle=VALUES[t][:2]
            cycle=max(1,cycle-(items.get('checkered_flag',0) if t!='crow' else 0))
            due=max(1,cycle-age)
            first+=payout*(due==1)
            if left>=due:period+=payout*(1+(left-due)//cycle)
        elif t in ('d3','d5'):
            first+=(2 if t=='d3' else 3)*mult
            period=first*left
        elif t in ('bubble','spirit') and not (t=='spirit' and items.get('undertaker')):
            period=value*min(left,max(0,VALUES[t][0]-paid))
        elif t=='present':
            due=max(1,12-5*fast-age) if not items.get('time_machine_essence') else 1
            first+=10*(due==1);period+=10*(due<=left)
        elif t.endswith('_capsule') or t in ONCE:
            if t=='chemical_seven':first+=7
            period=first*int(left>0)
        return first,period,due
    symbols=obs['symbols'];n=len(symbols)
    flows=[flow(s['type'],s.get('times_displayed',0),s.get('times_coins_given',0),
                s.get('permanent_bonus',0),s.get('permanent_multiplier',1)) for s in symbols]
    raw=sum(x[0] for x in flows);period=sum(x[1] for x in flows)
    # Static expected occupancy, approximate for timers and expiring symbols.
    coverage=min(1.,20/max(1,n));base=raw*coverage-1;net=period*coverage-left
    margin=obs['coins']-obs['rent']+net;den=max(1,left)
    log=math.asinh
    common=(1,log(raw/10),log(base/10),log(net/25),log(margin/5),log(margin/den),coverage)
    cards={str(c['slot']):c['type'] for c in obs['cards']} if obs['decision_context']['offer_kind']=='symbols' else {}
    for j,label in enumerate(actions):
        op,_,idx=label.partition(':')
        before=total=due=cash=sign=0
        if op=='pick' and idx in cards:
            t=cards[idx];s=apply_bonuses(Symbol(t),obs['persistent'].get('bonuses',[]))
            before,total,due=flow(t,bonus=s.permanent_bonus,mult=s.permanent_multiplier);sign=1
        elif op=='remove':
            k=int(idx);before,total,due=flows[k];sign=-1
            if symbols[k]['type']=='sand_dollar':cash=VALUES['sand_dollar'][0]
            if symbols[k]['type']=='oyster':before-=1;total-=left;sign=-1
        count=n+sign
        if op=='remove' and symbols[int(idx)]['type']=='oyster':count=n
        cap=min(1.,20/max(1,count))
        delta=(raw+sign*before)*cap-1-base
        change=(period+sign*total)*cap-left-net+cash
        after=margin+change
        rows[j]=(*common,log(sign*before),log(sign*total/5),log(cash),log(delta),
                 log(change/5),log(after/5),log(after/den),bool(due),0<due<=left,log(due))
    return rows
