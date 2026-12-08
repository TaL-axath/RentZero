"""Opt-in algebraic interaction potentials, NOT a next-spin value oracle.

Each recipient is considered separately with all applicable sources co-active.
Summed recipient potentials need not fit on one realizable board. No draws, RNG,
hidden state, or multiplication of marginal activation probabilities is used.
Dynamic consumption, spawning, copying and conditional item callbacks remain in
the simulator and v1 structural features; coverage/geometry fields expose this.
"""
from collections import Counter
from dataclasses import replace
from functools import lru_cache
import hashlib,json,math
import numpy as np
from pure_logic import Symbol,NEIGHBORS,ray_targets,ARROWS
from pure_items import Item,ItemRules,CATALOG,GROUPS,GROUP_ADD,TYPE_ADD,GROUP_MULTI,TYPE_MULTI
from pure_symbol_rules import BUFF_GROUPS
from pure_generation import SUITS
from pure_fine_print import FinePrint
from pure_persistent import apply_bonuses
from pure_relations import BUFF,SUPPORT

FIELDS=tuple(f'{role}_{field}' for role in ('self','others') for field in (
    'target_count','current_value_sum','current_value_max','add_delta','multiply_delta',
    'interaction_delta','total_delta','max_abs_delta','overlap_targets','growth_delta'))+(
    'static_delta','adjacency_links','ray_links','global_links','transient_links',
    'unmodeled_links','over_capacity_targets','static_item_covered')
INDEX={k:i for i,k in enumerate(FIELDS)}
SCHEMA=dict(version=1,fields=FIELDS,semantics='per_recipient_coactivation_potential_not_board_expectation',transform='signed_log1p',
            decomposition='dB*M + B*dM + dB*dM; growth included in B, also reported separately',
            negative_values='multipliers ignored below zero; residual assigned to interaction',
            rounding='deltas use unrounded values; engine rounds each nonnegative recipient')
FINGERPRINT=hashlib.sha256(json.dumps(SCHEMA,sort_keys=True).encode()).hexdigest()
STATIC_ITEMS=set(GROUP_ADD)|set(TYPE_ADD)|set(GROUP_MULTI)|set(TYPE_MULTI)|{
    'watering_can','watering_can_essence','lucky_dice_essence','ricky_the_banana','nori_the_rabbit',
    'triple_coins','black_cat','lemon_essence','tax_evasion','lucky_carrot','golden_carrot'}
TYPED_ITEMS=STATIC_ITEMS|{'dark_humor','fifth_ace'}
MULT_GROUPS={**BUFF_GROUPS,'bee':'beelikes','billionaire':'richlikes','moon':'night','dame':'gem','light_bulb':'gem'}
MULT_TYPES={'rain':'flower','sun':'flower','king_midas':'coin'}
RULE_SOURCES=set(MULT_GROUPS)|set(MULT_TYPES)|SUITS|set(ARROWS)|{'joker','robin_hood'}
# Effects outside the algebraic layer, including probabilistic/cyclic base income.
STATIC_TYPES={'apple','banana_peel','beer','candy','cheese','cherry','coin','dud','flower','golden_egg','honey','martini','milk','orange','pearl','sapphire','shiny_pebble','wolf','cat','rain'}
MODELED_SELF={'dog','crab','diamond','watermelon','cultist','ninja','ruby','emerald','strawberry','rabbit','wine','omelette','amethyst','pear'}|SUITS

@lru_cache(maxsize=16384)
def edges(source,target,dark=0,fifth=0):
    """(operation, magnitude, scope, effect key); keys preserve once-only growth."""
    rows=[];v=CATALOG['symbols'][source]['values'];tg=GROUPS[target]
    if source in MULT_GROUPS and MULT_GROUPS[source] in tg:rows.append(('multiply',v[0],'adjacent','symbol'))
    if source in MULT_TYPES and target==MULT_TYPES[source]:rows.append(('multiply',v[0],'adjacent','symbol'))
    if source=='robin_hood' and 'robinlikes' in tg:rows.append(('add',v[2],'adjacent','symbol'))
    if source=='joker' and target in SUITS:rows.append(('multiply',v[0],'adjacent','joker'))
    if source=='comedian' and dark and 'darkhumor' in tg:rows.append(('multiply',3**dark,'adjacent','dark_humor'))
    if source in SUITS and target in SUITS:
        same=(source in ('clubs','spades'))==(target in ('clubs','spades'))
        if same or fifth:rows.append(('add',v[0]*(1 if same else fifth),'adjacent','suit'))
    if source in ARROWS:rows.append(('multiply',ARROWS[source],'ray','arrow'))
    # Self-support effects are represented in the direction provider -> recipient.
    if target=='dog' and 'doglikes' in GROUPS[source]:rows.append(('once_add',2,'adjacent','dog'))
    if target=='bee' and 'beelikes' in GROUPS[source]:rows.append(('add',1,'adjacent','bee'))
    if target=='omelette' and 'omelettestuff' in GROUPS[source]:rows.append(('once_add',CATALOG['symbols']['omelette']['values'][0],'adjacent','ingredient'))
    if source==target=='crab':rows.append(('add',3,'row','crab'))
    return tuple(rows)

def payout(b,m):return b if b<0 else b*m

@lru_cache(maxsize=2048)
def dependencies(target,dark,fifth):
    result={s for s in GROUPS if edges(s,target,dark,fifth) or target in BUFF.get(s,())}
    if target in MODELED_SELF:result.add(target)
    if target in SUITS:result.update(SUITS)
    return tuple(sorted(result))

def decompose(before,after):
    b,m=before[:2];bb,mm=after[:2];db=bb-b;dm=mm-m
    # The negative-value rule is piecewise: there is no multiplicative benefit there.
    add=payout(bb,m)-payout(b,m);mul=payout(b,mm)-payout(b,m)
    total=payout(bb,mm)-payout(b,m)
    return add,mul,total-add-mul,total

class Context:
    def __init__(self,obs,items=None,positions=None,directions=None):
        self.obs=obs;self.items=[Item.parse(i) for i in (obs['items'] if items is None else items)]
        self.fp=FinePrint(obs['boss']['fine_print']);self.persistent=obs['persistent']
        self.rules=ItemRules(self.items,RuntimeError,self.persistent,dict(fine_print=obs['boss']['fine_print']))
        self.count=self.rules.count;self.positions=positions;self.directions=directions or {};self.static_cache={};self.component_cache={}
    def static(self,s):
        cached=self.static_cache.get(s)
        if cached is not None:return cached
        if cached is None:
            bonus=[0];multi=[1];self.rules.modify([s],bonus,multi)
            b,m=self.fp.modifiers(s.type,CATALOG['symbols'][s.type]['rarity'])
            b+=float(CATALOG['symbols'][s.type]['value'])+s.permanent_bonus+bonus[0]
            if b<0:b+=self.count('tax_evasion')
            if b<0 and self.fp.has(16):b-=1
            m*=s.permanent_multiplier*multi[0]
            if s.type=='rabbit' and not self.fp.no_effect(s.type):m*=3**self.count('lucky_carrot')*5**self.count('golden_carrot')*2.5**self.persistent.get('destroyed_items',[]).count('lucky_cat_essence')
            self.static_cache[s]=(b,m)
        return self.static_cache[s]
    def components(self,symbols,*,counts=None,reuse=None,changed_types=()):
        counts=Counter(s.type for s in symbols) if counts is None else counts
        result=[];shared=self.component_cache if self.positions is None else {}
        sources_by_type={};dark=self.count('dark_humor');fifth=self.count('fifth_ace')
        if self.positions is not None:reuse=None
        affected={t for t in counts if any(source in changed_types for source in dependencies(t,dark,fifth))} if reuse is not None else set()
        for j,s in enumerate(symbols):
            t=s.type
            if reuse is not None and t not in affected:
                previous=reuse.get(s)
                if previous is not None:result.append(previous);continue
            # A potential row depends on type/counts, not the instance's earned growth.
            if t not in sources_by_type:
                relevant=dependencies(t,dark,fifth)
                sources_by_type[t]=tuple((source,counts[source]-int(source==t)) for source in relevant if counts[source]-int(source==t)>0)
            source_counts=sources_by_type[t]
            key=(t,source_counts) if self.positions is None else j
            if key not in shared:
                add=0.;mul=1.;growth=0.;scopes=Counter();once=set();unknown=0;active_sources={}
                if not self.fp.no_effect(t):
                    n=counts[t]-1;v=CATALOG['symbols'][t]['values']
                    if t in ('diamond','watermelon','cultist','ninja'):
                        add+=(-1+2*self.count('cursed_katana'))*n if t=='ninja' else n+int(t=='cultist' and counts[t]>=3)
                    if t in ('ruby','emerald','strawberry') and counts[t]>=v[1]:add+=v[0]
                    if t in SUITS and sum(counts[x] for x in SUITS)>=v[2]:add+=v[1]
                sources=[(source,n,None) for source,n in source_counts] if self.positions is None else [(x.type,1,i) for i,x in enumerate(symbols) if i!=j]
                for source,n,i in sources:
                    if not n:continue
                    es=edges(source,t,dark,fifth)
                    for op,value,scope,effect_key in es:
                        # Self-support is the recipient's effect; ordinary buffs belong to the source.
                        owner=t if effect_key in ('dog','bee','ingredient','crab') else source
                        if self.fp.no_effect(owner):continue
                        global_sky=source in ('sun','moon') and (self.count('clear_sky') or 'clear_sky_essence' in self.persistent.get('destroyed_types',[]))
                        effective_scope='global' if global_sky else scope
                        if self.positions is not None:
                            pi,pj=self.positions[i],self.positions[j]
                            if scope=='ray':active=pj in ray_targets(pi,self.directions.get(pi,[]))
                            elif scope=='row':active=pi//5==pj//5
                            elif global_sky:active=True
                            else:active=(pi in self.rules.adjacent(pj,NEIGHBORS) if effect_key in ('dog','bee','ingredient') else pj in self.rules.adjacent(pi,NEIGHBORS))
                            if not active:continue
                        scopes[effective_scope]+=n;active_sources[source if i is None else (source,i)]=n
                        if source=='light_bulb':scopes['transient']+=n
                        if op=='once_add':
                            if effect_key not in once:add+=value;once.add(effect_key)
                        elif op=='add':add+=value*n
                        else:mul*=value**n
                        if t in ('amethyst','pear') and effect_key not in ('dog','ingredient','crab'):growth+=n
                    if not es and not self.fp.no_effect(source) and t in BUFF.get(source,()):unknown+=n
                if t not in STATIC_TYPES|MODELED_SELF|RULE_SOURCES:unknown+=1
                if t=='cat' and (self.count('copycat') or 'copycat_essence' in self.persistent.get('destroyed_types',[])):unknown+=1
                if t in ('dog','ninja','mouse') and (self.count('quigley_the_wolf') or self.count('ninja_and_mouse') or self.count('ninja_and_mouse_essence')):unknown+=1
                shared[key]=(add,mul,growth,scopes,unknown,sum(active_sources.values()))
            add,mul,growth,scopes,unknown,source_count=shared[key];b,m=self.static(s)
            if t in ('rabbit','wine') and not self.fp.no_effect(t) and s.times_displayed+1==CATALOG['symbols'][t]['values'][1]:
                # Repeating evaluation must not mutate shared cached type growth.
                extra=CATALOG['symbols'][t]['values'][0]
            else:extra=0
            result.append((b+add+growth+extra,m*mul,growth+extra,scopes,unknown,source_count))
        return result

def candidate_features(obs,*,incremental=True):
    symbols=[Symbol.parse(s) for s in obs['symbols']];context=Context(obs)
    counts=Counter(s.type for s in symbols);before=context.components(symbols,counts=counts)
    reusable=dict(zip(symbols,before)) if incremental else None
    static_values=[payout(*context.static(x)) for x in symbols]
    static_before=sum(static_values)
    values=np.zeros((len(obs['actions']),len(FIELDS)),np.float64);masks=np.zeros_like(values,dtype=bool)
    cards={c['slot']:c for c in obs['cards']};cache={};zero=(0.,1.,0.,Counter(),0,0)
    def summarize(v,m,role,pairs):
        ds=[decompose(x,y) for x,y in pairs];old=[payout(*x[:2]) for x,y in pairs]
        data=dict(target_count=len(pairs),current_value_sum=sum(old),current_value_max=max(old,default=0),
                  add_delta=sum(d[0] for d in ds),multiply_delta=sum(d[1] for d in ds),interaction_delta=sum(d[2] for d in ds),total_delta=sum(d[3] for d in ds),
                  max_abs_delta=max((abs(d[3]) for d in ds),default=0),overlap_targets=sum(max(x[5],y[5])>=2 and x[:3]!=y[:3] for x,y in pairs),growth_delta=sum(y[2]-x[2] for x,y in pairs))
        for k,x in data.items():v[INDEX[role+'_'+k]]=x;m[INDEX[role+'_'+k]]=True
    for ai,label in enumerate(obs['actions']):
        kind,_,index=label.partition(':')
        if kind not in ('pick','remove'):continue
        removing=kind=='remove';symbol_action=removing or obs['decision_context']['offer_kind']=='symbols'
        s=symbols[int(index)] if removing else apply_bonuses(Symbol(cards[int(index)]['type']),obs['persistent']['bonuses']) if symbol_action else None
        key=(kind,s if symbol_action else cards[int(index)]['type'])
        if key in cache:
            old=cache[key];values[ai]=values[old];masks[ai]=masks[old];continue
        cache[key]=ai;v=values[ai];mask=masks[ai];after_symbols=list(symbols);after_context=context;item_covered=0
        after_counts=counts.copy();changed=set()
        if removing:
            at=int(index)
            after_counts[s.type]-=1;changed.add(s.type)
            if s.type=='oyster':
                after_symbols[at]=apply_bonuses(Symbol('pearl'),obs['persistent']['bonuses'])
                after_counts['pearl']+=1;changed.add('pearl')
            else:after_symbols.pop(at)
        elif symbol_action:
            after_symbols.append(s);after_counts[s.type]+=1;changed.add(s.type)
        else:
            t=cards[int(index)]['type'];items=list(context.items)
            found=next((i for i,x in enumerate(items) if x.type==t),None)
            if found is None:items.append(Item(t))
            else:items[found]=replace(items[found],count=items[found].count+1)
            after_context=Context(obs,items);item_covered=int(t in TYPED_ITEMS)
        after=after_context.components(after_symbols,counts=after_counts,
                                       reuse=reusable if symbol_action else None,changed_types=changed)
        if removing:
            own=[(before[at],after[at] if s.type=='oyster' else zero)]
            others=[(b,after[j if s.type=='oyster' or j<at else j-1]) for j,b in enumerate(before) if j!=at]
        elif symbol_action:
            # Incoming synergy excludes the candidate's standalone value.
            base=context.static(s);own=[((base[0],base[1],0.,Counter(),0,0),after[-1])];others=list(zip(before,after[:-1]))
        else:own=[];others=list(zip(before,after))
        others=[(x,y) for x,y in others if x[:3]!=y[:3] or x[4]!=y[4]]
        summarize(v,mask,'self',own);summarize(v,mask,'others',others)
        pairs=own+others;scope=Counter()
        for x,y in pairs:
            for k in ('adjacent','row','ray','global','transient'):scope[k]+=max(x[3][k],y[3][k])
        if symbol_action:
            # Keep the original summation order (including oyster -> pearl),
            # but reuse unchanged payouts rather than rehash every Symbol.
            after_static=list(static_values)
            if removing:
                if s.type=='oyster':after_static[at]=payout(*context.static(after_symbols[at]))
                else:after_static.pop(at)
            else:after_static.append(payout(*context.static(s)))
            static_delta=sum(after_static)-static_before
        else:static_delta=sum(payout(*after_context.static(x)) for x in after_symbols)-static_before
        data=dict(static_delta=static_delta,adjacency_links=scope['adjacent']+scope['row'],ray_links=scope['ray'],global_links=scope['global'],transient_links=scope['transient'],
                  unmodeled_links=sum(max(x[4],y[4]) for x,y in pairs)+int(not symbol_action and not item_covered),
                  over_capacity_targets=sum(max(x[3]['adjacent'],y[3]['adjacent'])>8 or len(after_symbols)>20 for x,y in pairs),static_item_covered=item_covered)
        for k,x in data.items():v[INDEX[k]]=x;mask[INDEX[k]]=True
    # An unrepresentable algebraic stack must not masquerade as a finite estimate.
    if not np.isfinite(values).all():raise ValueError('Nonfinite economic potential')
    values=np.sign(values)*np.log1p(np.abs(values))
    return values.astype(np.float32),masks
