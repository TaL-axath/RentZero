"""Small independent cases for paired inference and deduplication."""
from analyze_decision_research import paired, holm, wilson, summarize

assert paired({0:True,1:False},{0:False,1:True})['win_rate_delta']==0
assert paired(dict.fromkeys(range(16),True),dict.fromkeys(range(16),False))['p_one_sided']==1/65536
assert paired({0:True},{0:True})['p_one_sided']==1
assert paired({0:True,1:True},{1:False})['n']==1
assert holm([.01,.02,.5])==[.03,.04,.5]
assert wilson(16,16)[0]<.81 and wilson(0,16)[1]>.19
row=dict(seed=12,action_count=5,episode_id=0,category='item_skip',bucket='item_skip:cash_high',
         observation=dict(rent_paid=7,coins=900,symbols=[]),actions=['skip','pick:0'],chosen_action='skip')
pool=dict(states=[row,dict(row,category='other')])
records=[dict(state_id=sid,action=a,replicate=r,won=a=='pick:0',future_seed=13_000_000_000+sid*100_000+r)
         for sid in range(2) for a in row['actions'] for r in range(16)]
report=summarize(pool,records,16)
assert report['unique_states']==1 and report['duplicate_states']==1
assert len(report['positive_screens'])==1 and report['comparisons']==1
assert report['states'][0]['categories']==['item_skip','other']
assert summarize(pool,records[:1],16)['complete_states']==0
fresh=[dict(r,replicate=r['replicate']+16,future_seed=r['future_seed']+16) for r in records]
assert summarize(pool,fresh,16,16,{0})['complete_states']==1
assert summarize(pool,records,16,16,{0})['complete_states']==0
try:summarize(pool,records,16,0,{1})
except ValueError:pass
else:raise AssertionError('alias confirmation ID accepted')
try:summarize(pool,records+[records[0]],16)
except ValueError:pass
else:raise AssertionError('duplicate branch accepted')
print('PASS: paired signs, exact tails, Holm, saturation uncertainty, state dedup, partial results, duplicate rejection')
