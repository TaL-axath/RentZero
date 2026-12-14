"""Greedy out-of-training calibration on chosen actions, by next rent outcome."""
from collections import Counter

class Audit:
    def __init__(self):
        self.pending=[]
        self.totals=Counter()
    def finish(self,y):
        for baseline,prediction in self.pending:
            t=self.totals
            t['n']+=1;t['paid']+=y
            t['estimate']+=prediction
            t['state_sq']+=(baseline-y)**2
            t['action_sq']+=(prediction-y)**2
            k=str(min(9,int(prediction*10)))
            t[k+'n']+=1;t[k+'estimate']+=prediction;t[k+'paid']+=y
        self.pending.clear()

def combine(episodes):
    totals=Counter()
    for e in episodes:totals.update(e['rent_audit'])
    n=totals['n']
    if not n:return None
    bins=[dict(n=totals[k+'n'],predicted=totals[k+'estimate']/totals[k+'n'],
               observed=totals[k+'paid']/totals[k+'n'],lower=int(k)*.1)
          for k in map(str,range(10)) if totals[k+'n']]
    return dict(n=n,action_brier=totals['action_sq']/n,state_brier=totals['state_sq']/n,
                ece=sum(abs(b['predicted']-b['observed'])*b['n'] for b in bins)/n,bins=bins)
