"""Observed future survival labels. Unknown futures stay masked, not failures."""
import numpy as np


def survival_targets(results):
    tmax=len(results);n=len(results[0])
    labels=np.zeros((tmax,n,3),np.float32);mask=np.zeros_like(labels,dtype=bool)
    for actor in range(n):
        future_rent=-1;terminal=None
        for t in reversed(range(tmax)):
            row=results[t][actor]
            if row['done']:
                future_rent=row['rent_after'];terminal=bool(row['won'])
            else:future_rent=max(future_rent,row['rent_after'])
            for h in (1,2):
                target=row['rent_before']+h
                # Normal rent survival is distinct from landlord combat.
                if row['boss_before'] or target>12:continue
                if future_rent>=target:
                    labels[t,actor,h-1]=1;mask[t,actor,h-1]=True
                elif terminal is not None:mask[t,actor,h-1]=True
            if terminal is not None:
                labels[t,actor,2]=terminal;mask[t,actor,2]=True
    return labels.reshape(-1,3),mask.reshape(-1,3)
