"""Owned contiguous encoder buffers; no reused storage can alias a rollout."""
import numpy as np


class EncodingArrays:
    def __init__(self,fields,capacity=256):
        self.n=0;self.k=1;self.capacity=capacity
        self.values=np.empty((capacity,fields),np.float32)
        self.masks=np.empty((capacity,fields),np.bool_)
        self.ids=[];self.kinds=[];self.attrs=[]

    def row(self,base):
        if self.n==self.capacity:
            self.capacity*=2
            for name in ('values','masks'):
                old=getattr(self,name);new=np.empty((self.capacity,old.shape[1]),old.dtype)
                new[:self.n]=old[:self.n];setattr(self,name,new)
        values=self.values[self.n];masks=self.masks[self.n]
        if base is None:values.fill(0);masks.fill(False)
        else:values[:]=base[0];masks[:]=base[1]
        return values,masks

    def emit(self,kind,identity,attrs):
        self.ids.append(identity);self.kinds.append(kind);self.attrs.append(attrs)
        self.k=max(self.k,len(attrs));self.n+=1
        return self.n-1

    def finish(self,actions):
        attrs=np.zeros((self.n,self.k),np.int64);mask=np.zeros((self.n,self.k),np.bool_)
        for i,a in enumerate(self.attrs):attrs[i,:len(a)]=a;mask[i,:len(a)]=True
        # Trim by copy: returned observations own their storage, including after growth.
        result=dict(token_ids=np.asarray(self.ids,np.int64),token_kinds=np.asarray(self.kinds,np.int64),
                    token_values=self.values[:self.n].copy(),value_mask=self.masks[:self.n].copy(),
                    token_attributes=attrs,attribute_mask=mask)
        for key,dtype in [('kind',np.int64),('target',np.int64),('distribution',np.int64),('values',np.float32)]:
            out={'kind':'action_kinds','target':'action_targets','distribution':'action_distributions','values':'action_values'}[key]
            result[out]=np.asarray([a[key] for a in actions],dtype=dtype)
        result['action_values']=result['action_values'].reshape(len(actions),2)
        return result
