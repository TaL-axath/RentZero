"""Ragged, read-only rollout inputs cached on device; batch shapes stay identical."""
import numpy as np
import torch
from training_arrays import state_arrays,token_count,action_count
from training_arrays import policy_heads,essence_batch,ESSENCE_DIM
from pure_encoding import FIELDS

class RolloutCache:
    def __init__(self,encoder,states,device,targets=None,max_mb=512,reclaim_memory=True,compact=False):
        self.batch_data=None;self.targets={};self.bytes=0;self.reason=None
        self.memory_reclaimed=False
        self.compact=compact
        if any(s['schema_sha256']!=encoder.fingerprint for s in states):raise ValueError('Mixed encoder schemas')
        prepared=[s['_arrays'] if '_arrays' in s else state_arrays(s) for s in states]
        self.nt=np.asarray([token_count(s) for s in states],dtype=np.int64)
        self.na=np.asarray([action_count(s) for s in states],dtype=np.int64)
        self.nk=np.asarray([a['token_attributes'].shape[1] for a in prepared],dtype=np.int64)
        n=len(states);t=int(self.nt.sum());a=int(self.na.sum());k=int(self.nk.max())
        extra=sum(2*s.shape[1] for name in ('relations','economics') if (s:=states[0].get(name)) is not None)
        estimate=t*(16+5*len(FIELDS)+9*k)+a*(32+4*extra)+n*40
        if 'budget' in states[0]:estimate+=a*states[0]['budget'].shape[1]*4
        self.timing=np.fromiter(('essence_context' in s for s in states),bool,count=n)
        if self.timing.any():estimate+=4*n*ESSENCE_DIM
        estimate+=sum(v.nbytes for v in (targets or {}).values())
        if estimate>max_mb*2**20:self.reason='configured_memory_limit';return
        if torch.device(device).type=='cuda':
            free,_=torch.cuda.mem_get_info(device)
            # Driver free memory excludes unused blocks held by PyTorch. Only
            # under pressure, release those blocks and recheck actual free
            # memory; never count fragmented/reserved blocks as guaranteed space.
            if reclaim_memory and estimate>max(0,free-1024*2**20):
                with torch.cuda.device(device):torch.cuda.empty_cache()
                self.memory_reclaimed=True
                free,_=torch.cuda.mem_get_info(device)
            if estimate>max(0,free-1024*2**20):self.reason='device_memory_reserve';return
        raw={}
        for key in ('token_ids','token_kinds','token_values','value_mask','action_kinds','action_targets','action_distributions','action_values'):
            raw[key]=np.concatenate([x[key] for x in prepared],axis=0)
        raw['token_attributes']=np.zeros((t,k),np.int64);raw['attribute_mask']=np.zeros((t,k),bool)
        offset=0
        for x,nt,nk in zip(prepared,self.nt,self.nk):
            for key in ('token_attributes','attribute_mask'):raw[key][offset:offset+nt,:nk]=x[key]
            offset+=nt
        raw['policy_head']=policy_heads(encoder,raw['token_attributes'][np.cumsum(self.nt)-self.nt])
        if 'budget' in states[0]:raw['budget']=np.concatenate([s['budget'] for s in states])
        if self.timing.any():raw['essence_context']=essence_batch(states)
        for name,hashkey in [('relations','relation_sha256'),('economics','economic_sha256')]:
            if name in states[0]:
                if name=='relations':
                    from pure_relations import FINGERPRINT
                else:
                    from candidate_economics import FINGERPRINT
                if any(s.get(hashkey)!=FINGERPRINT for s in states):raise ValueError('Feature schema mismatch')
                maskkey='relation_mask' if name=='relations' else 'economic_mask'
                raw[name]=np.concatenate([np.concatenate((s[name],s[maskkey]),axis=1) for s in states],axis=0).astype(np.float32)
            elif any(name in s for s in states):raise ValueError('Mixed feature schemas')
        if compact:
            for key in ('token_ids','token_kinds','token_attributes'):
                v=raw[key]
                if v.min()>=0 and v.max()<=32767:raw[key]=v.astype(np.int16)
            raw['value_mask']=np.packbits(raw['value_mask'],axis=1,bitorder='little')
            self.shifts=torch.arange(8,device=device,dtype=torch.uint8)
        self.batch_data={key:torch.as_tensor(value,device=device) for key,value in raw.items()}
        self.lengths_t=torch.as_tensor(self.nt,device=device);self.lengths_a=torch.as_tensor(self.na,device=device)
        self.offsets_t=torch.as_tensor(np.r_[0,np.cumsum(self.nt)[:-1]],device=device)
        self.offsets_a=torch.as_tensor(np.r_[0,np.cumsum(self.na)[:-1]],device=device)
        self.targets={name:torch.as_tensor(value,device=device) for name,value in (targets or {}).items()}
        self.bytes=sum(v.numel()*v.element_size() for v in list(self.batch_data.values())+list(self.targets.values()))+n*32

    @property
    def enabled(self):return self.batch_data is not None

    def batch(self,index,*,packed=False):
        if not self.enabled:raise RuntimeError('Cache unavailable')
        nt=int(self.nt[index].max());na=max(1,int(self.na[index].max()));nk=int(self.nk[index].max())
        device=self.batch_data['policy_head'].device;ids=torch.as_tensor(index,dtype=torch.long,device=device)
        ti=torch.arange(nt,device=device)[None,:];ai=torch.arange(na,device=device)[None,:]
        tm=ti<self.lengths_t[ids,None];am=ai<self.lengths_a[ids,None]
        tx=(self.offsets_t[ids,None]+ti).clamp_max(len(self.batch_data['token_ids'])-1)
        ax=(self.offsets_a[ids,None]+ai).clamp_max(max(0,len(self.batch_data['action_kinds'])-1))
        result=dict(token_mask=tm,action_mask=am)
        if packed:
            from packed_encoder import layout
            result['packed_layout']=layout(self.nt[index],nt,device)
        for key,value in self.batch_data.items():
            if key=='policy_head':result[key]=value[ids];continue
            if key=='essence_context':
                if self.timing[index].any():result[key]=value[ids]
                continue
            token=key.startswith('token_') or key in ('attribute_mask','value_mask')
            if key in ('token_attributes','attribute_mask'):value=value[:,:nk]
            if not token and not len(value):
                result[key]=torch.full((len(index),na,*value.shape[1:]),-1 if key in ('action_targets','action_distributions') else 0,dtype=value.dtype,device=device);continue
            gathered=value[tx if token else ax];mask=tm if token else am
            if gathered.ndim==3:mask=mask.unsqueeze(-1)
            result[key]=gathered & mask if gathered.dtype==torch.bool else torch.where(mask,gathered,-1 if key in ('action_targets','action_distributions') else 0)
        if self.compact:
            for key in ('token_ids','token_kinds','token_attributes'):result[key]=result[key].long()
            mask=result['value_mask'].unsqueeze(-1)
            result['value_mask']=((mask >> self.shifts)&1).flatten(2)[:,:,:len(FIELDS)].bool()
            # Derive legal positions from host lengths without a CUDA nonzero sync.
            valid=(np.arange(na)[None,:]<self.na[index,None]).ravel()
            result['valid_actions']=torch.as_tensor(np.flatnonzero(valid),device=device,dtype=torch.long)
        return result,{key:value[ids] for key,value in self.targets.items()}
