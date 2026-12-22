"""An unordered state encoder with rule-conditioned attention and action-conditioned forecasts."""
import math
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from training_workers import compact
from pure_relations import FEATURES
import candidate_economics as economics
import rent_features
from training_model import tensor_batch
from pure_encoding import FIELDS
import pure_relations as rules
from pure_draft import RARITIES
from training_arrays import ESSENCE_DIM
HORIZONS=(1,5,10,20)
FLOWS=('mean','std','low','high','trend','size','removals','rerolls','items','growth','cash','inventory_change','removed','item_change')
BINARY=('rent1','rent2','rent3','boss','win')
AUX=len(HORIZONS)*len(FLOWS)+len(BINARY)
NEXT_INCOME=len(BINARY)+HORIZONS.index(1)*len(FLOWS)+FLOWS.index('mean')
SPEC=dict(width=256,layers=8,heads=8,ff=1024,edge_layers=[0,4],version='rentzero-v2.1')
def tables(enc):
    # Combine simultaneous relations without dropping e.g. a consume+grow edge.
    n=len(enc.ids)
    fwd=np.zeros((n,n),np.int64)
    graph=(rules.CONSUME,rules.BUFF,rules.SUPPORT,rules.GROW,rules.SPAWN,rules.HARM,rules.PROTECT,rules.ITEM_TARGETS)
    for b,links in enumerate(graph):
        for name,others in links.items():
            i=enc.ids.get(('item:' if b==7 else 'symbol:')+name)
            if i is None:continue
            for t in others:
                j=enc.ids.get('symbol:'+t)
                if j:fwd[i,j]|=1<<b
    freq=np.zeros((n,4),np.float32)
    for t,row in rules.CATALOG['symbols'].items():
        if row['rarity'] in RARITIES:freq[enc.ids['symbol:'+t],RARITIES.index(row['rarity'])]=1
    freq/=freq.sum(0).clip(min=1)
    # Marginal mass of compatible types under each rarity, before availability overrides.
    coverage=((fwd!=0)@freq)
    roles=np.stack([((fwd & (1<<i))!=0).sum(1)for i in range(8)],-1)
    cover=np.column_stack([np.log1p(roles),coverage]).astype('f')
    both=fwd|(fwd.T<<8)
    codes,index=np.unique(both,return_inverse=True)
    bits=((codes[:,None]>>np.arange(16))&1).astype('f')
    return torch.from_numpy(index.reshape(n,n)),torch.from_numpy(bits),torch.from_numpy(cover)

class _RelationLookup(torch.autograd.Function):
    """Pattern 0 is the constant all-zero row. Only actual links contribute gradients."""
    @staticmethod
    def forward(ctx,weight,edges,links):
        ctx.save_for_backward(edges,*links)
        ctx.rows=len(weight)
        return F.embedding(edges,weight)
    @staticmethod
    def backward(ctx,grad):
        edges,*idx=ctx.saved_tensors
        idx=tuple(idx)
        accum=grad.new_zeros((ctx.rows,grad.shape[-1]),dtype=torch.float32)
        accum.index_add_(0,edges[idx],grad[idx].float())
        return accum.to(grad.dtype),None,None

class Block(nn.Module):
    def __init__(self,d,h,ff,relation):
        super().__init__()
        self.norm=nn.LayerNorm(d);self.ffnorm=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d);self.proj=nn.Linear(d,d);self.h=h
        self.ff=nn.Sequential(nn.Linear(d,ff),nn.GELU(),nn.Linear(ff,d))
        self.bias=nn.Parameter(torch.randn(16,h)*.07) if relation else None
    def forward(self,x,mask,edges,patterns,links=None):
        b,t,d=x.shape
        q,k,v=self.qkv(self.norm(x)).view(b,t,3,self.h,d//self.h).permute(2,0,3,1,4).unbind()
        bias=mask
        if self.bias is not None:
            weight=patterns@self.bias
            raw=F.embedding(edges,weight) if links is None else _RelationLookup.apply(weight,edges,links)
            bias=raw.permute(0,3,1,2).masked_fill(~mask,-torch.inf).contiguous()
        z=F.scaled_dot_product_attention(q,k,v,attn_mask=bias)
        x=x+self.proj(z.transpose(1,2).reshape(b,t,d))
        return x+self.ff(self.ffnorm(x))

class V2(nn.Module):
    @classmethod
    def from_spec(cls,e,spec):
        return cls(e,dual=spec.get('dual',False),income_policy=spec.get('income_policy',False))

    def __init__(self,e,*,dual=False,income_policy=False):
        super().__init__()
        d=SPEC['width']
        self.schema=e.fingerprint
        self.ids=nn.Embedding(len(e.ids),d,padding_idx=0)
        self.kinds=nn.Embedding(len(e.kinds),d,padding_idx=0)
        self.acts=nn.Embedding(len(e.action_kinds),d,padding_idx=0)
        for name,a in zip(('edges','patterns','coverage'),tables(e)):
            self.register_buffer(name,a,persistent=False)
        self.slot=FIELDS.index('slot_index');self.slot_kinds=[e.kinds[k] for k in ('board_cell','control_state')]
        self.slot_kind=e.kinds['draw_slot'];self.dist=e.ids['distribution:ordinary']
        self.p=FIELDS.index('p_common')
        self.active_kinds=tuple(e.kinds[k] for k in ('symbol','item','candidate','board_cell'))
        self.features=nn.Linear(2*len(FIELDS)+13,d)
        self.project=nn.Sequential(nn.Linear(2*(len(FEATURES)+len(economics.FIELDS))+len(rent_features.FIELDS)+2,d),nn.GELU(),nn.Linear(d,d))
        self.essence=nn.Linear(ESSENCE_DIM,d,bias=False)
        self.blocks=nn.ModuleList(Block(d,SPEC['heads'],SPEC['ff'],i in SPEC['edge_layers'])for i in range(SPEC['layers']))
        self.norm=nn.LayerNorm(d)
        self.pool=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.LayerNorm(d))
        self.after=nn.Sequential(nn.Linear(4*d,2*d),nn.GELU(),nn.Linear(2*d,d),nn.LayerNorm(d))
        self.policy=nn.Linear(d,1)
        self.value=nn.Sequential(nn.Linear(d,128),nn.GELU(),nn.Linear(128,1))
        self.forecast=nn.Sequential(nn.Linear(d,256),nn.GELU(),nn.Linear(256,AUX))
        # Learned per-kind mass, independent of number of legal removal/toggle targets.
        self.offset=nn.Parameter(torch.zeros(len(e.action_kinds)))
        for label,weight in {'remove':.12,'toggle':.018,'reroll':.18,'use':.25,'skip':.65}.items():
            self.offset.data[e.action_kinds[label]]=math.log(weight)
        self.grouped=tuple(e.action_kinds[k] for k in ('pick','remove','toggle','use'))
        nn.init.normal_(self.policy.weight,0,.001);nn.init.zeros_(self.policy.bias)
        nn.init.zeros_(self.value[-1].weight);nn.init.constant_(self.value[-1].bias,-2.)
        self.rent_value=None
        if dual:
            self.rent_value=nn.Sequential(nn.Linear(d,128),nn.GELU(),nn.Linear(128,1))
            nn.init.zeros_(self.rent_value[-1].weight)
            nn.init.constant_(self.rent_value[-1].bias,-math.log(2.))
        self.income_policy=None
        if income_policy:self.enable_income_policy()

    def enable_income_policy(self):
        """Append the state-dependent income coefficient without touching the rollout RNG."""
        if self.income_policy is not None:raise ValueError('Income policy already enabled')
        with torch.random.fork_rng(devices=[]):
            head=nn.Linear(self.policy.in_features,1,device='cpu')
            nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
        self.income_policy=head.to(self.policy.weight).train(self.training)

    @torch.no_grad()
    def next_income(self,y):
        # Keep the auxiliary head's asinh(net coins / 40) units and FP32 path.
        # Compute just the one output row for all candidates. The full selected
        # action forecast below retains its independent supervised gradient.
        hidden=self.forecast[1](self.forecast[0](y.float()))
        output=self.forecast[2]
        row=slice(NEXT_INCOME,NEXT_INCOME+1)
        return F.linear(hidden,output.weight[row],output.bias[row]).squeeze(-1)

    def forward(self,b,*,amp=True,sparse_links=False,packed=None):
        ids=b['token_ids'];kinds=b['token_kinds'];ok=b['token_mask']
        attrs=b['token_attributes'].masked_fill(~b['attribute_mask'],0)
        a=F.embedding_bag(attrs.flatten(0,1),self.ids.weight,mode='sum',padding_idx=0).view(*ids.shape,-1)
        a=a/b['attribute_mask'].sum(-1,keepdim=True).clamp_min(1)
        values=torch.cat([b['token_values'],b['value_mask'].float()],-1)
        ordinary=(kinds==self.slot_kind)&(attrs==self.dist).any(-1)
        probs=(values[:,:,self.p:self.p+4]*ordinary.unsqueeze(-1)).sum(1)/ordinary.sum(1,keepdim=True).clamp_min(1)
        # All menu positions are hidden. Real board positions remain observable.
        board=(kinds==self.slot_kinds[0])|(kinds==self.slot_kinds[1])
        for col in (self.slot,self.slot+len(FIELDS)):values[:,:,col].masked_fill_(~board,0)
        cov=self.coverage[ids]
        values=torch.cat([values,cov,(cov[:,:,-4:]*probs[:,None]).sum(-1,keepdim=True)],-1)
        x=self.ids(ids)+self.kinds(kinds)+a+self.features(values)
        active=(kinds==self.active_kinds[0])|(kinds==self.active_kinds[1])|(kinds==self.active_kinds[2])|(kinds==self.active_kinds[3])
        ref=ids.masked_fill(~active,0)
        edges=self.edges[ref[:,:,None],ref[:,None,:]]
        links=edges.nonzero(as_tuple=True) if sparse_links and torch.is_grad_enabled() else None
        mask=ok[:,None,None,:]
        actions=b['action_kinds'];valid=b['action_mask']
        target=b['action_targets'].clamp_min(0)
        with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=amp and x.is_cuda):
            base=torch.cat([b['relations'],b['economics'],b['budget'],b['action_values']],-1)
            if packed is None:
                act=self.acts(actions)+self.project(base)
                bound=act.masked_fill(~(valid & (target>0)).unsqueeze(-1),0.)
                x=x.scatter_add(1,target.unsqueeze(-1).expand_as(bound),bound)
            else:
                # Legal actions are a prefix in each row. Keep their exact order.
                rows=packed//actions.shape[1]
                def take(value):return value.flatten(0,1).index_select(0,packed)
                act=self.acts(take(actions))+self.project(take(base))
                dst=take(target)
                bound=act.masked_fill((dst==0).unsqueeze(-1),0.)
                offsets=rows*x.shape[1]
                x=x.flatten(0,1).index_add(0,offsets+dst,bound).view_as(x)
            for block in self.blocks:x=block(x,mask,edges,self.patterns,links)
            x=self.norm(x)
            g=self.pool(torch.cat([x[:,0],(x*ok.unsqueeze(-1)).sum(1)/ok.sum(1,keepdim=True)],-1))
            if 'essence_context' in b:g=g+self.essence(b['essence_context'])
            def get(index):
                if packed is not None:
                    j=take(index)
                    r=x.flatten(0,1).index_select(0,offsets+j.clamp_min(0))
                    return r.masked_fill((j<0).unsqueeze(-1),0.)
                r=x.gather(1,index.clamp_min(0).unsqueeze(-1).expand(-1,-1,x.shape[-1]))
                return r.masked_fill((index<0).unsqueeze(-1),0.)
            # The afterstate representation sees only public pre-action quantities.
            pooled=g[:,None,:].expand_as(act) if packed is None else g.index_select(0,rows)
            y=self.after(torch.cat([pooled,get(b['action_targets']),act,get(b['action_distributions'])],-1))
            score=self.policy(y).squeeze(-1).float()
            v=self.value(g).squeeze(-1).float()
            if self.rent_value is not None:
                v=torch.stack([v,self.rent_value(g).squeeze(-1).float()],-1)
        if self.income_policy is not None:
            # One coefficient per menu. Only income differences change probabilities.
            scale=self.income_policy(g.float())
            if packed is not None:scale=scale.squeeze(-1).index_select(0,rows)
            score=score+scale*self.next_income(y)
        if packed is not None:
            score=score.new_zeros(actions.numel()).scatter_(0,packed,score).view_as(actions)
        count=score.new_zeros((len(score),len(self.offset))).scatter_add_(1,actions,valid.float())
        prior=self.offset[actions]-count.gather(1,actions).clamp_min(1).log()
        return (score+prior).masked_fill(~valid,-1e9),v,y
    def predict(self,y,index,valid=None):
        if y.ndim==2:
            lengths=valid.sum(1)
            return self.forecast(y.index_select(0,lengths.cumsum(0)-lengths+index).float())
        return self.forecast(y[torch.arange(len(y),device=y.device),index].float())

def greedy(net,logits,b):
    # Compare total group mass for actions with many targets, then choose a member.
    z=logits
    for kind in net.grouped:
        match=(b['action_kinds']==kind)&b['action_mask']
        group=logits.masked_fill(~match,-1.e9)
        best=group.argmax(-1,keepdim=True)
        one=torch.zeros_like(match).scatter_(1,best,True)
        z=torch.where(match,torch.where(one,group.logsumexp(-1,keepdim=True),-1.e9),z)
    return z.argmax(-1)
