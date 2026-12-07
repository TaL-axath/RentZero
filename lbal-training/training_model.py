"""Entity transformer, three candidate heads, three critics and two auxiliaries."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lbal-env'))
import numpy as np
import torch
from torch import nn
from pure_encoding import StateEncoder,FIELDS


def tensor_batch(encoder,states,device):
    raw=encoder.batch(states);result={}
    integer={'token_ids','token_kinds','token_attributes','action_kinds','action_targets','action_distributions'}
    boolean={'attribute_mask','value_mask','token_mask','action_mask'}
    for key in integer|boolean|{'token_values','action_values'}:
        dtype=np.int64 if key in integer else np.bool_ if key in boolean else np.float32
        result[key]=torch.as_tensor(np.asarray(raw[key],dtype=dtype),device=device)
    heads=[]
    for state in states:
        attrs=state['tokens'][0]['attributes']
        heads.append(1 if encoder.ids['phase:choose_item'] in attrs else 0 if encoder.ids['phase:choose_symbol'] in attrs else 2)
    result['policy_head']=torch.tensor(heads,device=device)
    return result


def mlp(input_dim,hidden,output):return nn.Sequential(nn.Linear(input_dim,hidden),nn.GELU(),nn.Linear(hidden,output))


class PolicyValueNet(nn.Module):
    def __init__(self,encoder,config):
        super().__init__();d=config['width']
        self.content=nn.Embedding(len(encoder.ids),d,padding_idx=0)
        self.kind=nn.Embedding(len(encoder.kinds),d,padding_idx=0)
        self.numeric=nn.Linear(2*len(FIELDS),d)
        self.binding=mlp(d,2*d,d)
        layer=nn.TransformerEncoderLayer(d,config['heads'],config['ff_width'],dropout=0.,activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,config['layers'],norm=nn.LayerNorm(d),enable_nested_tensor=False)
        self.global_mix=mlp(2*d,2*d,d)
        self.action=nn.Embedding(len(encoder.action_kinds),d,padding_idx=0)
        self.cost=nn.Linear(2,d)
        self.policy=nn.ModuleList([mlp(4*d,2*d,1) for _ in range(3)])
        self.values=nn.ModuleList([mlp(d,2*d,1) for _ in range(3)])
        self.rent_aux=mlp(d,2*d,1);self.income_aux=mlp(d,2*d,3)
        for head in self.policy:
            nn.init.orthogonal_(head[-1].weight,gain=.01);nn.init.zeros_(head[-1].bias)
        for head in self.values:nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)

    def forward(self,batch):
        b=batch;attrs=self.content(b['token_attributes'])*b['attribute_mask'].unsqueeze(-1)
        attrs=attrs.sum(2)/b['attribute_mask'].sum(2).clamp_min(1).unsqueeze(-1)
        x=self.content(b['token_ids'])+self.kind(b['token_kinds'])+attrs+self.numeric(torch.cat((b['token_values'],b['value_mask'].float()),-1))
        x=x+self.binding(x)
        x=self.encoder(x,src_key_padding_mask=~b['token_mask'])
        pooled=(x*b['token_mask'].unsqueeze(-1)).sum(1)/b['token_mask'].sum(1).clamp_min(1).unsqueeze(-1)
        g=self.global_mix(torch.cat((x[:,0],pooled),-1));n,a=b['action_targets'].shape;d=x.shape[-1]
        def referenced(key):
            index=b[key];r=x.gather(1,index.clamp_min(0).unsqueeze(-1).expand(-1,-1,d))
            return r*(index>=0).unsqueeze(-1)
        action=self.action(b['action_kinds'])+self.cost(b['action_values'])
        z=torch.cat((g[:,None].expand(-1,a,-1),referenced('action_targets'),action,referenced('action_distributions')),-1)
        scores=torch.stack([head(z).squeeze(-1) for head in self.policy],-1)
        logits=scores.gather(-1,b['policy_head'][:,None,None].expand(-1,a,1)).squeeze(-1)
        logits=logits.masked_fill(~b['action_mask'],-1e9)
        return dict(logits=logits,values=torch.cat([head(g) for head in self.values],-1),rent=self.rent_aux(g).squeeze(-1),income=self.income_aux(g))
