"""Board-only action values. Fixed action 0 = skip, 1..5 = columns, 6..195 = swaps.
The network sees public observations only, never spins a reel or calls settlement.
"""
from pathlib import Path
import sys,math,itertools
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lbal-env'))
import torch
import numpy as np
from torch import nn
from pure_controls import BOARD_ITEMS
from pure_items import CATALOG,ItemRules
from pure_logic import NEIGHBORS,UnsupportedRule
from pure_relations import GROW,CONSUME,BUFF,SUPPORT
from pure_encoding import DISPLAY_TIMERS,PAYOUT_TIMERS

VERSION='board-delta-v1'
SYMS=sorted(CATALOG['symbols'])
SID={name:i for i,name in enumerate(SYMS)}
IID={name:i for i,name in enumerate(sorted(CATALOG['items']))}
PAIRS=list(itertools.combinations(range(20),2))
LABELS=['board_skip']+[f'respin:{i}' for i in range(5)]+[f'swap:{a}:{b}' for a,b in PAIRS]
LINK=np.zeros((len(SYMS),len(SYMS),4),np.float32)
for k,table in enumerate([CONSUME,GROW,BUFF,SUPPORT]):
    for src,targets in table.items():
        for t in targets:
            LINK[SID[src],SID[t],k]=1
LINK=np.maximum(LINK,LINK.transpose(1,0,2))


def encode(obs):
    ctx=obs['decision_context']
    op=BOARD_ITEMS.index(ctx['board_items'][0])
    cells=ctx['board']
    if len(cells)!=20:raise ValueError('Board must have 20 visible cells')
    rules=ItemRules(obs['items'],UnsupportedRule,obs['persistent'],dict(fine_print=obs['boss']['fine_print']))
    adj=np.zeros((20,20),np.float32)
    mult=np.ones(20,np.float32)
    for _,positions,scale in ctx['board_multipliers']:mult[positions]*=scale
    ids=np.empty(20,np.int64)
    feat=np.empty((20,11),np.float32)
    inv=np.zeros(len(SYMS),np.float32)
    for s in obs['symbols']:inv[SID[s['type']]]+=1.
    for cell in cells:
        i=cell['position'];s=cell['symbol'];t=s['type']
        ids[i]=SID[t]
        if t!='empty':inv[ids[i]]-=1
        adj[i,list(rules.adjacent(i,NEIGHBORS))]=1
        adj[i,i]=0
        value=float(CATALOG['symbols'][t]['value'])+s.get('permanent_bonus',0)
        feat[i]=(value/5,math.log(max(.001,s.get('permanent_multiplier',1))),math.log1p(s.get('saved_value',0)),
                 s.get('times_displayed',0)/20 if t in DISPLAY_TIMERS else 0,
                 s.get('times_coins_given',0)/5 if t in PAYOUT_TIMERS else 0,
                 mult[i]-1,i%5/4,i//5/3,t=='empty',rules.fine_print.no_effect(t),adj[i].sum()/8)
    info=np.zeros(len(IID)+48,np.float32)
    for it in obs['items']:
        if not it['disabled']:info[IID[it['type']]]=math.log1p(it['count'])
    for clause in obs['boss']['fine_print']:info[len(IID)+int(clause['num'])]=1
    info[-10+op]=1
    info[-6:]=[obs['rent_paid']/12,obs['spins_left']/10,len(obs['symbols'])/30,
               rules.active[BOARD_ITEMS[op]].saved_value/7,len(ctx['board_items'])/4,obs['boss']['active']]
    return ids,feat,adj,info,inv,op


def pack(states):
    return tuple(torch.as_tensor(np.stack(x)) for x in zip(*states))


class BoardNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(len(SYMS),32)
        self.context=nn.Sequential(nn.Linear(len(IID)+48+32,64),nn.SiLU(),nn.Linear(64,32))
        self.cells=nn.Sequential(nn.Linear(32+11+32,64),nn.SiLU(),nn.Linear(64,48))
        self.local=nn.Sequential(nn.Linear(48*2+4,64),nn.SiLU(),nn.Linear(64,48))
        self.swap=nn.Sequential(nn.Linear(48*2+4+32,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
        self.column=nn.Sequential(nn.Linear(48*2+32,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
        self.register_buffer('links',torch.from_numpy(LINK),persistent=False)
        self.register_buffer('pairs',torch.tensor(PAIRS).T.contiguous(),persistent=False)

    def forward(self,inputs,*,only=None):
        ids,f,adj,info,inv,op=inputs
        b=len(ids)
        outside=inv@self.emb.weight/inv.sum(-1,keepdim=True).clamp_min(1)
        g=self.context(torch.cat((info,outside),-1))
        cell=self.cells(torch.cat((self.emb(ids),f,g[:,None].expand(-1,20,-1)),-1))
        near=adj@cell/adj.sum(-1,keepdim=True).clamp_min(1)
        # Board edges describe possible interactions, not their payout.
        links=self.links[ids[:,:,None],ids[:,None,:]]
        around=(adj@links.flatten(2)).view(b,20,20,4)
        own=around.diagonal(dim1=1,dim2=2).transpose(1,2)
        h=self.local(torch.cat((cell,near,own),-1))+cell
        if only!='swap':
            columns=h.view(b,4,5,-1)
            col=self.column(torch.cat((columns.mean(1),columns.amax(1),g[:,None].expand(-1,5,-1)),-1)).squeeze(-1)
            if only=='column':return col
        i,j=self.pairs
        # Remove the two moving endpoints from the destination neighborhoods.
        diag=links.diagonal(dim1=1,dim2=2).transpose(1,2)
        delta=around[:,i,j]+around[:,j,i]-own[:,i]-own[:,j]
        delta=delta+adj[:,i,j,None]*(links[:,i,j]-diag[:,j])+adj[:,j,i,None]*(links[:,j,i]-diag[:,i])
        pair=torch.cat((h[:,i]+h[:,j],(h[:,i]-h[:,j]).abs(),delta,g[:,None].expand(-1,len(i),-1)),-1)
        swap=self.swap(pair).squeeze(-1)
        if only=='swap':return swap
        return torch.cat((col.new_zeros((b,1)),col.masked_fill(op[:,None]>=2,-torch.inf),
                          swap.masked_fill(op[:,None]<2,-torch.inf)),1)

    @torch.inference_mode()
    def choose(self,obs):
        legal=obs['actions']
        values=self(pack([encode(obs)]))[0]
        return max(legal,key=lambda action:values[LABELS.index(action)].item())
