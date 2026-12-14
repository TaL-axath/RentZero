"""Two-stage symbol policy with joint probabilities for PPO, KL and greedy MAP."""
from copy import deepcopy
import torch
from torch import nn

VERSION='draft-v1'

class SymbolGate(nn.Module):
    """Independent offer scorer + three-way residual. policy[0] ranks picks only."""
    def __init__(self,d,enc,ranker,version):
        super().__init__()
        if version!=VERSION:raise ValueError('Unknown symbol gate')
        self.pick,self.skip,self.reroll=[enc.action_kinds[k] for k in ('pick','skip','reroll')]
        self.scorer=deepcopy(ranker)
        # The scorer sees each candidate, economics and reroll distribution.
        # The residual can distinguish one strong candidate from many close ones.
        self.context=nn.Sequential(nn.LayerNorm(2*d+4),nn.Linear(2*d+4,64),nn.GELU(),nn.Linear(64,3))
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)

    def forward(self,b,g,x,z,logits,valid):
        kinds=b['action_kinds']
        legal=b['action_mask'] & (b['policy_head']==0)[:,None]
        pick=legal & (kinds==self.pick)
        skip=legal & (kinds==self.skip)
        reroll=legal & (kinds==self.reroll)
        s=self.scorer(z).squeeze(-1)
        if valid is not None:
            s=s.new_full((logits.numel(),),-1e9).scatter_(0,valid,s).view_as(logits)
        # All-masked rows remain finite and never receive a pick action.
        scores=s.masked_fill(~pick,-1e9)
        mass=scores.logsumexp(-1,keepdim=True)
        weights=scores.detach().softmax(-1)*pick
        ref=b['action_targets'].clamp_min(0)
        targets=x.gather(1,ref.unsqueeze(-1).expand(-1,-1,x.size(-1)))
        pool=torch.bmm(weights[:,None],targets).squeeze(1)
        stats=torch.stack((pick.sum(1).float().log1p(),weights.amax(1),
                           skip.any(1).float(),reroll.any(1).float()),1)
        take,pass_,roll=self.context(torch.cat((g,pool,stats),1)).split(1,dim=1)
        # P(i) = P(take) * P(i | take). Keep the old combined logits exactly
        # at migration by subtracting before adding. No gate gradients via ranker.
        norm=logits.masked_fill(~pick,-1e9).logsumexp(-1,keepdim=True)
        result=torch.where(pick,logits+(mass-norm)+take,logits)
        result=torch.where(skip,s+pass_,result)
        return torch.where(reroll,s+roll,result)

    def entropy_correction(self,logits,probs,b,coeff):
        # H = H(branches) + P(take) H(cards | take). Cancel only the
        # derivative of P(take) in the second term. The value stays unchanged.
        pick=(b['policy_head']==0)[:,None] & b['action_mask'] & (b['action_kinds']==self.pick)
        logq=logits.detach().masked_fill(~pick,-1e9).log_softmax(-1)
        cond=-(logq.exp()*logq).sum(-1)
        p=(probs*pick).sum(-1)
        return (coeff*(p.detach()-p)*cond).mean()
