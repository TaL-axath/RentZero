"""Learn when to remove separately from which inventory entry to remove."""
import math
import torch
from torch import nn
from torch.nn import functional as F

VERSION='capacity-v1'
BANDS=('under','full','over')


class RemovalTiming(nn.Module):
    """A conditional split of the existing spin + removal probability mass."""
    def __init__(self,d,encoder,config):
        super().__init__()
        self.split=config['version']=='capacity-v2'
        if not self.split and config['version']!=VERSION:raise ValueError('Unknown removal timing model')
        self.spin=encoder.action_kinds['spin'];self.remove=encoder.action_kinds['remove']
        self.empty=encoder.columns['empty_capacity'];self.overflow=encoder.columns['overflow_size']
        bands=('within','over') if self.split else BANDS
        self.prior=nn.Linear(len(bands),1,bias=False)
        with torch.no_grad():
            for j,k in enumerate(bands):
                p=config[k]
                if not 0<p<1:raise ValueError('Invalid removal prior')
                self.prior.weight[0,j]=math.log(p/(1-p))
        self.residual=nn.Sequential(nn.LayerNorm(2*d),nn.Linear(2*d,64),nn.GELU(),nn.Linear(64,1))
        nn.init.zeros_(self.residual[-1].weight);nn.init.zeros_(self.residual[-1].bias)

        if self.split:
            from copy import deepcopy
            self.within=deepcopy(self.residual)

    def forward(self,b,x,g,logits):
        spin=(b['action_kinds']==self.spin)&b['action_mask']
        remove=(b['action_kinds']==self.remove)&b['action_mask']
        active=spin.any(1,keepdim=True)&remove.any(1,keepdim=True)
        v=b['token_values'][:,0]
        under=v[:,self.empty]>0;over=v[:,self.overflow]>0
        band=torch.stack((~over,over) if self.split else (under,~(under|over),over),1).float()
        # The conditional target policy is unchanged. Do not backpropagate
        # timing preferences through its probabilities.
        target=logits.masked_fill(~remove,-1e9).log_softmax(-1)
        weights=target.detach().exp()*remove
        ref=b['action_targets'].clamp_min(0)
        # Gather just the action targets, independently of inventory order.
        candidate=x.gather(1,ref.unsqueeze(-1).expand(-1,-1,x.shape[-1]))
        pooled=torch.bmm(weights.unsqueeze(1),candidate).squeeze(1)
        context=torch.cat((g,pooled),1)
        correction=self.residual(context)
        if self.split:
            correction=torch.where(over[:,None],correction,self.within(context))
        gate=self.prior(band)+correction
        pool=spin|remove
        mass=logits.masked_fill(~pool,-1e9).logsumexp(-1,keepdim=True)
        split=torch.where(remove,F.logsigmoid(gate)+target,F.logsigmoid(-gate))
        return torch.where(active&pool,mass+split,logits)


def greedy_actions(model,logits,b):
    """Compare total removal mass with spin, then take the best target."""
    head=getattr(model,'removal_timing',None)
    if head is None:return logits.argmax(-1)
    remove=(b['action_kinds']==head.remove)&b['action_mask']
    spin=(b['action_kinds']==head.spin)&b['action_mask']
    yes=logits.masked_fill(~remove,-torch.inf)
    no=logits.masked_fill(remove,-torch.inf)
    active=remove.any(1)&spin.any(1)
    prefer=yes.logsumexp(-1)>no.amax(-1)
    return torch.where(active,torch.where(prefer,yes.argmax(-1),no.argmax(-1)),logits.argmax(-1))


def timing_entropy_correction(logits,probs,b,head,coeff,gate_coeff):
    """Replace binary entropy strength and cancel target-count incentive.

    H(spin, targets) = H(p) + p H(targets). Stop the gradient from p H(targets)
    to p without changing the target policy's entropy gradient.
    """
    remove=(b['action_kinds']==head.remove)&b['action_mask']
    spin=(b['action_kinds']==head.spin)&b['action_mask']
    both=remove.any(1)&spin.any(1)
    target=logits.masked_fill(~remove,-1e9).log_softmax(-1)
    cond=-(target.exp()*target).sum(1).detach()
    yes=(probs*remove).sum(1);total=yes+(probs*spin).sum(1)
    p=yes/total.clamp_min(1.e-12)
    h=-(p*p.clamp_min(1.e-12).log()+(1-p)*(1-p).clamp_min(1.e-12).log())
    if isinstance(gate_coeff,dict):
        over=b['token_values'][:,0,head.overflow]>0
        gate_coeff=torch.where(over,gate_coeff['over'],gate_coeff['within'])
    adjust=(gate_coeff-coeff)*h+coeff*(p.detach()-p)*cond
    return (both*total.detach()*adjust).mean()
