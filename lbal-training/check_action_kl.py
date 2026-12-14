"""Numerical checks for old-to-new categorical KL, including ragged padding."""
import torch
from logical_ppo import action_kl

def check():
    torch.set_num_threads(1);torch.manual_seed(123)
    p=torch.tensor([[.5,.5,0.],[1.,0.,0.],[.1,.2,.7]])
    q=torch.tensor([[.8,.2,0.],[1.,0.,0.],[.1,.7,.2]])
    legal=p>0
    old=p.log().masked_fill(~legal,-1e9)
    new=q.log().masked_fill(~legal,-1e9).requires_grad_()
    wide=torch.nn.functional.pad(old,(0,8),value=-1e9)
    test=action_kl(wide,new,legal)
    ref=torch.distributions.kl_divergence(torch.distributions.Categorical(p),torch.distributions.Categorical(q))
    torch.testing.assert_close(test,ref)
    assert not test.requires_grad and not action_kl(old,old,legal).any()
    assert test[2]>.03 and old[2,0]==new[2,0]  # sampled action alone could miss the shift
    n=256
    legal=torch.arange(73)[None,:]<torch.randint(1,74,(n,1))
    p,q=[(torch.randn(n,73)*6).masked_fill(~legal,-1e9).log_softmax(1) for _ in range(2)]
    actual=action_kl(p,q,legal)
    ref=torch.distributions.kl_divergence(torch.distributions.Categorical(logits=p.double()),torch.distributions.Categorical(logits=q.double())).float()
    torch.testing.assert_close(actual,ref,atol=3e-6,rtol=2e-6)
    assert torch.isfinite(actual).all()
    print('Categorical KL matched FP64 reference. Max error',float((actual-ref).abs().max()))


if __name__=='__main__':check()
