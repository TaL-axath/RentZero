"""Check partition invariants and independent state boundaries in packed attention."""
import numpy as np
import torch
from torch import nn
from logical_ppo import logical_batches
from packed_encoder import unsupported_reason, layout, encode


def check():
    rng=np.random.default_rng(32)
    for n in (1,257,16384):
        lengths=rng.integers(12,180,n)
        lengths[0]=300
        dense=list(logical_batches(lengths,256,32768,np.random.default_rng(91)))
        packed=list(logical_batches(lengths,256,32768,np.random.default_rng(91),packed_padded_limit=65536))
        for a,b in zip(dense,packed,strict=True):
            assert np.array_equal(np.sort(np.concatenate(a)),np.sort(np.concatenate(b)))
            for indices in b:
                assert lengths[indices].sum()<=32768
                assert len(indices)*lengths[indices].max()<=65536
    lengths=np.array([1,17,129,9,205,4])
    ids,cu=layout(lengths,205,'cpu')
    assert torch.equal(cu[1:]-cu[:-1],torch.tensor(lengths))
    assert np.array_equal(ids.numpy(),np.concatenate([np.arange(l)+i*205 for i,l in enumerate(lengths)]))
    assert unsupported_reason(None,'cpu',None)
    print('Partitioning, bounds, layout, CPU fallback OK')
    if not torch.cuda.is_available():return
    torch.manual_seed(75)
    enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(128,4,512,0.,'gelu',batch_first=True,norm_first=True),
                              5,norm=nn.LayerNorm(128),enable_nested_tensor=False).cuda()
    assert unsupported_reason(enc,'cuda',torch.float16) is None
    ids,cu=layout(lengths,205,'cuda')
    x=torch.randn(len(lengths),205,128,device='cuda',requires_grad=True)
    mask=torch.arange(205,device='cuda')[None,:]<torch.as_tensor(lengths,device='cuda')[:,None]
    with torch.autocast('cuda',dtype=torch.float16):
        ref=enc(x,src_key_padding_mask=~mask)
        got=encode(enc,x,ids,cu)
    torch.testing.assert_close(got[mask],ref[mask],rtol=.003,atol=.007)
    assert torch.count_nonzero(got[~mask])==0
    grad,=torch.autograd.grad(got[2,0,0],x)
    assert torch.count_nonzero(grad[2,:129])>0
    assert torch.count_nonzero(grad[~mask])==0
    grad[2].zero_()
    assert torch.count_nonzero(grad)==0
    print('CUDA forward, backward, no state leakage OK')


if __name__=='__main__':check()
