"""Optional learner-only ragged attention. The checkpoint and inference model stay dense."""
import numpy as np
import torch
from torch.nn import functional as F


def layout(lengths, width, device):
    # Cache masks are contiguous prefixes. Build indices from host lengths, avoiding
    # a CUDA nonzero synchronization. cu[i:i+2] bounds exactly one state.
    live = np.flatnonzero(np.arange(width)[None, :] < lengths[:, None])
    cu = np.empty(len(lengths) + 1, dtype=np.int32)
    cu[0] = 0
    np.cumsum(lengths, out=cu[1:])
    return (torch.as_tensor(live, device=device, dtype=torch.long),
            torch.as_tensor(cu, device=device))


def attention(q, k, v, cu, width):
    return torch.ops.aten._efficient_attention_forward(
        q, k, v, None, cu, cu, width, width, 0., 0, True)[0]


def unsupported_reason(encoder, device, dtype):
    """Probe the build's private ATen operator, including its backward kernel."""
    if torch.device(device).type != 'cuda' or dtype != torch.float16:
        return 'requires CUDA FP16'
    for layer in encoder.layers:
        a = layer.self_attn
        if (not layer.norm_first or not a.batch_first or not a._qkv_same_embed_dim
                or a.bias_k is not None or a.bias_v is not None or a.add_zero_attn
                or any(m.p for m in (layer.dropout, layer.dropout1, layer.dropout2)) or a.dropout):
            return 'unsupported encoder architecture'
    try:
        with torch.enable_grad():
            cu = torch.tensor([0, 3, 8], device=device, dtype=torch.int32)
            qkv = torch.ones((1, 8, 3, a.num_heads, a.head_dim),
                             device=device, dtype=dtype, requires_grad=True)
            out = attention(*qkv.unbind(2), cu, 5)
            grad, = torch.autograd.grad(out.sum(), qkv)
            if not (out.isfinite().all() & grad.isfinite().all()).item():
                return 'non-finite attention probe'
    except (RuntimeError, AttributeError, TypeError, NotImplementedError) as exc:
        return str(exc)[:240]
    return None


def encode(encoder, x, ids, cu):
    n, t, d = x.shape
    h = x.flatten(0, 1).index_select(0, ids)
    for layer in encoder.layers:
        a = layer.self_attn
        qkv = F.linear(layer.norm1(h), a.in_proj_weight, a.in_proj_bias)
        q, k, v = qkv.view(1, -1, 3, a.num_heads, a.head_dim).unbind(2)
        h = h + a.out_proj(attention(q, k, v, cu, t).reshape(-1, d))
        h = h + layer.linear2(layer.activation(layer.linear1(layer.norm2(h))))
    if encoder.norm is not None:
        h = encoder.norm(h)
    # Preserve original token references for the standard policy/value heads.
    return h.new_zeros(n*t, d).index_copy_(0, ids, h).view(n, t, d)
