"""Hierarchical entropy: item count must not encourage opening the toggle gate."""
import torch


def item_control_entropy(logits, kinds, legal, toggle_kind, coefficients,
                         gate_coefficient=0.0001, conditional_coefficient=0.002, board_kinds=(),
                         *,distribution=None,sample_entropy=None):
    toggles=(kinds==toggle_kind)&legal
    for kind in board_kinds:toggles |= (kinds==kind)&legal
    ordinary=legal&~toggles
    both=toggles.any(-1)&ordinary.any(-1)
    if distribution is None:distribution=torch.distributions.Categorical(logits=logits,validate_args=False)
    if sample_entropy is None:sample_entropy=distribution.entropy()
    probability=(distribution.probs*toggles).sum(-1).clamp(1e-7,1-1e-7)
    h_gate=-(probability*probability.log()+(1-probability)*(1-probability).log())
    def conditional(mask):
        logp=logits.masked_fill(~mask,-1e9).log_softmax(-1)
        return -(logp.exp()*logp).sum(-1)
    h_base=conditional(ordinary)
    h_control=conditional(toggles)
    # Detached branch masses remove the cardinality-induced gradient on the
    # gate, while keeping policy-gradient learning and conditional exploration.
    regularizer=(coefficients*(1-probability.detach())*h_base+
                 conditional_coefficient*probability.detach()*h_control+
                 gate_coefficient*h_gate)
    return torch.where(both,regularizer,coefficients*sample_entropy).mean()


def auxiliary_losses(out,y,taus,denoms=None):
    """Dense masked means avoid dynamically sized CUDA gathers and host checks."""
    def count(mask,i):
        return mask.sum().clamp_min(1) if denoms is None else denoms[i]
    def masked_bce(prediction,target,mask,i):
        values=torch.nn.functional.binary_cross_entropy_with_logits(prediction,target,reduction='none')
        return values.masked_fill(~mask,0).sum()/count(mask,i)
    rent=masked_bce(out['rent'],y['rent'],y['rent_mask'],0)
    error=y['income'][:,None]-out['income']
    quantiles=torch.maximum(taus*error,(taus-1)*error)
    im=y['income_mask']
    income=quantiles.masked_fill(~im[:,None],0).sum()/(count(im,1)*quantiles.shape[-1])
    survival=(masked_bce(out['survival'],y['survival'],y['survival_mask'],2)
              if 'survival' in out else out['values'].new_zeros(()))
    return rent,income,survival
