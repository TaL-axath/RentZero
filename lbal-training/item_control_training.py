"""Hierarchical entropy: item count must not encourage opening the toggle gate."""
import torch


def item_control_entropy(logits, kinds, legal, toggle_kind, coefficients,
                         gate_coefficient=0.0001, conditional_coefficient=0.002, board_kinds=()):
    toggles=(kinds==toggle_kind)&legal
    for kind in board_kinds:toggles |= (kinds==kind)&legal
    ordinary=legal&~toggles
    both=toggles.any(-1)&ordinary.any(-1)
    distribution=torch.distributions.Categorical(logits=logits)
    probability=(distribution.probs*toggles).sum(-1).clamp(1e-7,1-1e-7)
    h_gate=-(probability*probability.log()+(1-probability)*(1-probability).log())
    h_base=torch.distributions.Categorical(logits=logits.masked_fill(~ordinary,-1e9)).entropy()
    h_control=torch.distributions.Categorical(logits=logits.masked_fill(~toggles,-1e9)).entropy()
    # Detached branch masses remove the cardinality-induced gradient on the
    # gate, while keeping policy-gradient learning and conditional exploration.
    regularizer=(coefficients*(1-probability.detach())*h_base+
                 conditional_coefficient*probability.detach()*h_control+
                 gate_coefficient*h_gate)
    return torch.where(both,regularizer,coefficients*distribution.entropy()).mean()
