"""Gate normalization, masking, learnability and real-checkpoint migration checks."""
import argparse,torch
from training_model import toggle_policy_logits,StateEncoder,PolicyValueNet,tensor_batch
from migrate_toggle_gate import migrate_blob
from pure_env import PureDecisionEnv
from pure_items import Item


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);args=p.parse_args()
    torch.set_num_threads(2)
    for count in (1,4,100):
        logits=torch.tensor([[1.,2.]+[20.]*count+[999.]])
        legal=torch.ones_like(logits,dtype=torch.bool);legal[:,-1]=False
        toggles=torch.zeros_like(legal);toggles[:,2:-1]=True
        gate=torch.tensor([[-6.906754778648554]],requires_grad=True)
        out=toggle_policy_logits(logits,gate,toggles,legal);prob=out.softmax(-1)
        assert torch.allclose(prob[:,2:-1].sum(-1),torch.tensor([.001]),atol=1e-7)
        assert torch.allclose(prob[:,:2]/prob[:,:2].sum(-1,keepdim=True),logits[:,:2].softmax(-1))
        assert prob[0,-1]==0
        (-out[0,2]).backward();assert gate.grad.item()<0
    logits=torch.randn(2,4);legal=torch.tensor([[True,True,False,False],[True,True,True,False]])
    toggles=torch.tensor([[False]*4,[True]*4])
    assert torch.equal(toggle_policy_logits(logits,torch.zeros(2,1),toggles,legal),logits.masked_fill(~legal,-1e9))
    allowed=toggle_policy_logits(torch.zeros(1,2),torch.tensor([[10.]]),torch.tensor([[False,True]]),torch.ones(1,2,dtype=torch.bool))
    assert allowed.argmax(-1).item()==1  # A learned gate can actively select a toggle.
    source=torch.load(args.checkpoint,map_location='cpu',weights_only=True);new=migrate_blob(source)
    assert all(torch.equal(v,new['model'][k]) for k,v in source['model'].items())
    for pid,state in source['optimizer']['state'].items():
        for key,value in state.items():
            other=new['optimizer']['state'][pid][key]
            assert torch.equal(value,other) if torch.is_tensor(value) else value==other
    e=StateEncoder();legacy=PolicyValueNet(e,source['config']['model']).eval();legacy.load_state_dict(source['model'])
    model=PolicyValueNet(e,new['config']['model']).eval();model.load_state_dict(new['model'])
    env=PureDecisionEnv();env.reset(seed=99,floor=20,unlocked=True)
    env.run.items=[Item('green_pepper'),Item('ricky_the_banana')]
    from training_workers import compact
    e.relation_features=True;e.economic_features=True
    obs=env.observe();state=compact(e,obs);batch=tensor_batch(e,[state],'cpu')
    a=legacy(batch);b=model(batch);mask=batch['action_kinds']!=e.action_kinds['toggle']
    assert torch.allclose(a['logits'][mask].softmax(-1),b['logits'][mask].softmax(-1),atol=1e-6)
    assert torch.equal(a['values'],b['values'])
    optimizer=torch.optim.AdamW(model.parameters());optimizer.load_state_dict(new['optimizer'])
    loss=-torch.distributions.Categorical(logits=b['logits']).log_prob(torch.tensor([obs['actions'].index('toggle:0')])).mean()
    optimizer.zero_grad();loss.backward()
    assert model.toggle_gate.bias.grad.item()<0 and torch.isfinite(model.toggle_gate.weight.grad).all()
    optimizer.step();assert len(optimizer.state)==len(source['optimizer']['state'])+2
    print('PASS: count-independent prior, conditional policy, legal masks, forced branches, learnable toggles, old tensors and Adam moments, real backward/optimizer step')


if __name__=='__main__':main()
