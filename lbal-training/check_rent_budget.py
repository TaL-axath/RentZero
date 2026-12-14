"""Exercise the v1→v2 transition on an actual training checkpoint, CPU only."""
import sys,torch,numpy as np,copy,math
from training_workers import Actor,compact
from training_model import PolicyValueNet,StateEncoder,tensor_batch
from migrate_budget import migrate
from rent_features import budget,FIELDS
from train import auxiliary_targets,action_rent_mask
from pure_logic import Symbol
from rollout_cache import RolloutCache

def main(path):
    torch.set_num_threads(2)
    src=torch.load(path,map_location='cpu',weights_only=True);new=migrate(src)
    def model(blob):
        e=StateEncoder();m=PolicyValueNet(e,blob['config']['model'])
        m.load_state_dict(blob['model']);return m.eval(),e
    old,_=model(src);net,e=model(new)
    actor=Actor(4321,dict(new['config'],native_hotspots=False))
    state=actor.reset(dict(floors=[20],weights=[1]))['state']
    obs=copy.deepcopy(actor.obs)
    obs.update(actions=['pick:0','pick:1','skip'],cards=[dict(type=t,slot=i,selectable=True) for i,t in enumerate(['coal','banana'])])
    obs['coins']=9;obs['spins_left']=3;obs['rent']=25
    b=budget(obs)
    assert np.isclose(np.sinh(b[0,FIELDS.index('margin_after')])*5,-4)
    assert np.isclose(np.sinh(b[1,FIELDS.index('delta_period')])*5,3)
    assert b[0,FIELDS.index('matures')]==0
    obs['items']=[dict(type='time_machine_essence',disabled=False)]
    assert budget(obs)[0,FIELDS.index('matures')]==1
    actor.env.offer=None;run=actor.env.run;run.phase='spin';run.resources['removals']=1
    states=[state]
    for n in [19,20,21]:
        run.inventory=[Symbol('coin')]*n
        states.append(compact(actor.encoder,actor.env.observe()))
    batch=tensor_batch(e,states,'cpu')
    out=net(batch,predict_rent=True);oldout=old(batch)
    assert torch.allclose(out['values'],oldout['values'])
    assert torch.allclose(out['logits'][[0,3]],oldout['logits'][[0,3]],atol=1e-5)
    probs=out['logits'].softmax(-1)
    assert torch.allclose(1-probs[1:3,0],torch.full((2,),.02),atol=1e-5)
    h=net.removal_timing
    for i,a,b in [(1,h.within,h.residual),(2,h.within,h.residual),(3,h.residual,h.within)]:
        net.zero_grad();out['logits'][i,0].backward(retain_graph=True)
        assert a[-1].bias.grad.abs().item()>0 and b[-1].bias.grad.abs().item()==0
    net.action_rent[-1].weight.data.normal_(0,.01)
    ref=net(batch,predict_rent=True)
    cached,_=RolloutCache(e,states,'cpu',compact=True).batch(np.arange(len(states)))
    for bt in [cached,tensor_batch(e,states,'cpu',compact_actions=True)]:
        v=net(bt,predict_rent=True,compact_attributes=True)
        for k in ['logits','action_rent']:torch.testing.assert_close(v[k],ref[k],rtol=1e-4,atol=1e-4)
    rows=[[dict(done=end,income=None,rent_event=target,rent_before=paid,boss_before=paid>=12)]
          for end,target,paid in [(False,None,11),(False,1,11),(True,0,12),(True,0,0),(False,None,0)]]
    y,mask,*_=auxiliary_targets(rows)
    assert action_rent_mask(rows,mask).tolist()==[True,True,False,True,False] and y.tolist()==[1,1,0,0,0]
    print('ok',new['update'],sum(t.numel() for t in net.parameters()),1-probs[1:,0])
if __name__=='__main__':main(sys.argv[1])
