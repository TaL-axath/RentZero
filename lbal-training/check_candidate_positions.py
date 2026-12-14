import json,itertools,torch,math,sys
from pathlib import Path
from training_workers import Actor,compact
from training_model import StateEncoder,tensor_batch,PolicyValueNet,training_model_config,resume_compatible
from pure_encoding import FIELDS

def main(path):
    torch.set_num_threads(2)
    b=torch.load(path,map_location='cpu',weights_only=True)
    config=b['config']
    enc=StateEncoder()
    cfg=training_model_config(config['model'])
    assert resume_compatible(config['model'],cfg)
    assert not resume_compatible(dict(config['model'],width=17),cfg)
    model=PolicyValueNet(enc,cfg).eval()
    model.load_state_dict(b['model'])
    print('checkpoint',b['update'],b['optimizer_steps_total'])
    for native in (False,True):
        if native and (not config.get('native_hotspots') or not Path(__file__).with_name('native-hotspots-manifest.json').exists()):continue
        actor=Actor(900200000,dict(config,native_hotspots=native,model=cfg))
        actor.reset(dict(floors=[20],weights=[1]))
        env=actor.env
        for kind,keys,fixed in [('symbols',['coal','miner','ore'],False),
                                ('items',['green_pepper','red_pepper','yellow_pepper'],False),
                                ('items',['green_pepper_essence','red_pepper_essence','yellow_pepper_essence'],False),
                                ('items',['green_pepper','red_pepper','yellow_pepper'],True)]:
            orders=list(itertools.permutations(keys));states=[]
            for cards in orders:
                env.run.phase='choose_symbol' if kind=='symbols' else 'choose_item'
                c=dict(fixed_cards=list(cards)) if fixed else {}
                if keys[0].endswith('_essence'):c=dict(forced_rarity=['essence']*3)
                env.offer=dict(kind=kind,cards=list(cards),constraint=c,source='normal' if kind=='symbols' else 'effect')
                env.passed={'coin'} | (set(keys)-env.taken if kind=='symbols' else set())
                actor.obs=env.observe();actor._filter_controls()
                states.append(compact(actor.encoder,actor.obs))
            for fast in [False,True]:
                pack=tensor_batch(enc,states,'cpu',compact_actions=fast)
                raw=pack['token_values'].clone()
                out=model(pack,compact_attributes=fast)
                probs=out['logits'].softmax(-1)
                aligned=torch.stack([r[[o.index(k) for k in keys]+[3]] for o,r in zip(orders,probs)])
                torch.testing.assert_close(aligned,aligned[:1].expand_as(aligned),atol=2e-5,rtol=1e-5)
                torch.testing.assert_close(out['values'],out['values'][:1].expand_as(out['values']),atol=2e-5,rtol=1e-5)
                assert torch.equal(raw,pack['token_values'])
                model.zero_grad()
                (out['values'].sum()+out['logits'][:,0].sum()).backward()
                assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            print('OK',native,keys[0],fixed,'max gap',float((aligned-aligned[0]).abs().max().detach()))
if __name__=='__main__':main(sys.argv[1])
