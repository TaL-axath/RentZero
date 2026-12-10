import copy,json,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from training_model import StateEncoder,PolicyValueNet,tensor_batch
from training_workers import Actor,compact
from pure_items import Item
torch.set_num_threads(2)
run=Path(sys.argv[1])
blob=torch.load(run/'initial.pt',map_location='cpu',weights_only=True);cfg=dict(blob['config'],native_hotspots=False,state_curriculum=None)
e=StateEncoder();m=PolicyValueNet(e,cfg['model']);m.load_state_dict(blob['model']);m.eval()
a=Actor(123,cfg);a.reset(dict(floors=[20],weights=[1]));a.env.run.phase='spin';a.env.offer=None
a.env.run.items=[Item('piggy_bank',saved_value=20),Item('swapping_device')];a.obs=a.env.observe();a._filter_controls()
s=compact(a.encoder,a.obs);b=tensor_batch(e,[s],'cpu');ordinary=torch.ones_like(b['action_mask'])
for k in m.item_operation_kinds:ordinary &= b['action_kinds']!=k
assert (b['action_kinds']==e.action_kinds['use']).any()
before=m(b);control=[p for p in m.item_operation_policy.parameters()]
with torch.no_grad():control[-1].add_(1.0)
after=m(b)
assert torch.allclose(before['values'],after['values'],atol=0,rtol=0)
assert torch.allclose(before['logits'][ordinary].softmax(0),after['logits'][ordinary].softmax(0),atol=2e-6)
use_index=(b['action_kinds'][0]==e.action_kinds['use']).nonzero()[0,0]
loss=-after['logits'].log_softmax(-1)[0,use_index];loss.backward()
assert sum(float(p.grad.abs().sum()) for p in control if p.grad is not None)>0
report=dict(passed=True,checks=['ordinary conditional ranking isolated from donor branch','critics unchanged by donor branch','item-operation branch receives policy gradients','legal use action supported'])
(run/'fusion-operation-tests.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report))

