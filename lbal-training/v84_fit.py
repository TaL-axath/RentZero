"""Matched single- vs four-future supervision. CPU only, separate from actor training."""
import argparse
import json
from pathlib import Path
import time

from v84_rollout import SPECS, torch, np
from v84_collect import ROOT, atomic
from torch import nn
from torch.nn import functional as F

SEED = 998001
VARIANTS = ('single', 'multi')


def network(width):
    return nn.Sequential(nn.Linear(width, 192), nn.SiLU(), nn.Dropout(.12),
                         nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, len(SPECS)))


def aggregate(y):
    # Mean of conditional targets, masking windows that did not fully settle.
    ok = y.isfinite()
    counts = ok.sum(1)
    labels = y.nan_to_num().sum(1) / counts.clamp_min(1)
    return labels, counts > 0


def folds(n, group_size):
    # Shuffle whole games within each collection block. The observation stride
    # also cycles over game index, so direct index modulo 10 would bias folds.
    rng = np.random.default_rng(SEED)
    return torch.from_numpy(np.concatenate([
        rng.permutation(group_size) % 10 for _ in range(n)
    ]))


def fit(x,y,anchor,epochs):
    torch.manual_seed(SEED)
    labels, valid = aggregate(y)
    labels[:,6:] = torch.asinh(labels[:,6:]/40.)
    net = network(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.025)
    weights = torch.tensor([1.,.8,.6,.8,1.5,.7,.55,.55,.55])
    importance = 1+anchor.float()*3
    for epoch in range(epochs):
        net.train()
        for ix in torch.randperm(len(x)).split(512):
            pred = net(x[ix])
            b = F.binary_cross_entropy_with_logits(pred[:,:6],labels[ix,:6],reduction='none')
            g = F.smooth_l1_loss(pred[:,6:],labels[ix,6:],beta=.15,reduction='none')
            loss = (torch.cat([b,g],1)*valid[ix]*weights).sum(1)
            opt.zero_grad(set_to_none=True)
            (loss*importance[ix]).mean().backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.)
            opt.step()
    return net.eval()


@torch.inference_mode()
def metrics(net, x, y, anchor, old, stage):
    raw = net(x)
    pred = torch.cat([raw[:,:6].sigmoid(),40*raw[:,6:].sinh()],1)
    stats = {}
    for tag, mask, labels in [('natural',torch.ones_like(anchor),y[:,0]),('anchors',anchor,aggregate(y)[0])]:
        ok = y[:,0].isfinite() if tag == 'natural' else y.isfinite().any(1)
        result = {}
        for k, name in enumerate(SPECS):
            take = mask & ok[:,k]
            if not take.any():
                continue
            a,b = pred[take,k],labels[take,k]
            loss = (a-b).square() if k<6 else (a-b).abs()
            result[name] = dict(rows=len(a), predicted=a.mean().item(), actual=b.mean().item(),
                                error=loss.mean().item())
        if mask.any():
            result['old_win_brier'] = (old[mask]-labels[mask,4]).square().mean().item()
        stats[tag] = result
    bins = {}
    for k in range(13):
        at = (stage == k)
        if at.any():
            p = pred[at,4]
            a = y[at,0,4]
            bins[k] = dict(n=len(a), win=a.mean().item(), forecast=p.mean().item(),
                           brier=(p-a).square().mean().item(), old_brier=(old[at]-a).square().mean().item())
    stats['by_rent'] = bins
    return stats


def train(root, n, spec):
    arrays = []
    for i in range(n):
        with np.load(root/f'block-{i:04}.npz') as data:
            arrays.append({k: data[k] for k in data.files})
    xx = {k: torch.from_numpy(np.concatenate([a[k] for a in arrays]))
          for k in ('x','y','stage','game','anchor','old','seeds','wins')}
    assert len(xx['seeds'].unique()) == len(xx['seeds'])
    assert xx['y'][:,0,4].isfinite().all()
    assert xx['y'][:,:,4].isfinite().sum().item() == len(xx['x'])+int(xx['anchor'].sum())*(spec['futures']-1)
    split = folds(n,spec['games'])
    fold = split[xx['game']]
    training = fold>=2
    held = fold==0
    # Blind test origins never participate in intermediate reports or normalization.
    x = xx['x'].float()
    std,mean = torch.std_mean(x[training],dim=0)
    scale = std.clamp_min(.2)
    x = ((x-mean)/scale).clamp(-6,6)
    report = dict(blocks=n, starts=len(xx['seeds']), wins=int(xx['wins'].sum()), rows=len(x),
                  anchors=int(xx['anchor'].sum()), extra=int(xx['anchor'].sum())*(spec['futures']-1),
                  changed=sum(int(a['changes']) for a in arrays),
                  train_starts=int((split>=2).sum()),validation_starts=int((split==0).sum()),
                  blind_starts=int((split==1).sum()),split_version='shuffle-games-v2',
                  games_with_rows=int(xx['game'].unique().numel()))
    for tag in VARIANTS:
        z = xx['y'][training]
        net = fit(x[training],z[:,:1] if tag=='single' else z,xx['anchor'][training],epochs=9)
        def evaluate(keep):
            return metrics(net,x[keep],xx['y'][keep],xx['anchor'][keep],xx['old'][keep],xx['stage'][keep])
        report[tag] = evaluate(held)
        if n == spec['blocks']:
            report[tag+'_blind'] = evaluate(fold==1)
        out = root/f'{tag}-{n:04}.pt'
        torch.save(dict(net=net.state_dict(),mean=mean,scale=scale,policy_sha256=spec['model'],
                        outputs=SPECS, blocks=n, version='independent-value-v1', variant=tag),
                   out.with_suffix('.tmp'))
        out.with_suffix('.tmp').replace(out)
    atomic(root/f'report-{n:04}.json',report)
    atomic(root/'progress.json',report)
    print(n,report['starts'],report['anchors'],report['changed'],
          {tag:round(report[tag]['natural']['win']['error'],5) for tag in VARIANTS},flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT)
    args = parser.parse_args()
    root = args.root
    torch.set_num_threads(3)
    spec = json.loads((root/'plan.json').read_bytes())
    assert spec['fields'] == list(SPECS)
    for n in sorted({1,2,4,*range(8,spec['blocks'],4),spec['blocks']}):
        report_path = root/f'report-{n:04}.json'
        if n>spec['blocks'] or (report_path.exists() and
                json.loads(report_path.read_bytes()).get('split_version')=='shuffle-games-v2'):
            continue
        while not (root/f'block-{n-1:04}.npz').exists():
            if (root/'PAUSE').exists() or (root/'PAUSE_FIT').exists():
                return
            time.sleep(5)
        if (root/'PAUSE').exists() or (root/'PAUSE_FIT').exists():
            return
        train(root,n,spec)
    print('Complete',flush=True)


if __name__ == '__main__':
    main()
