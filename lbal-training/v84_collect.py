"""Collect multi-future labels. One shard per independent group of natural F20 starts."""
import argparse
from pathlib import Path
import json
import time

from v84_rollout import Pool, SEED, SPECS, targets, np, torch
from v84_joint import BUNDLE, Joint, load, sha

ROOT = Path(__file__).resolve().parent/'runs'/'v84-value-99800'


def atomic(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2), encoding='utf8')
    tmp.replace(path)


def collect(pool, block, count, futures, folder):
    original = pool.play([SEED+(block*count+i)*1009 for i in range(count)],'natural')
    xs,ys,ids,stages,old,anchors = [],[],[],[],[],[]
    forks = []
    for i,game in enumerate(original):
        for row in game['rows']:
            if row['anchor']:
                forks.append((len(xs),row))
            labels = np.full((futures,len(SPECS)),np.nan,np.float32)
            labels[0] = targets(row['paid'], game['end'], game['coins'][row['t']:])
            xs.append(row['x'])
            ys.append(labels)
            stages.append(row['paid'])
            ids.append(i+count*block)
            old.append(row['old'])
            anchors.append(row['anchor'])
    tasks = [(idx,row,k) for idx,row in forks for k in range(1,futures)]
    changes = 0
    for lo in range(0,len(tasks),pool.size):
        subset = tasks[lo:lo+pool.size]
        jobs = [(row['snap'], 7000000000000 + block*100000000 + idx*100 + k) for idx,row,k in subset]
        results = pool.play(jobs,'fork')
        for (idx,row,k),f in zip(subset,results,strict=True):
            changes += int(f['first'] != row['choice'])
            ys[idx][k] = targets(row['paid'],f['end'],f['coins'])
    # Different batch padding can rarely change a near-tied greedy choice.
    out = folder/f'block-{block:04}.npz'
    tmp = folder/f'writing-{block:04}.npz'
    np.savez_compressed(tmp,x=xs,y=ys,stage=stages,game=ids,old=old,anchor=anchors,
                        seeds=[g['end']['seed'] for g in original],
                        wins=[g['end']['won'] for g in original],changes=changes)
    tmp.replace(out)
    return dict(block=block, games=count, rows=len(xs), anchors=len(forks), extra=len(tasks),
                won=sum(g['end']['won'] for g in original), changed=changes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',type=Path,default=BUNDLE)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--games',type=int,default=60)
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--width',type=int,default=12)
    parser.add_argument('--blocks',type=int,default=40)
    parser.add_argument('--futures',type=int,default=4)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--replay',action='store_true')
    args = parser.parse_args()
    if not 1 <= args.games <= args.width*args.workers or not 2 <= args.futures < 100:
        parser.error('Invalid batch size or futures count')
    root = args.root
    root.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    policy = Joint(load(args.model),args.device)
    spec = dict(model=sha(args.model),seed=SEED,fields=list(SPECS),futures=args.futures,
                games=args.games,blocks=args.blocks)
    if not args.replay:
        if (root/'plan.json').exists() and json.loads((root/'plan.json').read_text()) != spec:
            raise ValueError('Use another output directory for a different experiment')
        atomic(root/'plan.json',spec)
    pool = Pool(policy,args.workers,args.width)
    try:
        if args.replay:
            rows = []
            for i in (0, 128):
                jobs = [13117221+j*1009 for j in range(i,i+128)]
                rows.extend(pool.replay(jobs))
                print(len(rows),sum(r['won'] for r in rows),flush=True)
            atomic(root/'replay-matched.json',rows)
            return
        for block in range(args.blocks):
            if (root/'PAUSE').exists():
                return
            if (root/f'block-{block:04}.npz').exists():
                continue
            start = time.monotonic()
            info = collect(pool,block,args.games,args.futures,root)
            info.update(seconds=round(time.monotonic()-start,2))
            atomic(root/'collect.json',info)
            print(json.dumps(info),flush=True)
        atomic(root/'complete.json',spec)
    finally:
        pool.close()


if __name__ == '__main__':
    main()
