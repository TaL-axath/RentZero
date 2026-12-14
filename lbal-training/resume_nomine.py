"""Resume the published F20 depth-five no-mining run, or a local continuation."""
import argparse
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent / 'training-artifacts' / 'f20-depth5-nomine-20261214'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--native', action='store_true', help='Use locally built native hotspots')
    parser.add_argument('--best', action='store_true', help='Start a new directory from the published best checkpoint')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--updates', type=int)
    parser.add_argument('--smoke', action='store_true', help='Test one small CPU update in a new directory')
    args = parser.parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    import torch
    import train
    out = args.run_dir.resolve()
    if out == BUNDLE.resolve() or (out / 'STOP_AFTER_UPDATE').exists():
        parser.error('Choose a separate output directory without a stop marker')
    path = out / 'latest.pt'
    if not path.exists():
        if out.exists() and any(out.iterdir()):
            parser.error('Output directory is not empty and has no latest.pt')
        path = BUNDLE / ('best.pt' if args.best else 'latest.pt')
        meta = json.loads((BUNDLE / 'manifest.json').read_text(encoding='utf8'))
        if args.best:
            meta = meta['best']
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta['sha256']:
            parser.error('Published checkpoint checksum mismatch')
    elif args.smoke or args.best:
        parser.error('Use a new directory for --smoke or --best')
    blob = torch.load(path, map_location='cpu', weights_only=True)
    cfg = blob['config'].copy()
    update = blob['update']
    if (cfg['model']['layers'] != 5 or cfg.get('smoke_test') or
            set(cfg.get('no_mining', [])) != {'miner','ore','big_ore','mine','mining_pick'}):
        parser.error('Expected a depth-five no-mining checkpoint')
    del blob
    cfg['native_hotspots'] = args.native
    if args.workers is not None:
        if not 1 <= args.workers <= cfg['num_envs']:
            parser.error('Invalid worker count')
        cfg['workers'] = args.workers
    if args.updates is not None:
        cfg['updates'] = args.updates
        cfg['eval_updates'] = sorted(set(cfg['eval_updates']) | set(range(9300, args.updates+1, 100)))
    if args.smoke:
        cfg.update(smoke_test=True, device='cpu', sampler_device='cpu', async_sampling=False,
                   num_envs=2, workers=2, rollout_steps=16, minibatch_size=16,
                   rollout_tensor_cache=False, eval_updates=[], updates=update+2, checkpoint_every=1)
    print(f'Resuming {path} at update {update+1}', flush=True)
    train.train(cfg, out, path, stop_at=update+1 if args.smoke else None)


if __name__ == '__main__':
    main()
