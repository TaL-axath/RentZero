"""Isolated GPU evaluation child; only one checkpoint lives on GPU at a time."""
import argparse
from pathlib import Path
import torch
from training_guard import read, write, digest
from training_model import StateEncoder, PolicyValueNet
from evaluation_selection import SelectionActor
from train import evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed-base', type=int, required=True)
    p.add_argument('--count', type=int, required=True)
    p.add_argument('--guard-root', type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    cfg = read(a.config)
    blob = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    encoder = StateEncoder()
    assert blob['schema_sha256'] == encoder.fingerprint and blob['config']['model'] == cfg['model']
    torch.set_num_threads(cfg['cpu_threads'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(101)
    device = cfg['device']
    model = PolicyValueNet(encoder, cfg['model']).to(device)
    model.load_state_dict(blob['model'])
    cfg.update(eval_floors=[20], eval_episodes_per_floor=a.count, eval_seed_base=a.seed_base,
               eval_environment_seed_offset=90_000_000_000_000, state_curriculum=None)
    episodes = []
    original = SelectionActor.step
    def step(self, *args, **kwargs):
        row = original(self, *args, **kwargs)
        if row['done']:
            episodes.append(row['episode'])
        return row
    SelectionActor.step = step
    def progress(floor, done, total):
        row = dict(checkpoint=str(a.checkpoint), done=done, total=total, output=str(a.output))
        write(a.output / 'progress.json', row)
        if a.guard_root:
            write(a.guard_root / 'progress.json', row)
        print(f'{done}/{total}', flush=True)
    try:
        reports = evaluate(model, encoder, cfg, device, progress)
    finally:
        SelectionActor.step = original
    assert len(episodes) == a.count == len({e['seed'] for e in episodes})
    report = reports[0]
    write(a.output / 'symbol-selection.json', dict(update=blob['update'], floor=20,
          episodes=a.count, wins=report['wins'], **report.pop('symbol_selection')))
    write(a.output / 'result.json', dict(checkpoint_sha256=digest(a.checkpoint),
          update=blob['update'], report=report, episodes=episodes, protocol=cfg))
    progress(20, a.count, a.count)


if __name__ == '__main__':
    main()
