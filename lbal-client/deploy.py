"""Explicit deployment only: never watches or follows a training run."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--game-exe', required=True)
    parser.add_argument('--port', type=int, default=8876)
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    target = args.destination.resolve()
    if (target/'model/best.pt').exists():
        raise SystemExit('Choose a new deployment directory; existing frozen models are never overwritten.')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if 'policies' in checkpoint:
        sys.path.insert(0,str(source.parent/'lbal-training'))
        from v84_joint import Joint
        Joint(checkpoint)
    (target/'model').mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.checkpoint, target/'model/best.pt')
    digest = hashlib.sha256((target/'model/best.pt').read_bytes()).hexdigest()
    manifest = dict(update=checkpoint['update'], sha256=digest, automatic_updates=False,
                    source=str(args.checkpoint.resolve()))
    if checkpoint['config'].get('board_specialist'):
        manifest['board_specialist'] = checkpoint['config']['board_specialist']
    if 'policies' in checkpoint:
        for field in ('format','schema_sha256','base_update','control_games'):
            manifest[field] = checkpoint[field]
        manifest.update(edition='V84 · 99,800', item_toggles=False, automatic_updates=False)
    (target/'model/manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    for name in ('advisor.gd','adapter.py','server.py','launch.ps1','launch.cmd','README.md',
                 'decision_recorder.gd','export_records.py','export-records.cmd','export-records.ps1',
                 'check_inline_ui.gd','check_draft_latency.gd','check_native_snapshot.gd',
                 'check_controls_client.gd','check_item_scope.gd','check_credit_prompt.gd'):
        shutil.copy2(source/name, target/name)
    for package in ('lbal-env','lbal-training'):
        destination = target/'runtime'/package
        destination.mkdir(parents=True, exist_ok=True)
        for file in (source.parent/package).iterdir():
            if file.suffix=='.py' or file.suffix=='.json' and ('catalog' in file.name or file.name=='encoding-schema.json'):
                shutil.copy2(file,destination/file.name)
    config = dict(game_exe=args.game_exe, python_exe=sys.executable, port=args.port)
    (target/'client-config.json').write_text(json.dumps(config, indent=2), encoding='utf8')
    print(json.dumps(manifest))


if __name__=='__main__':
    main()
