"""Sequential trainer/review supervisor. Errors stop safely; no blind restart."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from training_guard import read, write, digest, paired, verdict, protocol

HERE = Path(__file__).resolve().parent


def now():
    return datetime.now(timezone.utc).isoformat()


def event(root, kind, **fields):
    with (root / 'events.jsonl').open('a', encoding='utf8') as f:
        f.write(json.dumps(dict(time=now(), event=kind, **fields), ensure_ascii=False) + '\n')


def run_child(command, logfile):
    with Path(logfile).open('a', encoding='utf8') as log:
        child = subprocess.Popen(command, cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                                 creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        try:
            code = child.wait()
        except BaseException:
            # Do not orphan a training process if the supervisor is interrupted.
            child.terminate()
            child.wait()
            raise
    if code:
        raise RuntimeError(f'Child failed ({code}); inspect {logfile}')


def review(root, state):
    request = state['request']
    if request['reason'] != 'regression':
        raise ValueError('Only regression reviews are supported; promotion uses development records')
    folder = root / f'review-{request["serial"]:04d}'
    folder.mkdir(exist_ok=True)
    assert digest(request['checkpoint']) == request['checkpoint_sha256']
    baseline = request['baseline']
    assert digest(baseline['checkpoint']) == baseline['sha256']
    run = Path(state['active_run'])
    current_protocol = protocol(read(run / 'config.json'))
    if current_protocol != state['development_protocol']:
        raise ValueError('Review protocol changed since baseline validation')
    state['phase'] = 'reviewing'
    write(root / 'state.json', state)
    all_results = {'candidate': {}, 'baseline': {}}
    result = 'inconclusive'
    stats = None
    # Disjoint future seed blocks; second look adds 1000 to the first 500.
    for look, (offset, count) in enumerate(((0, 500), (500, 1000)), 1):
        seed_base = state['review_seed_base'] + request['serial'] * 100_000 + offset
        for label, checkpoint in [('candidate', request['checkpoint']), ('baseline', baseline['checkpoint'])]:
            out = folder / f'{label}-look{look}'
            result_path = out / 'result.json'
            if not result_path.exists():
                run_child([sys.executable, str(HERE / 'guard_evaluate.py'), '--checkpoint', checkpoint,
                           '--config', str(run / 'config.json'), '--output', str(out),
                           '--seed-base', str(seed_base), '--count', str(count), '--guard-root', str(root)],
                          folder / 'evaluation.log')
            data = read(result_path)
            if data['checkpoint_sha256'] != digest(checkpoint):
                raise ValueError('Review checkpoint hash changed')
            if data['report']['seed_base'] != seed_base or len(data['episodes']) != count:
                raise ValueError('Cached review seed/count mismatch')
            expected = dict(current_protocol, eval_floors=[20], eval_seed_base=seed_base,
                            eval_environment_seed_offset=90_000_000_000_000,
                            eval_episodes_per_floor=count)
            if protocol(data['protocol']) != expected:
                raise ValueError('Cached review rules mismatch')
            for episode in data['episodes']:
                seed = str(episode['seed'])
                if seed in all_results[label]:
                    raise ValueError('Duplicate review seed')
                all_results[label][seed] = int(episode['won'])
        stats = paired(all_results['candidate'], all_results['baseline'])
        result = verdict(stats, request['reason'], state['drop_threshold'])
        write(folder / f'comparison-look{look}.json', dict(request=request, statistics=stats, decision=result))
        event(root, 'review_look', serial=request['serial'], look=look, decision=result, statistics=stats)
        if result != 'inconclusive':
            break
    return result, stats


def resolve_review(root, state, decision, stats):
    """Apply a confirmed review. Checkpoints stay immutable in archived branches."""
    request = state['request']
    run = Path(state['active_run'])
    state.update(last_review=dict(request=request, decision=decision, statistics=stats),
                 bad_streak=0, next_review_update=request['update'] + state['cooldown_updates'])
    state['promotion_highwater'] = max(state.get('promotion_highwater', 0), request['development_score'])
    if decision == 'promote':
        target = root / f'baseline-review{request["serial"]}-u{request["update"]}.pt'
        shutil.copy2(request['checkpoint'], target)
        state['baseline'] = dict(checkpoint=str(target.resolve()), sha256=digest(target),
                                 update=request['update'], development_score=request['development_score'],
                                 fresh_score=stats['candidate_wins'] / stats['n'],
                                 validation=f'paired review {request["serial"]}, n={stats["n"]}')
        state['rollbacks_for_baseline'] = 0
    elif decision == 'rollback':
        if state.get('rollbacks_for_baseline', 0) >= 1:
            state['phase'] = 'needs_diagnosis'
            state.pop('request', None)
            write(root / 'state.json', state)
            event(root, 'stopped_repeated_regression', review=state['last_review'])
            return state, False
        baseline = state['baseline']
        child_run = run.parent / f'{run.name}-rb{request["serial"]}'
        child_run.mkdir(exist_ok=False)
        cfg = read(run / 'config.json')
        cfg['seed'] += 1_000_003 * request['serial']
        cfg['name'] = child_run.name
        cfg['guard_parent_run'] = str(run)
        write(child_run / 'config.json', cfg)
        shutil.copy2(baseline['checkpoint'], child_run / 'initial.pt')
        shutil.copy2(baseline['checkpoint'], child_run / 'best.pt')
        write(child_run / 'continuation-manifest.json', dict(reason='confirmed_regression',
              parent=str(run), parent_update=request['update'], restored_update=baseline['update'],
              model_and_optimizer_sha256=baseline['sha256'], fresh_sampling=True,
              learning_rate_unchanged=True, review=state['last_review']))
        old = read(run / 'status.json')
        old.update(state='rolled_back', continuation_run=child_run.name, updated_at=now())
        write(run / 'status.json', old)
        state.update(active_run=str(child_run.resolve()), resume=str((child_run / 'initial.pt').resolve()),
                     last_seen_update=baseline['update'], rollbacks_for_baseline=1,
                     next_review_update=baseline['update'] + state['cooldown_updates'])
    state['phase'] = 'monitoring'
    state.pop('request', None)
    write(root / 'state.json', state)
    event(root, decision, review=state['last_review'], active_run=state['active_run'])
    return state, True


def supervise(root):
    while True:
        state = read(root / 'state.json')
        if state['phase'] in ('needs_diagnosis', 'completed'):
            return
        if (Path(state['active_run']) / 'STOP_AFTER_UPDATE').exists():
            state['phase'] = 'stopped_by_user'
            write(root / 'state.json', state)
            return
        if state.get('request'):
            decision, stats = review(root, state)
            state, proceed = resolve_review(root, read(root / 'state.json'), decision, stats)
            if not proceed:
                return
        run = Path(state['active_run'])
        if state.get('last_seen_update', -1) >= read(run / 'config.json')['updates']:
            state['phase'] = 'completed'
            write(root / 'state.json', state)
            status_path = run / 'status.json'
            if status_path.exists():
                status = read(status_path)
                status.update(state='completed', updated_at=now())
                write(status_path, status)
            return
        if (run / 'STOP_AFTER_UPDATE').exists():
            state['phase'] = 'stopped_by_user'
            write(root / 'state.json', state)
            return
        resume = Path(state['resume'])
        event(root, 'trainer_start', run=str(run), resume=str(resume))
        state['phase'] = 'monitoring'
        state['supervisor_pid'] = os.getpid()
        write(root / 'state.json', state)
        run_child([sys.executable, str(HERE / 'train.py'), '--config', str(run / 'config.json'),
                   '--run', run.name, '--resume', str(resume)], root / 'trainer.log')
        status = read(run / 'status.json')
        state = read(root / 'state.json')
        state['resume'] = str((run / 'latest.pt').resolve())
        if status['state'] == 'review_pending' and state.get('request'):
            write(root / 'state.json', state)
            continue
        state['phase'] = 'completed' if status['state'] == 'completed' else 'stopped'
        state['trainer_stop_status'] = status
        write(root / 'state.json', state)
        event(root, 'trainer_stopped', status=status)
        return


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    # OS lock is released on crash. Prevent duplicate supervisors after a restart.
    with (root / 'supervisor.lock').open('a+b') as lock:
        lock.seek(0)
        lock.write(b'0')
        lock.flush()
        lock.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            supervise(root)
        except BaseException:
            state = read(root / 'state.json')
            state.update(phase='failed', error=traceback.format_exc())
            write(root / 'state.json', state)
            event(root, 'supervisor_failed', error=state['error'])
            raise


if __name__ == '__main__':
    main()
