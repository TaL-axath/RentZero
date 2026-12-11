"""Persistent evaluation guard. No inference, optimizer changes or worker threads."""
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path
from statistics import NormalDist


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    for retry in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if retry == 9:
                raise
            time.sleep(.02)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def protocol(config):
    keys = ('eval_seed_base', 'eval_environment_seed_offset', 'eval_episodes_per_floor',
            'eval_floors', 'disable_item_toggles', 'canonical_item_toggles',
            'state_item_toggle_mask', 'positive_essence_policy', 'max_episode_actions',
            'model', 'native_hotspots')
    return {k: config.get(k) for k in keys}


def observe(state, update, score, checkpoint):
    """Pure transition, idempotent for the same evaluation in one branch."""
    state = dict(state)
    if update <= state.get('last_seen_update', -1):
        return state, None
    state['last_seen_update'] = update
    state['current_eval'] = {'update': update, 'win_rate': score}
    state['development_best'] = max(state.get('development_best', state['baseline']['development_score']), score)
    threshold = state['baseline']['development_score'] - state['drop_threshold']
    state['bad_streak'] = state.get('bad_streak', 0) + 1 if score < threshold - 1e-12 else 0
    reason = None
    if update >= state.get('next_review_update', 0):
        if state['bad_streak'] >= state['patience']:
            reason = 'regression'
    if reason:
        state['review_serial'] = state.get('review_serial', 0) + 1
        request = {'serial': state['review_serial'], 'reason': reason, 'update': update,
                   'development_score': score, 'checkpoint': str(Path(checkpoint).resolve()),
                   'baseline': dict(state['baseline'])}
        state.update(phase='review_pending', request=request)
    else:
        request = None
        state['phase'] = 'warning' if state['bad_streak'] else 'monitoring'
    return state, request


def promote_development(state, root, checkpoint, update, score):
    """Development high-water mark is sufficient; no fresh-seed promotion gate."""
    if score <= state['baseline']['development_score'] + 1e-12:
        return state
    if score < state.get('development_best', score) - 1e-12:
        return state
    state = dict(state)
    target = Path(root) / f'baseline-development-u{update}.pt'
    shutil.copy2(checkpoint, target)
    state['baseline'] = dict(checkpoint=str(target.resolve()), sha256=digest(target), update=update,
                             development_score=score, fresh_score=None,
                             validation='development record; no independent promotion gate')
    state.update(development_best=score, rollbacks_for_baseline=0, bad_streak=0,
                 next_review_update=0, promotion_mode='development_best',
                 last_promotion=dict(update=update, development_score=score))
    return state


def on_evaluation(config, run_dir, update, score, checkpoint_fn):
    setting = config.get('training_guard')
    if not setting or not setting.get('enabled'):
        return None
    root = Path(setting['root'])
    state = read(root / 'state.json')
    if state['active_run'] != str(Path(run_dir).resolve()):
        raise ValueError('Guard active branch mismatch')
    if protocol(config) != state['development_protocol']:
        raise ValueError('Development evaluation protocol changed; revalidate baseline')
    saved = Path(run_dir) / f'eval-u{update}.pt'
    checkpoint_fn(saved.name, update)
    state = promote_development(state, root, saved, update, score)
    state, request = observe(state, update, score, saved)
    if request:
        request['checkpoint_sha256'] = digest(saved)
        state['request'] = request
    write(root / 'state.json', state)
    history = sorted(Path(run_dir).glob('eval-u*.pt'), key=lambda p: int(p.stem.split('u')[-1]))
    for old in history[:-int(setting.get('keep_evaluations', 10))]:
        old.unlink()
    return request


def paired(candidate, baseline, alpha=.025):
    """Paired normal interval plus exact McNemar check; alpha is per look.

    Two predeclared looks use .025 each (Bonferroni within a review).
    Repeated reviews are not a lifetime 5% error guarantee.
    """
    if set(candidate) != set(baseline) or not candidate:
        raise ValueError('Paired review requires identical nonempty seed sets')
    n = len(candidate)
    plus = sum(bool(candidate[k]) and not baseline[k] for k in candidate)
    minus = sum(bool(baseline[k]) and not candidate[k] for k in candidate)
    m = plus + minus
    difference = (plus - minus) / n
    variance = max(0., (m - n * difference ** 2) / max(1, n - 1))
    radius = NormalDist().inv_cdf(1 - alpha / 2) * math.sqrt(variance / n)
    # Exact integer arithmetic avoids underflow for large paired samples.
    p = min(1., 2 * sum(math.comb(m, k) for k in range(min(plus, minus) + 1)) / (2 ** m)) if m else 1.
    return dict(n=n, candidate_wins=sum(candidate.values()), baseline_wins=sum(baseline.values()),
                candidate_only=plus, baseline_only=minus, difference=difference,
                interval=[max(-1., difference-radius), min(1., difference+radius)],
                interval_level=1-alpha, exact_p=p, alpha_per_look=alpha)


def verdict(stats, reason, minimum=.03):
    if stats['exact_p'] >= stats['alpha_per_look']:
        return 'inconclusive'
    if reason == 'regression' and stats['difference'] <= -minimum and stats['interval'][1] < 0:
        return 'rollback'
    if reason == 'promotion' and stats['difference'] >= minimum and stats['interval'][0] > 0:
        return 'promote'
    return 'inconclusive'
