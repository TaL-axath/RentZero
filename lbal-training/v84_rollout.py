"""F20 full-game and matched continuation rollouts for an immutable joint policy."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
import multiprocessing as mp
from multiprocessing.connection import wait
import pickle
import random
import traceback

import numpy as np
import torch

from training_workers import Actor, compact
from pure_encoding import FIELDS

F20 = dict(floors=[20], weights=[1])
HORIZONS = (5, 10, 20)
RENT_END = 12
SPECS = ('rent1', 'rent2', 'rent3', 'boss', 'win', 'win_given_boss', 'income5', 'income10', 'income20')
SEED = 938002211


def start(a, seed):
    a.config['environment_seed_offset'] = 801000000000
    a.rng.seed(seed)
    return a.reset(F20)['state']


def advance(a, label):
    incomes = []
    a.board_events = []
    while True:
        _, net, _ = a._step(label)
        if net is not None:
            incomes.append(float(net))
        if a.obs['terminal']:
            return None, incomes
        if len(a.obs['actions']) > 1:
            return compact(a.encoder, a.obs), incomes
        label = a.obs['actions'][0]


def snapshot(a):
    # Includes the exact filtered observation, current menu and any board proposal.
    return pickle.dumps((a.env, a.obs, a.action_count, a.rerolls, a.removals,
                         a.item_uses, a.boss_seen, a.game_seed), protocol=5)


def fork(a, blob, seed):
    (a.env, a.obs, a.action_count, a.rerolls, a.removals,
     a.item_uses, a.boss_seen, a.game_seed) = pickle.loads(blob)
    a.item_toggles = 0
    a.control_toggles = set()
    a.board_events = []
    assert a.env.run.rng is a.env.run.boss.rng
    a.env.run.rng.seed(seed)
    return compact(a.encoder, a.obs)


def stage(a):
    return min(RENT_END, a.obs['rent_paid'])


def features(state, e):
    """Independent value inputs. No policy outputs, private seed or subsequent action."""
    t = state['_arrays']
    ids, kinds, v = t['token_ids'], t['token_kinds'], t['token_values']
    use = np.isin(kinds, [e.kinds[k] for k in ('symbol', 'item', 'candidate', 'contract_active', 'bonus')])
    # Summarize public counters on owned pieces, independent of their order.
    pieces = v[(kinds == e.kinds['symbol']) | (kinds == e.kinds['item']), :18].copy()
    pieces[:, FIELDS.index('slot_index')] = 0
    pieces[:, FIELDS.index('order')] = 0
    pool = np.r_[pieces.sum(0) / 20, pieces.max(0)] if len(pieces) else np.zeros(36)
    bag = np.bincount(ids[use], minlength=len(e.ids))
    owned = np.bincount(ids[kinds == e.kinds['candidate']], minlength=len(e.ids))
    return np.concatenate((v[0], state['budget'][0, :7], pool, np.log1p(bag-owned),
                           np.log1p(owned))).astype(np.float32)


def targets(paid, end, coins):
    n = min(RENT_END, end['rent'])
    future = [float(n >= paid+k) if paid+k <= RENT_END else np.nan for k in (1,2,3)]
    future.extend([end['boss'], end['won'], end['won'] if end['boss'] else np.nan])
    future.extend([sum(coins[:h])/h if len(coins) >= h else np.nan for h in HORIZONS])
    return np.asarray(future, np.float32)


def outcome(a):
    if a.item_toggles or not a.obs['terminal']:
        raise RuntimeError('Invalid final state')
    return dict(seed=a.game_seed, won=int(a.obs['won']), boss=int(a.boss_seen), rent=a.obs['rent_paid'],
                spins=a.obs['spins'], decisions=a.action_count, uses=a.item_uses)


def worker(conn, config, width):
    torch.set_num_threads(1)
    try:
        actors = [Actor(i, dict(config)) for i in range(width)]
        while True:
            request = conn.recv()
            if request is None:
                break
            cmd, jobs = request
            rows = []
            for i, arg in jobs:
                a = actors[i]
                if cmd == 'start':
                    state, coins = start(a, arg), []
                elif cmd == 'fork':
                    state, coins = fork(a, *arg), []
                elif cmd == 'step':
                    want, action = arg
                    snap = snapshot(a) if want else None
                    state, coins = advance(a, action)
                else:
                    raise ValueError(cmd)
                rows.append((i, state, stage(a), coins, outcome(a) if state is None else None,
                             snap if cmd == 'step' else None))
            conn.send((True, rows))
    except (BrokenPipeError, EOFError):
        pass
    except BaseException:
        conn.send((False, traceback.format_exc()))
    finally:
        conn.close()


class Pool:
    def __init__(self, policy, workers=5, width=12):
        self.policy = policy
        self.size = workers*width
        self.workers = []
        ctx = mp.get_context('spawn')
        cfg = dict(policy.config)
        try:
            from native_hotspots import encoder
            encoder()
            cfg['native_hotspots'] = True
        except (ImportError, OSError, RuntimeError):
            cfg['native_hotspots'] = False
        for _ in range(workers):
            conn, child = ctx.Pipe()
            p = ctx.Process(target=worker, args=(child, cfg, width), daemon=True)
            p.start()
            child.close()
            self.workers.append((conn,p))

    def close(self):
        for c,p in self.workers:
            if p.is_alive():
                try:
                    c.send(None)
                except OSError:
                    pass
        for c,p in self.workers:
            p.join(3)
            if p.is_alive():
                p.terminate()
                p.join(3)
            c.close()

    def send(self, cmd, jobs):
        pending = set()
        n = len(self.workers)
        parts = [[] for _ in self.workers]
        for i,j in jobs:
            parts[i % n].append((i//n, j))
        for (c,p), part in zip(self.workers, parts):
            if part:
                c.send((cmd,part))
                pending.add(c)
        data = {}
        while pending:
            ready = wait(list(pending), timeout=10)
            if not ready and any(not p.is_alive() for _,p in self.workers):
                raise RuntimeError('Worker stopped')
            for c in ready:
                pending.remove(c)
                ok,rows = c.recv()
                if not ok:
                    raise RuntimeError(rows)
                ix = next(i for i,(pipe,_) in enumerate(self.workers) if pipe == c)
                for j,*row in rows:
                    data[j*n+ix] = row
        return data

    def play(self, jobs, mode):
        """Choose anchor stages before starting each game, never based on its outcome."""
        assert len(jobs) <= self.size
        live = self.send('fork' if mode == 'fork' else 'start', enumerate(jobs))
        results = [dict(coins=[], rows=[], first=None) for _ in jobs]
        if mode == 'natural':
            rng = [random.Random(x^0x9CC9) for x in jobs]
            plans = [{r.randrange(0,5), r.randrange(5,13)} for r in rng]
        step = 0
        while live:
            ids = sorted(live)
            ins = [live[i][0] for i in ids]
            decisions = self.policy.decide(ins)
            actions = []
            for i,s,(ix,old,_,route) in zip(ids,ins,decisions,strict=True):
                paid = live[i][1]
                label = s['action_labels'][ix]
                result = results[i]
                if step == 0:
                    result['first'] = label
                want = mode == 'natural' and paid in plans[i] and rng[i].random() < .35
                if want:
                    plans[i].remove(paid)
                if mode == 'natural' and (want or step % 5 == i % 5):
                    result['rows'].append(dict(paid=paid, t=len(result['coins']), choice=label, old=old,
                                               x=features(s,self.policy.encoder), anchor=want))
                actions.append((i,(want,label)))
            live = self.send('step',actions)
            for i,(s,_,coins,end,blob) in list(live.items()):
                result = results[i]
                result['coins'].extend(coins)
                if blob is not None:
                    result['rows'][-1]['snap'] = blob
                if end is not None:
                    result['end'] = end
                    del live[i]
            step += 1
        return results

    def replay(self, jobs):
        """Match the evaluation scheduler: refill each worker's own slots, sort by episode ID."""
        n = len(self.workers)
        count = min(self.size, len(jobs))
        pending = [list(range(self.size+w,len(jobs),n)) for w in range(n)]
        ids = dict(enumerate(range(count)))
        live = self.send('start', enumerate(jobs[:count]))
        results = [None]*len(jobs)
        while live:
            slots = sorted(live, key=ids.get)
            batch = [live[i][0] for i in slots]
            decisions = self.policy.decide(batch)
            actions = [(i,(False,s['action_labels'][x[0]])) for i,s,x in zip(slots,batch,decisions,strict=True)]
            live = self.send('step',actions)
            reset = []
            for i in sorted(live, key=ids.get):
                end = live[i][3]
                if end is not None:
                    # Original logs start after the mandatory initial spin.
                    end['spins'] -= 1
                    end['decisions'] -= 1
                    results[ids[i]] = end
                    del live[i]
                    if pending[i % n]:
                        ids[i] = pending[i % n].pop(0)
                        reset.append((i,jobs[ids[i]]))
            if reset:
                live.update(self.send('start',reset))
        return results
