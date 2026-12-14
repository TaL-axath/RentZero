"""Reachable-state collection and counterfactual rollouts; never changes training.

Pickle files must be locally generated and checked against the manifest hash.
Cash strata are sampling buckets, not labels of actual difficulty.
"""
import argparse, hashlib, json, os, pickle, random, sys, time
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'lbal-env'))
import torch
from training_model import StateEncoder, PolicyValueNet, tensor_batch
from training_workers import Actor, compact
from exploration_states import snapshot, restore, environment_fingerprint
from pure_logic import BASE


def atomic(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf8')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wait_for_commit_headroom(root, minimum_gib=4):
    """Throttle diagnostic work before new batches when Windows commit is tight.

    This cannot reserve memory or fix an unrelated process leak. It avoids
    actively allocating more diagnostic batches while the machine is pressured.
    """
    if sys.platform != 'win32': return
    import ctypes
    class MemoryStatus(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[
            (name,ctypes.c_ulonglong) for name in
            ('physical','available_physical','commit_limit','available_commit',
             'virtual','available_virtual','extended')]
    while True:
        status=MemoryStatus();status.length=ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError('Cannot inspect Windows commit headroom')
        available=status.available_commit/2**30
        if available>=minimum_gib:return
        root.mkdir(parents=True,exist_ok=True)
        atomic(root/'memory-wait.json',dict(pid=os.getpid(),available_commit_gib=available,
               required_gib=minimum_gib,updated_at=time.time()))
        time.sleep(5)


def load_policy(args):
    wait_for_commit_headroom(args.output)
    if args.affinity and sys.platform == 'win32':
        import ctypes
        mask = sum(1 << x for x in args.affinity)
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), mask):
            raise OSError('Cannot set diagnostic CPU affinity')
    torch.set_num_threads(args.threads)
    blob = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config = dict(blob['config'], device='cpu', state_curriculum=None,
                  disable_item_toggles=True, array_only_ipc=True,
                  native_hotspots=args.native)
    encoder = StateEncoder()
    assert blob['schema_sha256'] == encoder.fingerprint
    model = PolicyValueNet(encoder, config['model']).eval()
    model.load_state_dict(blob['model'])
    return model, encoder, config, blob['update']


def choose(model, encoder, states):
    with torch.inference_mode():
        from removal_policy import greedy_actions
        batch = tensor_batch(encoder, states, 'cpu')
        out = model(batch)
        probs = out['logits'].softmax(-1).tolist()
        indices = greedy_actions(model,out['logits'],batch).tolist()
    return indices, probs


def categories(obs, action):
    result = []
    if 'reroll' in obs['actions']:
        result.append('reroll_use' if action == 'reroll' else 'reroll_keep')
    if obs['phase'] == 'choose_item' and action == 'skip':
        result.append('item_skip')
    if obs['phase'] == 'choose_symbol' and action.startswith('pick:'):
        symbol = obs['cards'][int(action.split(':')[1])]['type']
        if obs['rent_paid'] >= 6 and BASE[symbol] <= 1:
            result.append('late_low_base')
        if symbol in ('miner', 'hooligan', 'dwarf', 'diver', 'pirate', 'mrs_fruit', 'archaeologist', 'toddler', 'monkey'):
            if any(s['type'] == symbol for s in obs['symbols']):
                result.append('repeat_consumer')
    return result


def cash_bucket(obs):
    ratio = obs['coins'] / max(1, obs['rent'] or 1)
    return 'cash_low' if ratio < .5 else 'cash_middle' if ratio < 1.5 else 'cash_high'


def collect(args, model, encoder, config, update):
    root = args.output
    if (root / 'collection-status.json').exists():
        raise ValueError('Collection output exists; use a new directory, never silently overwrite')
    root.mkdir(parents=True, exist_ok=True)
    plan = dict(floors=[20], weights=[1])
    rng = random.Random(args.seed_base ^ 7381)
    active = []; next_id = 0; episodes = []; reservoirs = defaultdict(list)
    counts = Counter(); decisions = Counter(); started = time.time()
    checkpoint_hash = digest(args.checkpoint)

    def add():
        nonlocal next_id
        actor = Actor(args.seed_base + next_id, dict(config, environment_seed_offset=12_000_000_000))
        actor.research_id = next_id; actor.research_seen = Counter(); actor.research_rows = {}
        actor.prefix = []
        state = actor.reset(plan)['state']; next_id += 1
        active.append([actor, state])

    def save(final=False):
        rows = [row for key in sorted(reservoirs) for row in reservoirs[key]]
        payload = dict(version=1, environment_sha256=environment_fingerprint(),
                       checkpoint_sha256=checkpoint_hash, update=update, states=rows)
        temp = root / 'states.pkl.tmp'
        temp.write_bytes(pickle.dumps(payload, protocol=5)); temp.replace(root / 'states.pkl')
        atomic(root / 'manifest.json', dict(version=1, checkpoint_sha256=checkpoint_hash,
              environment_sha256=payload['environment_sha256'], states_sha256=digest(root / 'states.pkl'),
              update=update, checkpoint=str(args.checkpoint), seed_base=args.seed_base,
              environment_seed_offset=12_000_000_000, policy='greedy',
              stratification='cash/rent only; NOT estimated survival probability',
              categories=dict(decisions), eligible_episode_buckets=dict(counts),
              retained={k:len(v) for k,v in reservoirs.items()}, states=len(rows)))
        atomic(root / 'collection-status.json', dict(state='complete' if final else 'collecting',
              pid=os.getpid(), episodes=len(episodes), target=args.episodes,
              wins=sum(x['won'] for x in episodes), states=len(rows),
              seconds=time.time()-started, updated_at=time.time()))
        atomic(root / 'episodes.json', episodes)

    for _ in range(min(args.batch_size, args.episodes)): add()
    save()
    while active:
        wait_for_commit_headroom(root)
        indices, probabilities = choose(model, encoder, [s for _,s in active])
        retained = []
        for (actor,state),index,probs in zip(active,indices,probabilities):
            action = state['action_labels'][index]; obs = actor.obs
            for category in categories(obs,action):
                decisions[category] += 1
                key = category + ':' + cash_bucket(obs)
                actor.research_seen[key] += 1
                # One uniform decision per episode/bucket, then uniform episodes.
                if rng.randrange(actor.research_seen[key]) == 0:
                    row = snapshot(actor,key)
                    row.update(category=category, episode_id=actor.research_id,
                        observation=deepcopy(obs), chosen_action=action,
                        actions=list(state['action_labels']), probabilities=probs[:len(state['action_labels'])])
                    actor.research_rows[key] = row
            actor.prefix.append(action)
            result = actor.step(action,plan)
            if result['done']:
                episode = dict(result['episode'], episode_id=actor.research_id)
                episodes.append(episode)
                for key,row in actor.research_rows.items():
                    row['original_outcome'] = episode
                    counts[key] += 1
                    bucket = reservoirs[key]
                    if len(bucket) < args.per_bucket: bucket.append(row)
                    else:
                        j = rng.randrange(counts[key])
                        if j < args.per_bucket: bucket[j] = row
            else: retained.append([actor,result['state']])
        active = retained
        while len(active)<args.batch_size and next_id<args.episodes: add()
        if len(episodes) and (len(episodes)//10 > getattr(args,'last_saved',0)):
            args.last_saved=len(episodes)//10; save()
            print('COLLECT',len(episodes),'states',sum(map(len,reservoirs.values())),flush=True)
    save(True)


def fork(args, model, encoder, config, update):
    root = args.output; manifest = json.loads((root/'manifest.json').read_text(encoding='utf8'))
    if manifest['checkpoint_sha256'] != digest(args.checkpoint): raise ValueError('Checkpoint mismatch')
    if manifest['environment_sha256'] != environment_fingerprint(): raise ValueError('Environment changed')
    if digest(root/'states.pkl') != manifest['states_sha256']: raise ValueError('State pool hash mismatch')
    if json.loads((root/'collection-status.json').read_text())['state'] != 'complete':
        raise ValueError('Wait for collection completion')
    pool = pickle.loads((root/'states.pkl').read_bytes())
    suffix = '-start'+str(args.replicate_start) if args.replicate_start else ''
    out = root / ('fork-'+str(args.replicates)+suffix+'.jsonl')
    completed=set()
    if out.exists():
        for line in out.read_text(encoding='utf8').splitlines():
            row=json.loads(line); completed.add((row['state_id'],row['action'],row['replicate']))
    plan=dict(floors=[20],weights=[1]); started=time.time(); next_job=0; active=[]
    jobs=[]
    selected = None
    if args.state_ids:
        selected = set(json.loads(args.state_ids.read_text(encoding='utf8')))
        if any(type(sid)!=int or not 0<=sid<len(pool['states']) for sid in selected):
            raise ValueError('Invalid selected state IDs')
        if not selected: raise ValueError('Empty selected state list')
        if any(sid>=args.state_limit for sid in selected):
            raise ValueError('Selected state falls outside --state-limit')
    for sid,row in enumerate(pool['states'][:args.state_limit]):
        if selected is not None and sid not in selected: continue
        for replicate in range(args.replicate_start,args.replicate_start+args.replicates):
            for action in row['actions']:
                if (sid,action,replicate) not in completed: jobs.append((sid,row,action,replicate))
    log=out.open('a',encoding='utf8')

    def finish(actor,job):
        sid,row,action,replicate=job; o=actor.obs
        record=dict(state_id=sid,category=row['category'],bucket=row['bucket'],
            episode_id=row['episode_id'],action=action,baseline_action=row['chosen_action'],
            replicate=replicate,future_seed=actor.future_seed,won=o['won'],
            terminal_phase=o['phase'],rent_paid=o['rent_paid'],boss_entered=actor.boss_seen,
            coins=o['coins'],actions=actor.action_count-row['action_count'])
        log.write(json.dumps(record)+'\n');log.flush()

    def advance(actor, action):
        while True:
            actor._step(action)
            if actor.obs['terminal'] or len(actor.obs['actions'])!=1: break
            action=actor.obs['actions'][0]

    while next_job<len(jobs) or active:
        wait_for_commit_headroom(root)
        while len(active)<args.batch_size and next_job<len(jobs):
            job=jobs[next_job];next_job+=1;sid,row,action,replicate=job
            actor=Actor(args.seed_base+sid,config); actor.control_toggles=set()
            restore(actor,row,reseed=False)
            actor.future_seed=13_000_000_000+sid*100_000+replicate
            actor.env.run.rng.seed(actor.future_seed);actor._filter_controls()
            assert actor.obs == row['observation'], 'State restoration changed observation'
            advance(actor,action)
            if actor.obs['terminal']: finish(actor,job)
            else: active.append((actor,job,compact(actor.encoder,actor.obs)))
        if not active: continue
        indices,_=choose(model,encoder,[x[2] for x in active]); retained=[]
        for (actor,job,state),idx in zip(active,indices):
            advance(actor,state['action_labels'][idx])
            if actor.obs['terminal']: finish(actor,job)
            else: retained.append((actor,job,compact(actor.encoder,actor.obs)))
        active=retained
        atomic(root/'fork-status.json',dict(state='running',pid=os.getpid(),
            completed=len(completed)+next_job-len(active),total=len(completed)+len(jobs),
            replicates=args.replicates,replicate_start=args.replicate_start,
            result_file=out.name,seconds=time.time()-started,updated_at=time.time()))
    log.close()
    atomic(root/'fork-status.json',dict(state='complete',completed=len(completed)+len(jobs),
        replicates=args.replicates,replicate_start=args.replicate_start,
        result_file=out.name,seconds=time.time()-started,updated_at=time.time()))


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['collect','fork'])
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=1000);p.add_argument('--per-bucket',type=int,default=20)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--affinity',type=int,nargs='*',default=[12,13,14,15]);p.add_argument('--native',action='store_true')
    p.add_argument('--seed-base',type=int,default=2026120900);p.add_argument('--replicates',type=int,default=16)
    p.add_argument('--replicate-start',type=int,default=0)
    p.add_argument('--state-ids',type=Path,help='JSON array of original state IDs for independent confirmation')
    p.add_argument('--state-limit',type=int,default=300);args=p.parse_args()
    if min(args.episodes,args.per_bucket,args.batch_size,args.threads,args.replicates,args.state_limit)<1:
        p.error('Positive dimensions required')
    if args.replicate_start<0 or args.replicate_start+args.replicates>100000:
        p.error('Replicate range must stay within each state seed namespace')
    model,encoder,config,update=load_policy(args)
    (collect if args.mode=='collect' else fork)(args,model,encoder,config,update)

if __name__=='__main__':main()
