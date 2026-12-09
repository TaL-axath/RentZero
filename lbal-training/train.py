"""Synchronous PPO with component critics, masked auxiliary labels and JSONL telemetry."""
import argparse
from collections import deque,defaultdict
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import random
import time
import traceback
import warnings
import numpy as np
import torch
from torch.nn import functional as F
from training_model import StateEncoder,PolicyValueNet,tensor_batch
from training_workers import VectorActors,Actor
from training_arrays import token_count

HERE=Path(__file__).resolve().parent


def load_config(path):
    path=Path(path);data=json.loads(path.read_text(encoding='utf8'))
    base=load_config(path.parent/data.pop('extends')) if 'extends' in data else {}
    base.update(data);return base


def atomic_json(path,data):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    for retry in range(10):
        try:os.replace(temporary,path);return
        except PermissionError:
            if retry==9:raise
            time.sleep(.02)


def timestamp():return datetime.now(timezone.utc).isoformat()


def write_heartbeat(path,status):
    """Telemetry contention must not discard an otherwise healthy training run."""
    try:atomic_json(path,status)
    except PermissionError as error:
        warnings.warn(f'Status refresh deferred after file contention: {error}',RuntimeWarning)


def wilson(wins,n):
    if not n:return [None,None]
    z=1.959963984540054;p=wins/n;denom=1+z*z/n
    middle=(p+z*z/(2*n))/denom;radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return [max(0.,middle-radius),min(1.,middle+radius)]


def curriculum(config,update):
    return [p for p in config['curriculum'] if p['from_update']<=update][-1]


def shaping(config,update):
    hold=config['shaping_hold_updates'];end=config['shaping_zero_update']
    factor=1. if update<=hold else max(0.,(end-update)/max(1,end-hold))
    return np.array([1.,config['rent_weight']*factor,config['boss_weight']*factor],dtype=np.float32)


def gae(rewards,values,dones,last_values,gamma,lam):
    advantages=np.zeros_like(rewards);carry=np.zeros_like(last_values)
    for t in reversed(range(len(rewards))):
        next_values=last_values if t==len(rewards)-1 else values[t+1]
        live=(1-dones[t])[:,None]
        delta=rewards[t]+gamma*next_values*live-values[t]
        carry=delta+gamma*lam*live*carry;advantages[t]=carry
    return advantages,advantages+values


def auxiliary_targets(results):
    tmax=len(results);n=len(results[0]);rent=np.zeros((tmax,n),np.float32);income=rent.copy();rm=np.zeros_like(rent,dtype=bool);im=rm.copy()
    for actor in range(n):
        next_rent=next_income=None
        for t in reversed(range(tmax)):
            row=results[t][actor]
            if row['done']:next_rent=next_income=None
            if row['rent_event'] is not None:next_rent=row['rent_event']
            if row['income'] is not None:next_income=math.copysign(math.log1p(abs(row['income'])),row['income'])
            if next_rent is not None:rent[t,actor]=next_rent;rm[t,actor]=True
            if next_income is not None:income[t,actor]=next_income;im[t,actor]=True
    return rent.reshape(-1),rm.reshape(-1),income.reshape(-1),im.reshape(-1)


def minibatches(states,size,token_budget,rng,token_lengths=None):
    lengths=token_lengths if token_lengths is not None else [token_count(s) for s in states]
    indices=rng.permutation(len(lengths))
    # Shuffle buckets, sort within each bucket to reduce padding; token budgets
    # limit padding memory, without dropping any long state or any instance.
    for begin in range(0,len(indices),size*8):
        bucket=sorted(indices[begin:begin+size*8],key=lambda i:lengths[i])
        cursor=0
        while cursor<len(bucket):
            batch=[];maximum=0
            while cursor<len(bucket) and len(batch)<size:
                index=bucket[cursor];newmax=max(maximum,lengths[index])
                if batch and newmax*(len(batch)+1)>token_budget:break
                batch.append(index);maximum=newmax;cursor+=1
            yield np.asarray(batch,dtype=np.int64)


def episode_stats(episodes):
    n=len(episodes)
    if not n:return dict(episodes_window=0,train_win_rate=None,rent_survival=[None]*12)
    mean=lambda key:sum(float(e[key]) for e in episodes)/n
    entered=sum(e['boss_entered'] for e in episodes);wins=sum(e['won'] for e in episodes)
    failures=[e for e in episodes if not e['won']]
    return dict(episodes_window=n,train_win_rate=wins/n,mean_rent_paid=mean('rent_paid'),mean_spins=mean('spins'),boss_entry_rate=entered/n,boss_win_rate=wins/entered if entered else None,
        mean_rent_gap=sum(e['rent_gap'] for e in failures)/len(failures) if failures else None,rerolls_used=mean('rerolls_used'),removals_used=mean('removals_used'),rerolls_left=mean('rerolls_left'),removals_left=mean('removals_left'),
        rent_survival=[sum(e['rent_paid']>=r for e in episodes)/n for r in range(1,13)])


def evaluate(model,encoder,config,device,progress=None):
    from evaluation_selection import SymbolSelection,SelectionActor
    config=dict(config,state_curriculum=None)  # all promotion evaluations are full normal starts
    model.eval();reports=[]
    for floor in config['eval_floors']:
        count=config['eval_episodes_per_floor'];next_id=0;active=[];episodes=[];selection=SymbolSelection()
        plan=dict(floors=[floor],weights=[1])
        def add():
            nonlocal next_id
            actor=SelectionActor(config['eval_seed_base']+floor*10000+next_id,dict(config,environment_seed_offset=config.get('eval_environment_seed_offset',1_000_000_000)),selection);next_id+=1
            active.append([actor,actor.reset(plan)['state']])
        eval_batch=config.get('eval_batch_size',8)
        for _ in range(min(eval_batch,count)):add()
        steps=0
        while active:
            with torch.no_grad():out=model(tensor_batch(encoder,[x[1] for x in active],device));indices=out['logits'].argmax(-1).cpu().tolist()
            retained=[]
            for (actor,state),index in zip(active,indices):
                row=actor.step(state['action_labels'][index],plan)
                if row['done']:episodes.append(row['episode'])
                else:retained.append([actor,row['state']])
            active=retained
            while len(active)<eval_batch and next_id<count:add()
            steps+=1
            if progress and steps%20==0:progress(floor,len(episodes),count)
        wins=sum(e['won'] for e in episodes);entered=sum(e['boss_entered'] for e in episodes)
        reports.append(dict(floor=floor,wins=wins,episodes=count,win_rate=wins/count,confidence95=wilson(wins,count),boss_entry_rate=entered/count,boss_win_rate=wins/entered if entered else None,mean_rent_paid=sum(e['rent_paid'] for e in episodes)/count,
                            rent_survival=[sum(e['rent_paid']>=r for e in episodes)/count for r in range(1,13)],seed_base=config['eval_seed_base'],environment_seed_offset=config.get('eval_environment_seed_offset',1_000_000_000),seeds=[e['seed'] for e in episodes],policy='greedy',unlocked=True,origin='normal'))
        reports[-1]['symbol_selection']=selection.report()
    return reports


def train(config,run_dir,resume=None,stop_at=None):
    if config.get('cpu_affinity') is not None:
        cpus=config['cpu_affinity']
        if not cpus or any(type(c) is not int or c<0 or c>=os.cpu_count() for c in cpus):
            raise ValueError('Invalid cpu_affinity logical processor list')
        if os.name=='nt':
            import ctypes
            kernel=ctypes.WinDLL('kernel32',use_last_error=True)
            kernel.GetCurrentProcess.restype=ctypes.c_void_p
            kernel.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
            if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(),sum(1<<c for c in set(cpus))):
                raise ctypes.WinError(ctypes.get_last_error())
        else:os.sched_setaffinity(0,cpus)
    run_dir.mkdir(parents=True,exist_ok=True)
    if (run_dir/'metrics.jsonl').exists() and not resume:raise ValueError('Run already exists; choose another name or explicitly --resume')
    encoder=StateEncoder();device=torch.device(config['device'])
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    torch.set_num_threads(config['cpu_threads']);torch.manual_seed(config['seed']);random.seed(config['seed'])
    torch.backends.cuda.matmul.allow_tf32=False
    model=PolicyValueNet(encoder,config['model']).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],eps=config['adam_eps'],weight_decay=config['weight_decay'])
    start_update=1;steps=0;best_score=-1.;elapsed_prior=0.
    if resume:
        blob=torch.load(resume,map_location=device,weights_only=True)
        if blob['schema_sha256']!=encoder.fingerprint or blob['config']['model']!=config['model']:raise ValueError('Checkpoint schema/model mismatch')
        model.load_state_dict(blob['model']);optimizer.load_state_dict(blob['optimizer']);start_update=blob['update']+1;steps=blob['steps'];best_score=blob['best_score'];elapsed_prior=blob.get('elapsed_seconds',0.)
        del blob
        if start_update>config['updates']:raise ValueError('Increase --updates beyond the resumed checkpoint update')
        # Resume starts new episodes, deliberately not an exact environment replay.
    hardware=dict(device=str(device),gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,torch=torch.__version__,cpu_count=os.cpu_count())
    atomic_json(run_dir/'config.json',config)
    parameter_count=sum(p.numel() for p in model.parameters())
    started=time.perf_counter();window=deque(maxlen=200);midwindow=deque(maxlen=200);actors=None;last_update=start_update-1
    if resume and (run_dir/'metrics.jsonl').exists():
        for line in (run_dir/'metrics.jsonl').open(encoding='utf8'):
            row=json.loads(line)
            if row.get('type')=='episode' and row.get('economic_dim',0)==config['model'].get('economic_dim',0):
                (midwindow if row.get('origin')=='curriculum' else window).append(row)
    status=dict(state='starting',purpose=config['purpose'],name=run_dir.name,pid=os.getpid(),started_at=timestamp(),updated_at=timestamp(),parameters=parameter_count,hardware=hardware,schema_sha256=encoder.fingerprint,update=last_update,steps=steps)
    def heartbeat(**changes):
        status.update(changes,updated_at=timestamp(),elapsed_seconds=elapsed_prior+time.perf_counter()-started);write_heartbeat(run_dir/'status.json',status)
    def log(row):
        row=dict(row,time=timestamp(),purpose=config['purpose'],economic_dim=config['model'].get('economic_dim',0),economic_sha256=config['model'].get('economic_sha256'))
        with (run_dir/'metrics.jsonl').open('a',encoding='utf8') as file:file.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    def checkpoint(name,update):
        blob=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),config=config,schema_sha256=encoder.fingerprint,update=update,steps=steps,best_score=best_score,elapsed_seconds=elapsed_prior+time.perf_counter()-started)
        path=run_dir/name;temp=path.with_suffix('.tmp');torch.save(blob,temp);os.replace(temp,path)
    heartbeat()
    try:
        worker_config=dict(config,seed=config['seed']+(start_update-1)*config['num_envs'])
        actors=VectorActors(worker_config);observations=actors.reset(curriculum(config,start_update))
        for update in range(start_update,config['updates']+1):
            last_update=update;cycle=time.perf_counter();plan=curriculum(config,update);weights=shaping(config,update)
            progress=(update-1)/max(1,config['updates']-1)
            lr=config['learning_rate']+(config['final_learning_rate']-config['learning_rate'])*progress
            entropy_coefficient=config['entropy_start']+(config['entropy_end']-config['entropy_start'])*progress
            for stage in config.get('entropy_schedule',[]):
                if update>=stage['from_update']:entropy_coefficient=stage['coefficient']
            for group in optimizer.param_groups:group['lr']=lr
            heartbeat(state='collecting',update=update,steps=steps,reward_weights=weights.tolist(),floors=plan['floors'])
            states=[];action_rows=[];logps=[];value_rows=[];reward_rows=[];done_rows=[];results=[];new_episodes=0;spins=0
            packing_seconds=inference_seconds=actor_seconds=0.
            decision_entropy=defaultdict(lambda: [0,0.,0.,0]);origin_steps=defaultdict(int)
            toggle_choices=0;toggle_opportunities=0
            model.eval()
            for t in range(config['rollout_steps']):
                batch_states=[o['state'] for o in observations]
                segment=time.perf_counter();packed=tensor_batch(encoder,batch_states,device)
                packing_seconds+=time.perf_counter()-segment;segment=time.perf_counter()
                with torch.no_grad():
                    out=model(packed);distribution=torch.distributions.Categorical(logits=out['logits']);actions=distribution.sample()
                    logps.append(distribution.log_prob(actions).cpu().numpy());value_rows.append(out['values'].cpu().numpy());indices=actions.cpu().tolist()
                    if t%16==0:
                        entropy_values=distribution.entropy().cpu().tolist();max_probs=distribution.probs.max(-1).values.cpu().tolist()
                        for observation,state,h,p in zip(observations,batch_states,entropy_values,max_probs):
                            z=decision_entropy[observation['summary']['decision_kind']];z[0]+=1;z[1]+=h;z[2]+=h/max(1e-8,math.log(max(2,len(state['action_labels']))));z[3]+=p>.99
                inference_seconds+=time.perf_counter()-segment
                labels=[s['action_labels'][i] for s,i in zip(batch_states,indices)]
                toggle_choices+=sum(label.startswith('toggle:') for label in labels)
                toggle_opportunities+=sum(any(label.startswith('toggle:') for label in s['action_labels']) for s in batch_states)
                segment=time.perf_counter()
                rows=actors.step(labels,plan)
                actor_seconds+=time.perf_counter()-segment
                states.extend(batch_states);action_rows.append(indices);reward_rows.append(np.asarray([r['rewards'] for r in rows]));done_rows.append(np.asarray([r['done'] for r in rows],dtype=np.float32))
                # Auxiliary labels need only scalar outcomes, not another copy of states.
                results.append([dict({k:r[k] for k in ('done','income','rent_event')},
                    rent_before=before['summary']['rent_paid'],
                    rent_after=r['episode']['rent_paid'] if r['done'] else r['summary']['rent_paid'],
                    boss_before=before['summary']['boss_active'],won=bool(r['episode'] and r['episode']['won']))
                    for before,r in zip(observations,rows)])
                for before,row in zip(observations,rows):
                    origin_steps[before['summary'].get('origin','normal')]+=1
                    if row['episode']:
                        (midwindow if row['episode'].get('origin')=='curriculum' else window).append(row['episode']);new_episodes+=1
                        log(dict(type='episode',update=update,steps=steps+t*config['num_envs'],**row['episode']))
                        spins+=max(0,row['episode']['spins']-before['summary']['spins'])
                    else:spins+=max(0,row['summary']['spins']-before['summary']['spins'])
                observations=rows
                if t%16==0:heartbeat(rollout_step=t+1)
            with torch.no_grad():last_values=model(tensor_batch(encoder,[o['state'] for o in observations],device))['values'].cpu().numpy()
            rewards=np.asarray(reward_rows);values=np.asarray(value_rows);dones=np.asarray(done_rows)
            component_adv,returns=gae(rewards,values,dones,last_values,config['gamma'],config['gae_lambda'])
            advantages=(component_adv*weights).sum(-1).reshape(-1);advantages=(advantages-advantages.mean())/(advantages.std()+1e-8)
            actions_np=np.asarray(action_rows).reshape(-1);old_logps=np.asarray(logps).reshape(-1);targets=returns.reshape(-1,3)
            rent_y,rent_mask,income_y,income_mask=auxiliary_targets(results)
            from survival_aux import survival_targets
            survival_y,survival_mask=survival_targets(results)
            sample_count=len(states);rollout_lengths=[token_count(s) for s in states]
            collection_seconds=time.perf_counter()-cycle;steps+=len(states);heartbeat(state='learning',steps=steps)
            from rollout_cache import RolloutCache
            cache_started=time.perf_counter();rollout_cache=None
            target_arrays=dict(actions=actions_np,logps=old_logps,advantages=advantages,returns=targets,rent=rent_y,rent_mask=rent_mask,income=income_y,income_mask=income_mask,survival=survival_y,survival_mask=survival_mask)
            if config.get('rollout_tensor_cache',False):
                rollout_cache=RolloutCache(encoder,states,device,target_arrays,config.get('rollout_cache_max_mb',512),reclaim_memory=config.get('rollout_cache_reclaim_memory',True))
            host_states_released=False
            if config.get('release_cached_host_states',False) and rollout_cache is not None and rollout_cache.enabled:
                states.clear();host_states_released=True
            cache_build_seconds=time.perf_counter()-cache_started;update_packing_seconds=0.
            model.train();stats=[];early=False;epochs_completed=0
            rng=np.random.default_rng(config['seed']+update)
            for epoch in range(config['ppo_epochs']):
                for index in minibatches(states,config['minibatch_size'],config['minibatch_token_budget'],rng,rollout_lengths):
                    packing_started=time.perf_counter()
                    if rollout_cache is not None and rollout_cache.enabled:
                        b,y=rollout_cache.batch(index)
                    else:
                        b=tensor_batch(encoder,[states[i] for i in index],device)
                        y={key:torch.as_tensor(value[index],device=device) for key,value in target_arrays.items()}
                    update_packing_seconds+=time.perf_counter()-packing_started;out=model(b)
                    distribution=torch.distributions.Categorical(logits=out['logits']);new_logp=distribution.log_prob(y['actions'])
                    log_ratio=new_logp-y['logps'];ratio=log_ratio.exp();adv=y['advantages']
                    kl=((ratio-1)-log_ratio).mean()
                    if float(kl.detach())>config['target_kl']*config['kl_stop_multiplier']:early=True;break
                    policy_loss=-torch.minimum(ratio*adv,ratio.clamp(1-config['clip_ratio'],1+config['clip_ratio'])*adv).mean()
                    value_loss=F.mse_loss(out['values'],y['returns'])
                    rm=y['rent_mask'];im=y['income_mask']
                    rent_loss=F.binary_cross_entropy_with_logits(out['rent'][rm],y['rent'][rm]) if rm.any() else out['rent'].sum()*0
                    error=y['income'][:,None]-out['income'];taus=torch.tensor([.1,.5,.9],device=device)
                    income_loss=(torch.maximum(taus*error,(taus-1)*error)[im]).mean() if im.any() else out['income'].sum()*0
                    sm=y['survival_mask']
                    survival_loss=(F.binary_cross_entropy_with_logits(out['survival'][sm],y['survival'][sm])
                        if 'survival' in out and sm.any() else out['values'].sum()*0)
                    entropy=distribution.entropy().mean()
                    loss=policy_loss+config['value_coefficient']*value_loss+config['rent_aux_coefficient']*rent_loss+config['income_aux_coefficient']*income_loss-entropy_coefficient*entropy+config.get('survival_aux_coefficient',0.)*survival_loss
                    if not torch.isfinite(loss):raise FloatingPointError('Non-finite training loss')
                    optimizer.zero_grad(set_to_none=True);loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),config['max_grad_norm'],error_if_nonfinite=True);optimizer.step()
                    stats.append(dict(policy_loss=float(policy_loss.detach()),value_loss=float(value_loss.detach()),rent_aux_loss=float(rent_loss.detach()),income_aux_loss=float(income_loss.detach()),survival_aux_loss=float(survival_loss.detach()),entropy=float(entropy.detach()),approx_kl=float(kl.detach()),clip_fraction=float(((ratio-1).abs()>config['clip_ratio']).float().mean().detach()),grad_norm=float(grad)))
                epochs_completed=epoch+1
                if early:break
                heartbeat(epoch=epoch+1)
            if not stats:raise RuntimeError('No optimizer step: check policy likelihood mismatch or KL threshold')
            averaged={key:sum(row[key] for row in stats)/len(stats) for key in stats[0]}
            ev=[]
            for k in range(3):
                variance=float(np.var(targets[:,k]));ev.append(float(1-np.var(targets[:,k]-values.reshape(-1,3)[:,k])/variance) if variance>1e-10 else None)
            record=dict(type='train',update=update,steps=steps,elapsed_seconds=elapsed_prior+time.perf_counter()-started,learning_rate=lr,entropy_coefficient=entropy_coefficient,rent_weight=float(weights[1]),boss_weight=float(weights[2]),floors=plan['floors'],samples=sample_count,new_episodes=new_episodes,policy_steps_per_second=sample_count/collection_seconds,spins_per_second=spins/collection_seconds,collection_seconds=collection_seconds,update_seconds=time.perf_counter()-cycle,epochs_completed=epochs_completed,kl_early_stop=early,value_explained_variance=ev,rent_label_fraction=float(rent_mask.mean()),income_label_fraction=float(income_mask.mean()),gpu_peak_mb=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else 0.,**averaged,**episode_stats(list(window)))
            # Wall times: inference includes pending CUDA work and CPU readback;
            # these are pipeline diagnostics, not CUDA kernel profiler timings.
            record.update(relation_sha256=config['model'].get('relation_sha256'),relation_dim=config['model'].get('relation_dim',0),packing_seconds=packing_seconds,inference_seconds=inference_seconds,actor_seconds=actor_seconds,packing_implementation='array_only_ragged_v3' if config.get('array_only_ipc',False) else 'cached_state_arrays_v2',packed_ipc=config.get('packed_ipc',True))
            record.update(array_only_ipc=config.get('array_only_ipc',False),rollout_cache_enabled=bool(rollout_cache is not None and rollout_cache.enabled),rollout_cache_bytes=rollout_cache.bytes if rollout_cache else 0,rollout_cache_fallback=rollout_cache.reason if rollout_cache else None,cache_build_seconds=cache_build_seconds,update_packing_seconds=update_packing_seconds)
            record['rollout_cache_memory_reclaimed']=bool(rollout_cache and rollout_cache.memory_reclaimed)
            record['optimizer_steps']=len(stats)
            record['host_states_released']=host_states_released
            record['survival_label_fraction']=survival_mask.mean(axis=0).tolist()
            record['native_hotspots']=bool(config.get('native_hotspots',False))
            rollout_cache=None
            record.update(train_origin='normal',curriculum_stats=episode_stats(list(midwindow)),
                          curriculum_reset_probability=config.get('state_curriculum',{}).get('probability',0) if config.get('state_curriculum') else 0)
            record.update(origin_decisions=dict(origin_steps),decision_entropy={k:dict(samples=z[0],entropy=z[1]/z[0],normalized_entropy=z[2]/z[0],pmax_over_99=z[3]/z[0]) for k,z in decision_entropy.items()})
            record.update(toggle_choices=toggle_choices,toggle_opportunities=toggle_opportunities,
                          toggle_choice_rate=toggle_choices/max(1,toggle_opportunities))
            log(record);print(json.dumps(record,ensure_ascii=False),flush=True)
            if (update in config['eval_updates'] if 'eval_updates' in config else update%config['eval_every']==0) or update==config['updates']:
                heartbeat(state='evaluating')
                evaluations=evaluate(model,encoder,config,device,lambda floor,done,total:heartbeat(eval_floor=floor,eval_done=done,eval_total=total))
                for evaluation in evaluations:
                    audit_path=run_dir/f'symbol-selection-u{update}-f{evaluation["floor"]}.json'
                    atomic_json(audit_path,dict(update=update,floor=evaluation['floor'],episodes=evaluation['episodes'],wins=evaluation['wins'],economic_dim=config['model'].get('economic_dim',0),**evaluation['symbol_selection']))
                    log(dict(type='eval',update=update,steps=steps,**evaluation))
                if config.get('save_eval_checkpoints',False):checkpoint(f'eval-u{update}.pt',update)
                target=next((r for r in evaluations if r['floor']==20),evaluations[-1]);score=target['win_rate']
                if score>best_score:best_score=score;checkpoint('best.pt',update)
                if config.get('eval_min_win_rate') is not None and score<float(config['eval_min_win_rate']):
                    checkpoint('latest.pt',update)
                    heartbeat(state='stopped',update=update,steps=steps,best_eval_win_rate=best_score,
                              stop_reason='evaluation_regression',eval_win_rate=score,
                              eval_min_win_rate=float(config['eval_min_win_rate']))
                    return
            if update%config['checkpoint_every']==0 or update==config['updates']:checkpoint('latest.pt',update)
            if (run_dir/'STOP_AFTER_UPDATE').exists():
                checkpoint('latest.pt',update);heartbeat(state='stopped',update=update,steps=steps);return
            if stop_at is not None and update>=stop_at and update<config['updates']:
                checkpoint('latest.pt',update);heartbeat(state='waiting',update=update,steps=steps,best_eval_win_rate=best_score);return
            states.clear()
            del b,y,out,distribution,loss
            if config.get('release_cached_host_states',False):
                import gc
                gc.collect()
            heartbeat(state='between_updates',update=update,steps=steps,best_eval_win_rate=best_score)
        heartbeat(state='completed',update=last_update,steps=steps)
    except KeyboardInterrupt:
        # A partially collected/optimized update is not a resumable boundary.
        heartbeat(state='interrupted',error='Interrupted; resume from last completed checkpoint, fresh episodes')
    except BaseException:
        heartbeat(state='failed',error=traceback.format_exc());raise
    finally:
        if actors:actors.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',default=str(HERE/'configs/ppo_4060ti.json'));parser.add_argument('--run',default=None);parser.add_argument('--resume');parser.add_argument('--updates',type=int);parser.add_argument('--stop-at',type=int);args=parser.parse_args()
    config=load_config(args.config)
    if args.updates is not None:config['updates']=args.updates
    if min(config['updates'],config['num_envs'],config['rollout_steps'],config['minibatch_size'])<1:raise ValueError('Positive training dimensions required')
    name=args.run or datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+config['name']
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in name):raise ValueError('Run name must be an ASCII identifier')
    os.environ.setdefault('OMP_NUM_THREADS','1')
    train(config,HERE/'runs'/name,args.resume,args.stop_at)


if __name__=='__main__':main()
