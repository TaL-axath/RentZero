"""PPO with optional bounded async sampling, component critics and telemetry."""
import argparse
import hashlib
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
from training_model import StateEncoder,PolicyValueNet,tensor_batch,training_model_config,resume_compatible
from training_workers import VectorActors,Actor
from layer_rates import split_rates,checkpoint_optimizer
from training_arrays import token_count
from training_rollout import state_entropy_coefficient
from async_rollout import RolloutSampler,preflight_kl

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


def return_settings(config):
    beta=config.get('behavior_kl_coefficient',0.)
    if not math.isfinite(beta) or beta<0 or (beta and not config.get('exact_action_kl')):
        raise ValueError('Behavior KL penalty requires a nonnegative coefficient and exact_action_kl')
    if beta and config.get('ppo_batching')!='logical-v1':
        raise ValueError('Behavior KL penalty requires logical-v1 PPO batching')
    win_lambda=config.get('win_value_lambda',config['gae_lambda'])
    if not 0<=win_lambda<=1:raise ValueError('win_value_lambda must be in [0,1]')
    return beta,win_lambda


def rollout_targets(rewards,values,dones,last_values,gamma,lam,win_lambda):
    # The actor keeps the behavior-policy GAE. Only the win critic gets the
    # longer lambda-return. Never join episodes or assume a win at truncation.
    adv,targets=gae(rewards,values,dones,last_values,gamma,lam)
    if win_lambda!=lam:
        _,win=gae(rewards[...,:1],values[...,:1],dones,last_values[...,:1],gamma,win_lambda)
        targets[...,:1]=win
    return adv,targets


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


def action_rent_mask(results,rent_mask):
    # At the rent-12 transition the pre-action state is still a rent decision.
    return rent_mask & np.fromiter((not r['boss_before'] and r['rent_before']<12
                                    for step in results for r in step),dtype=bool)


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
    from removal_policy import greedy_actions
    from evaluation_selection import SymbolSelection,SelectionActor,board_report
    config=dict(config,state_curriculum=None)  # all promotion evaluations are full normal starts
    model.eval();reports=[]
    forecast=bool(config['model'].get('action_rent'))
    for floor in config['eval_floors']:
        count=config['eval_episodes_per_floor'];next_id=0;active=[];episodes=[];selection=SymbolSelection()
        plan=dict(floors=[floor],weights=[1])
        if forecast:
            from rent_audit import Audit,combine
            audits={}
        def add():
            nonlocal next_id
            actor=SelectionActor(config['eval_seed_base']+floor*10000+next_id,dict(config,environment_seed_offset=config.get('eval_environment_seed_offset',1_000_000_000)),selection);next_id+=1
            if forecast:audits[actor]=Audit()
            active.append([actor,actor.reset(plan)['state']])
        eval_batch=config.get('eval_batch_size',8)
        compact=config.get('eval_compact',False)
        for _ in range(min(eval_batch,count)):add()
        steps=0
        while active:
            with torch.no_grad():
                batch=tensor_batch(encoder,[x[1] for x in active],device,compact_actions=compact)
                if forecast:out=model(batch,compact_attributes=compact,predict_rent=True)
                else:out=model(batch,compact_attributes=True) if compact else model(batch)
                chosen=greedy_actions(model,out['logits'],batch)
                indices=chosen.cpu().tolist()
                if forecast:
                    scores=torch.stack((out['rent'],out['action_rent'].gather(1,chosen[:,None]).flatten()),1).sigmoid().tolist()
            retained=[]
            for j,((actor,state),index) in enumerate(zip(active,indices)):
                if forecast and actor.obs['rent_paid']<12 and not actor.obs['boss']['active']:
                    audits[actor].pending.append(scores[j])
                row=actor.step(state['action_labels'][index],plan)
                if forecast:
                    if row['rent_event'] is not None:audits[actor].finish(row['rent_event'])
                    if row['done']:row['episode']['rent_audit']=audits.pop(actor).totals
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
        reports[-1]['draft_by_size']=dict(selection.by_size)
        if forecast:reports[-1]['rent_audit']=combine(episodes)
        if config.get('board_specialist'):
            reports[-1].update(board_specialist=config['board_specialist'],board_by_item=board_report(episodes))
        if config['model'].get('removal_timing'):
            reports[-1].update(removal_timing=config['model']['removal_timing'],removal_by_size=board_report(episodes,'removal_by_size'))
    return reports


def scheduled_entropy(config,update):
    progress=(update-1)/max(1,config['updates']-1)
    coefficient=config['entropy_start']+(config['entropy_end']-config['entropy_start'])*progress
    for stage in config.get('entropy_schedule',[]):
        if update>=stage['from_update']:coefficient=stage['coefficient']
    return coefficient


def train(config,run_dir,resume=None,stop_at=None):
    config=dict(config,model=training_model_config(config['model']))
    beta,win_lambda=return_settings(config)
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
    precision=config.get('learner_precision','fp32')
    if precision not in ('fp32','fp16','bf16'):raise ValueError('Invalid learner precision')
    amp_dtype={'fp16':torch.float16,'bf16':torch.bfloat16}.get(precision) if device.type=='cuda' else None
    compact=config.get('compact_rollout',False)
    packed_limit=config.get('packed_encoder_padded_limit')
    packed_reason=None
    if packed_limit is not None:
        if type(packed_limit) is not int or packed_limit<config['minibatch_token_budget']:
            raise ValueError('Invalid packed encoder padded limit')
        from packed_encoder import unsupported_reason
        packed_reason=unsupported_reason(model.encoder,device,amp_dtype)
        if config.get('ppo_batching')!='logical-v1':
            packed_reason='requires logical-v1'
        if packed_reason:
            warnings.warn('Using dense encoder: '+packed_reason)
    preference=None
    if config.get('preference_replay'):
        from preference_replay import PreferenceReplay
        preference=PreferenceReplay(config['preference_replay'],encoder,device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],eps=config['adam_eps'],weight_decay=config['weight_decay'])
    start_update=1;steps=0;best_score=-1.;elapsed_prior=0.;restored_policy_version=0;restored_optimizer_steps=0
    if resume:
        blob=torch.load(resume,map_location=device,weights_only=True)
        if config.get('board_specialist') or blob['config'].get('board_specialist'):
            from frozen_board import bind
            config=bind(config,blob['config'])
        if blob['schema_sha256']!=encoder.fingerprint or not resume_compatible(blob['config']['model'],config['model']):raise ValueError('Checkpoint schema/model mismatch')
        model.load_state_dict(blob['model']);optimizer.load_state_dict(blob['optimizer']);start_update=blob['update']+1;steps=blob['steps'];best_score=blob['best_score'];elapsed_prior=blob.get('elapsed_seconds',0.)
        # The parallel evaluator ranks expanded snapshots separately from core.
        if config.get('background_eval_workers') and blob.get('best_score_episodes',500)!=500:
            best_score=-1.
        restored_policy_version=blob.get("policy_version",start_update-1);restored_optimizer_steps=blob.get("optimizer_steps_total",0)
        del blob
        if start_update>config['updates']:raise ValueError('Increase --updates beyond the resumed checkpoint update')
        # Resume starts new episodes, deliberately not an exact environment replay.
    split_rates(model,optimizer,config)
    if config.get('fused_adamw',False) and device.type=='cuda':
        from logical_ppo import fused_adam
        fused_adam(optimizer)
    elif any(group.get('fused') for group in optimizer.param_groups):
        for group in optimizer.param_groups:
            group['fused']=False
            for param in group['params']:
                st=optimizer.state.get(param)
                if st and 'step' in st:st['step']=st['step'].cpu()
    hardware=dict(device=str(device),gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,torch=torch.__version__,cpu_count=os.cpu_count())
    atomic_json(run_dir/'config.json',{k:v for k,v in config.items() if k!='_board_weights'})
    parameter_count=sum(p.numel() for p in model.parameters())
    started=time.perf_counter();window=deque(maxlen=200);midwindow=deque(maxlen=200);actors=None;sampler=None;last_update=start_update-1;policy_version=restored_policy_version;optimizer_steps_total=restored_optimizer_steps
    mixed=(config.get('state_curriculum') or {}).get('mode')=='mixed-v1'
    if mixed:
        from mixed_curriculum import breakdown
        mixed_window=deque(maxlen=1000)
    if resume and (run_dir/'metrics.jsonl').exists():
        for line in (run_dir/'metrics.jsonl').open(encoding='utf8'):
            row=json.loads(line)
            if row.get('type')=='episode' and row.get('economic_dim',0)==config['model'].get('economic_dim',0):
                (midwindow if row.get('origin')=='curriculum' else window).append(row)
                if mixed:mixed_window.append(row)
    status=dict(state='starting',purpose=config['purpose'],name=run_dir.name,pid=os.getpid(),started_at=timestamp(),updated_at=timestamp(),parameters=parameter_count,hardware=hardware,schema_sha256=encoder.fingerprint,update=last_update,steps=steps)
    def heartbeat(**changes):
        status.update(changes,updated_at=timestamp(),elapsed_seconds=elapsed_prior+time.perf_counter()-started);write_heartbeat(run_dir/'status.json',status)
    def log(row):
        row=dict(row,time=timestamp(),purpose=config['purpose'],economic_dim=config['model'].get('economic_dim',0),economic_sha256=config['model'].get('economic_sha256'))
        with (run_dir/'metrics.jsonl').open('a',encoding='utf8') as file:file.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    def checkpoint(name,update):
        blob=dict(model=model.state_dict(),optimizer=checkpoint_optimizer(model,optimizer,lr),config=config,schema_sha256=encoder.fingerprint,update=update,steps=steps,policy_version=policy_version,optimizer_steps_total=optimizer_steps_total,best_score=best_score,elapsed_seconds=elapsed_prior+time.perf_counter()-started)
        path=run_dir/name;temp=path.with_suffix('.tmp');torch.save(blob,temp);os.replace(temp,path)
    background=config.get('background_eval_workers',0)
    if background:
        if (config['eval_floors']!=[20] or config['eval_episodes_per_floor']!=500 or config.get('no_mining')
                or config.get('training_guard',{}).get('enabled') or config.get('eval_min_win_rate') is not None):
            raise ValueError('Background mode requires unrestricted F20 with no synchronous stop gates')
        import background_eval as bg
        # Re-evaluating a historical update on CPU keeps its original GPU log row.
        # Use the saved record even if an update was already logged before resume.
        best_score=max(best_score,bg.read(run_dir/'background'/'best.json',{}).get('core',{}).get('win_rate',-1.))
        seen=set()
        if (run_dir/'metrics.jsonl').exists():
            with (run_dir/'metrics.jsonl').open(encoding='utf8') as f:
                for line in f:
                    if '"eval"' in line[:32]:
                        row=json.loads(line)
                        if row['type']=='eval':seen.add(row['update'])
        bg.ensure_worker(run_dir,background)
    heartbeat()
    try:
        worker_config=dict(config,seed=config['seed']+(start_update-1)*config['num_envs'])
        actors=VectorActors(worker_config);observations=actors.reset(curriculum(config,start_update))
        sampler=RolloutSampler(config,model,encoder,device,actors,observations)
        sampler.sync_progress=lambda step:heartbeat(rollout_step=step)
        from logical_ppo import logical_batches,optimize_group
        batching=config.get('ppo_batching','legacy')
        if batching not in ('legacy','logical-v1'):raise ValueError('Unknown PPO batching mode')
        taus=torch.tensor([.1,.5,.9],device=device)
        for update in range(start_update,config['updates']+1):
            if background:
                for path in sorted((run_dir/'background').glob('u*/core.json')):
                    if int(path.parent.name[1:]) not in seen:
                        row=bg.read(path);log(row);seen.add(row['update'])
                        best_score=max(best_score,row['win_rate'])
                if update%10==0:bg.ensure_worker(run_dir,background)
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
            precision_retries=0
            last_update=update;cycle=time.perf_counter();plan=curriculum(config,update);weights=shaping(config,update)
            progress=(update-1)/max(1,config['updates']-1)
            lr=config['learning_rate']+(config['final_learning_rate']-config['learning_rate'])*progress
            entropy_coefficient=config['entropy_start']+(config['entropy_end']-config['entropy_start'])*progress
            for stage in config.get('entropy_schedule',[]):
                if update>=stage['from_update']:entropy_coefficient=stage['coefficient']
            for group in optimizer.param_groups:group['lr']=lr*group.get('rate_scale',1.)
            heartbeat(state='collecting',update=update,steps=steps,reward_weights=weights.tolist(),floors=plan['floors'])
            rollout_wait_started=time.perf_counter();discarded_samples=0;rejected_batches=0
            while True:
                if not sampler.pending:
                    sampler.submit(model,policy_version,optimizer_steps_total,plan,entropy_coefficient)
                batch=sampler.get(lambda step:heartbeat(rollout_step=step))
                steps+=len(batch['states'])
                for t,episode in batch['episodes']:
                    (midwindow if episode.get('origin')=='curriculum' else window).append(episode)
                    if mixed:mixed_window.append(episode)
                    log(dict(type='episode',update=update,steps=steps-len(batch['states'])+t*config['num_envs'],**episode))
                policy_lag=policy_version-batch['behavior_version']
                optimizer_lag=optimizer_steps_total-batch['behavior_optimizer_steps']
                if policy_lag<0 or policy_lag>1:raise RuntimeError('Bounded sampler policy version invariant failed')
                entry_kl=preflight_kl(model,encoder,device,batch,config) if sampler.asynchronous and policy_lag else 0.
                limit=config.get('async_entry_kl_limit',config['target_kl']*config['kl_stop_multiplier'])
                if entry_kl<=limit:break
                discarded_samples+=len(batch['states']);rejected_batches+=1
                log(dict(type='rollout_rejected',update=update,steps=steps,samples=len(batch['states']),entry_kl=entry_kl,policy_lag=policy_lag))
                if rejected_batches>1:raise RuntimeError('Fresh policy likelihood mismatch after async rollout refresh')
            rollout_wait_seconds=time.perf_counter()-rollout_wait_started
            states=batch['states']
            action_rows=batch['action_rows']
            logps=batch['logps']
            value_rows=batch['value_rows']
            reward_rows=batch['reward_rows']
            done_rows=batch['done_rows']
            results=batch['results']
            new_episodes=batch['new_episodes']
            spins=batch['spins']
            entropy_coefficients=batch['entropy_coefficients']
            packing_seconds=batch['packing_seconds']
            inference_seconds=batch['inference_seconds']
            actor_seconds=batch['actor_seconds']
            decision_entropy=batch['decision_entropy']
            origin_steps=batch['origin_steps']
            toggle_choices=batch['toggle_choices']
            toggle_opportunities=batch['toggle_opportunities']
            item_use_choices=batch['item_use_choices']
            toggle_enable_choices=batch['toggle_enable_choices']
            toggle_probability_sum=batch['toggle_probability_sum']
            board_choices=batch['board_choices']
            board_opportunities=batch['board_opportunities']
            board_skips=batch['board_skips']
            last_values=batch['last_values']
            collection_seconds=batch['collection_seconds']
            rewards=np.asarray(reward_rows);values=np.asarray(value_rows);dones=np.asarray(done_rows)
            component_adv,returns=rollout_targets(rewards,values,dones,last_values,config['gamma'],config['gae_lambda'],win_lambda)
            advantages=(component_adv*weights).sum(-1).reshape(-1);advantages=(advantages-advantages.mean())/(advantages.std()+1e-8)
            actions_np=np.asarray(action_rows).reshape(-1);old_logps=np.asarray(logps).reshape(-1);targets=returns.reshape(-1,3)
            rent_y,rent_mask,income_y,income_mask=auxiliary_targets(results)
            from survival_aux import survival_targets
            survival_y,survival_mask=survival_targets(results)
            sample_count=len(states);rollout_lengths=[token_count(s) for s in states]
            heartbeat(state='learning',steps=steps,async_sampling=sampler.asynchronous,policy_lag=policy_lag)
            learning_started=time.perf_counter()
            if sampler.asynchronous and update<config['updates'] and (stop_at is None or update<stop_at) and not (run_dir/'STOP_AFTER_UPDATE').exists():
                next_entropy=scheduled_entropy(config,update+1)
                sampler.submit(model,policy_version,optimizer_steps_total,curriculum(config,update+1),next_entropy)
            from rollout_cache import RolloutCache
            cache_started=time.perf_counter();rollout_cache=None
            target_arrays=dict(actions=actions_np,logps=old_logps,advantages=advantages,returns=targets,rent=rent_y,rent_mask=rent_mask,income=income_y,income_mask=income_mask,survival=survival_y,survival_mask=survival_mask)
            if config['model'].get('action_rent'):
                target_arrays['action_rent_mask']=action_rent_mask(results,rent_mask)
            target_arrays['entropy_coefficient']=np.asarray(entropy_coefficients,dtype=np.float32)
            if config.get('exact_action_kl',False):
                target_arrays['old_policy']=batch['old_policy']
            if config.get('rollout_tensor_cache',False):
                rollout_cache=RolloutCache(encoder,states,device,target_arrays,config.get('rollout_cache_max_mb',512),reclaim_memory=config.get('rollout_cache_reclaim_memory',True),compact=compact)
            host_states_released=False
            if config.get('release_cached_host_states',False) and rollout_cache is not None and rollout_cache.enabled:
                states.clear();host_states_released=True
            cache_build_seconds=time.perf_counter()-cache_started;update_packing_seconds=0.
            packed_active=bool(packed_limit and not packed_reason and rollout_cache is not None and rollout_cache.enabled)
            model.train();stats=[];early=False;epochs_completed=0
            rng=np.random.default_rng(config['seed']+update)
            accepted=pieces=complete_epochs=first_pass_samples=0
            rejected_kl=None
            def fetch(index):
                nonlocal update_packing_seconds
                packing_started=time.perf_counter()
                if rollout_cache is not None and rollout_cache.enabled:
                    b,y=rollout_cache.batch(index,packed=packed_active)
                else:
                    b=tensor_batch(encoder,[states[i] for i in index],device)
                    y={key:torch.as_tensor(value[index],device=device) for key,value in target_arrays.items()}
                update_packing_seconds+=time.perf_counter()-packing_started
                return b,y

            for epoch in range(config['ppo_epochs']):
                size=config['minibatch_size'];budget=config['minibatch_token_budget']
                if batching=='logical-v1':
                    groups=logical_batches(rollout_lengths,size,budget,rng,
                                           packed_padded_limit=packed_limit if packed_active else None)
                else:
                    groups=((idx,) for idx in minibatches(states,size,budget,rng,rollout_lengths))
                for parts in groups:
                    metrics,group_kl,retries=optimize_group(model,optimizer,parts,fetch,target_arrays,
                        config,taus,amp_dtype,compact,preference,optimizer_steps_total)
                    precision_retries+=retries
                    if metrics is None:
                        early=True;rejected_kl=group_kl
                        break
                    optimizer_steps_total+=1
                    stats.append(metrics)
                    pieces+=len(parts)
                    accepted+=sum(map(len,parts))
                    if epoch==0:first_pass_samples=accepted
                if not early:complete_epochs+=1
                epochs_completed=epoch+1
                if early:break
                heartbeat(epoch=epoch+1)
            if not stats and not sampler.asynchronous:raise RuntimeError('No optimizer step: check policy likelihood mismatch or KL threshold')
            if stats:policy_version+=1
            keys=['policy_loss','value_loss','rent_aux_loss','income_aux_loss','survival_aux_loss','entropy','approx_kl','clip_fraction','grad_norm']
            if config['model'].get('action_rent'):
                keys[-1:-1]=['action_rent_loss','action_rent_brier','state_rent_brier']
            if preference is not None:keys.append('preference_loss')
            averaged=dict(zip(keys,torch.stack(stats).double().mean(0).tolist(),strict=True)) if stats else dict.fromkeys(keys)
            if not stats:averaged['approx_kl']=entry_kl
            ev=[]
            for k in range(3):
                variance=float(np.var(targets[:,k]));ev.append(float(1-np.var(targets[:,k]-values.reshape(-1,3)[:,k])/variance) if variance>1e-10 else None)
            record=dict(type='train',update=update,steps=steps,elapsed_seconds=elapsed_prior+time.perf_counter()-started,learning_rate=lr,entropy_coefficient=entropy_coefficient,rent_weight=float(weights[1]),boss_weight=float(weights[2]),floors=plan['floors'],samples=sample_count,new_episodes=new_episodes,policy_steps_per_second=sample_count/collection_seconds,spins_per_second=spins/collection_seconds,collection_seconds=collection_seconds,update_seconds=time.perf_counter()-cycle,epochs_completed=epochs_completed,kl_early_stop=early,value_explained_variance=ev,rent_label_fraction=float(rent_mask.mean()),income_label_fraction=float(income_mask.mean()),gpu_peak_mb=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else 0.,**averaged,**episode_stats(list(window)))
            # Wall times: inference includes pending CUDA work and CPU readback;
            # these are pipeline diagnostics, not CUDA kernel profiler timings.
            record.update(relation_sha256=config['model'].get('relation_sha256'),relation_dim=config['model'].get('relation_dim',0),packing_seconds=packing_seconds,inference_seconds=inference_seconds,actor_seconds=actor_seconds,packing_implementation='array_only_ragged_v3' if config.get('array_only_ipc',False) else 'cached_state_arrays_v2',packed_ipc=config.get('packed_ipc',True))
            record.update(array_only_ipc=config.get('array_only_ipc',False),rollout_cache_enabled=bool(rollout_cache is not None and rollout_cache.enabled),rollout_cache_bytes=rollout_cache.bytes if rollout_cache else 0,rollout_cache_fallback=rollout_cache.reason if rollout_cache else None,cache_build_seconds=cache_build_seconds,update_packing_seconds=update_packing_seconds)
            record['rollout_cache_memory_reclaimed']=bool(rollout_cache and rollout_cache.memory_reclaimed)
            record['rollout_digest']=hashlib.sha256(np.asarray(action_rows).tobytes()+np.asarray(reward_rows).tobytes()+np.asarray(done_rows).tobytes()).hexdigest()
            record['rollout_tokens']=sum(rollout_lengths)
            record['optimizer_steps']=len(stats)
            record['packed_encoder']=packed_active
            if packed_limit and not packed_active:
                record['packed_encoder_fallback']=packed_reason or 'rollout cache unavailable'
            if config['model'].get('removal_timing'):
                record.update(removal_timing=config['model']['removal_timing'],removal_by_size=batch['removal_by_size'])
            if config['model'].get('action_rent'):
                record['action_rent_label_fraction']=float(target_arrays['action_rent_mask'].mean())
            if config['model'].get('symbol_gate'):
                record.update(symbol_gate=config['model']['symbol_gate'],draft_by_size=batch['draft_by_size'])
            record['kl_mode']='full-action' if config.get('exact_action_kl',False) else 'sampled-action'
            if beta or win_lambda!=config['gae_lambda']:
                record.update(behavior_kl_coefficient=beta,win_value_lambda=win_lambda,
                              terminal_in_rollout_fraction=float(np.maximum.accumulate(dones[::-1],axis=0).mean()),
                              win_target_shift_mae=float(np.abs(returns[...,0]-(component_adv[...,0]+values[...,0])).mean()))
            record['old_policy_bytes']=target_arrays['old_policy'].nbytes if 'old_policy' in target_arrays else 0
            record.update(ppo_batching=batching,ppo_microbatches=pieces,ppo_samples_used=accepted,
                          first_pass_coverage=first_pass_samples/sample_count,effective_epochs=accepted/sample_count,
                          full_epochs=complete_epochs,rejected_kl=rejected_kl)
            record.update(learner_precision=precision if amp_dtype is not None else 'fp32',
                          precision_retries=precision_retries,compact_rollout=compact,
                          gpu_reserved_peak_mb=torch.cuda.max_memory_reserved(device)/2**20 if device.type=='cuda' else 0.)
            if config.get('layer_lr_scales'):
                record['layer_learning_rates']={g['rate_key']:g['lr'] for g in optimizer.param_groups}
            record['host_states_released']=host_states_released
            record['survival_label_fraction']=survival_mask.mean(axis=0).tolist()
            record.update(async_sampling=sampler.asynchronous,sampler_device=str(sampler.device),behavior_version=batch['behavior_version'],policy_version=policy_version,policy_lag=policy_lag,optimizer_lag=optimizer_lag,optimizer_steps_total=optimizer_steps_total,entry_kl=entry_kl,discarded_samples=discarded_samples,rejected_batches=rejected_batches,learning_skipped=not bool(stats),rollout_wait_seconds=rollout_wait_seconds,learning_seconds=time.perf_counter()-learning_started,snapshot_seconds=sampler.last_snapshot_seconds,end_to_end_samples_per_second=sample_count/record['update_seconds'])
            record['native_hotspots']=bool(config.get('native_hotspots',False))
            record['candidate_slot_mode']=config['model']['candidate_slot_mode']
            record['state_profile']=config['model']['state_profile']
            if config.get('board_specialist'):
                record['board_specialist']=config['board_specialist']
                record['essence_timing']=config['model'].get('essence_timing')
                record['board_by_item']=batch['board_by_item']
            rollout_cache=None
            record.update(train_origin='normal',curriculum_stats=episode_stats(list(midwindow)),
                          curriculum_reset_probability=config.get('state_curriculum',{}).get('probability',0) if config.get('state_curriculum') else 0)
            if mixed:
                record['mixed_courses']=breakdown(mixed_window,batch['course_steps'])
                assert sum(g['decisions'] for g in record['mixed_courses'].values())==sample_count
                assert record['mixed_courses']['normal']['decisions']==origin_steps.get('normal',0)
            if (config.get('state_curriculum') or {}).get('mode')=='cash-v1':
                starts=[e for e in midwindow if 'pressure_paid' in e]
                record['pressure_next_rent']=sum(e['pressure_paid'] for e in starts)/len(starts) if starts else None
                record['pressure_episodes']=len(starts)
            record.update(origin_decisions=dict(origin_steps),decision_entropy={k:dict(samples=z[0],entropy=z[1]/z[0],normalized_entropy=z[2]/z[0],pmax_over_99=z[3]/z[0]) for k,z in decision_entropy.items()})
            record.update(board_choices=board_choices,board_opportunities=board_opportunities,board_skips=board_skips,board_choice_rate=board_choices/max(1,board_opportunities))
            record.update(toggle_choices=toggle_choices,toggle_opportunities=toggle_opportunities,
                          toggle_choice_rate=toggle_choices/max(1,toggle_opportunities),
                          toggle_enable_choices=toggle_enable_choices,toggle_disable_choices=toggle_choices-toggle_enable_choices,
                          item_use_choices=item_use_choices,toggle_probability_mean=toggle_probability_sum/max(1,toggle_opportunities))
            record.update(entropy_coefficient=float(np.mean(entropy_coefficients)),
                          entropy_coefficient_counts={str(c):entropy_coefficients.count(c) for c in set(entropy_coefficients)})
            log(record);print(json.dumps(record,ensure_ascii=False),flush=True)
            due=(update in config['eval_updates'] if 'eval_updates' in config else update%config['eval_every']==0) or update==config['updates']
            if due and background:
                # An atomic, original optimizer+model snapshot is the queue entry.
                path=run_dir/f'eval-u{update}.pt'
                if path.exists():raise FileExistsError(f'Existing evaluation snapshot: {path}')
                checkpoint(path.name,update)
            elif due:
                heartbeat(state='evaluating')
                evaluations=evaluate(model,encoder,config,device,lambda floor,done,total:heartbeat(eval_floor=floor,eval_done=done,eval_total=total))
                for evaluation in evaluations:
                    audit_path=run_dir/f'symbol-selection-u{update}-f{evaluation["floor"]}.json'
                    atomic_json(audit_path,dict(update=update,floor=evaluation['floor'],episodes=evaluation['episodes'],wins=evaluation['wins'],economic_dim=config['model'].get('economic_dim',0),**evaluation['symbol_selection']))
                    log(dict(type='eval',update=update,steps=steps,**evaluation))
                if config.get('save_eval_checkpoints',False):checkpoint(f'eval-u{update}.pt',update)
                target=next((r for r in evaluations if r['floor']==20),evaluations[-1]);score=target['win_rate']
                if score>best_score:best_score=score;checkpoint('best.pt',update)
                if config.get('training_guard',{}).get('enabled'):
                    from training_guard import on_evaluation
                    request=on_evaluation(config,run_dir,update,score,checkpoint)
                    if request:
                        checkpoint('latest.pt',update)
                        log(dict(type='guard_review_requested',update=update,request=request))
                        heartbeat(state='review_pending',update=update,steps=steps,best_eval_win_rate=best_score,review_reason=request['reason'])
                        return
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
            del fetch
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
        try:
            if sampler:sampler.close()
        finally:
            if actors:actors.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',default=str(HERE/'configs/ppo_4060ti.json'));parser.add_argument('--run',default=None);parser.add_argument('--resume');parser.add_argument('--run-dir',type=Path);parser.add_argument('--updates',type=int);parser.add_argument('--stop-at',type=int);args=parser.parse_args()
    config=load_config(args.config)
    if args.updates is not None:config['updates']=args.updates
    if min(config['updates'],config['num_envs'],config['rollout_steps'],config['minibatch_size'])<1:raise ValueError('Positive training dimensions required')
    name=args.run or datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+config['name']
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in name):raise ValueError('Run name must be an ASCII identifier')
    os.environ.setdefault('OMP_NUM_THREADS','1')
    train(config,args.run_dir.resolve() if args.run_dir else HERE/'runs'/name,args.resume,args.stop_at)


if __name__=='__main__':main()
