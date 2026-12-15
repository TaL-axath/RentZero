"""Frozen-policy rollout collection shared by sync and bounded async PPO."""
import time
from collections import defaultdict
import math
import torch
import numpy as np
from training_model import tensor_batch

def state_entropy_coefficient(summary,config,fallback):
    """Use the pre-action rent stage; paid 0..3 means rent 1..4."""
    coefficient=fallback
    for stage in config.get('state_entropy_schedule',[]):
        if summary['rent_paid']>=stage['from_rent_paid']:
            coefficient=stage['coefficient']
    return coefficient



def collect(config,model,encoder,device,actors,observations,plan,entropy_coefficient,generator,progress):
    started=time.perf_counter();episodes=[]
    states=[];action_rows=[];logps=[];value_rows=[];reward_rows=[];done_rows=[];results=[];new_episodes=0;spins=0
    entropy_coefficients=[]
    packing_seconds=inference_seconds=actor_seconds=0.
    decision_entropy=defaultdict(lambda: [0,0.,0.,0]);origin_steps=defaultdict(int)
    course_steps=defaultdict(int) if (config.get('state_curriculum') or {}).get('mode')=='mixed-v1' else None
    toggle_choices=0;toggle_opportunities=0;item_use_choices=0;toggle_enable_choices=0;toggle_probability_sum=0.
    board_choices=0;board_opportunities=0;board_skips=0
    specialist_stats={}
    removal_stats={}
    draft_stats={}
    compact=config.get('sampler_compact',False)
    half=config.get('sampler_fp16',False) and torch.device(device).type=='cuda'
    dtype=torch.float16 if half else None
    aux=[];summaries=[]
    policies=[] if config.get('exact_action_kl',False) else None
    model.eval()
    for t in range(config['rollout_steps']):
        progress(t)
        batch_states=[o['state'] for o in observations]
        entropy_coefficients.extend(state_entropy_coefficient(o['summary'],config,entropy_coefficient) for o in observations)
        segment=time.perf_counter();packed=tensor_batch(encoder,batch_states,device,compact_actions=compact)
        packing_seconds+=time.perf_counter()-segment;segment=time.perf_counter()
        with torch.no_grad():
            out=model(packed,encoder_dtype=dtype,compact_attributes=compact)
            if half and not (out['logits'].isfinite().all() & out['values'].isfinite().all()):
                out=model(packed)
            distribution=torch.distributions.Categorical(logits=out['logits'],validate_args=False)
            actions=torch.multinomial(distribution.probs,1,generator=generator).squeeze(1)
            logps.append(distribution.log_prob(actions));value_rows.append(out['values'])
            if policies is not None:policies.append(distribution.logits)
            if t%16==0:
                summaries.append(([(o['summary']['decision_kind'],len(s['action_labels'])) for o,s in zip(observations,batch_states)],
                                  torch.stack((distribution.entropy(),distribution.probs.amax(-1)),1)))
            indices=actions.cpu().tolist()
        inference_seconds+=time.perf_counter()-segment
        labels=[s['action_labels'][i] for s,i in zip(batch_states,indices)]
        toggle_choices+=sum(label.startswith('toggle:') for label in labels)
        item_use_choices+=sum(label.startswith('use:') for label in labels)
        if not config.get('board_specialist'):
            board_choices+=sum(label.startswith(('swap:','respin:')) for label in labels)
            board_skips+=sum(label=='board_skip' for label in labels)
            board_opportunities+=sum('board_skip' in s['action_labels'] for s in batch_states)
        else:
            for s,label in zip(batch_states,labels):
                moves=s['action_labels']
                if 'essence_context' in s:
                    ctx=s['essence_context']
                    name='oil_can_essence' if ctx[0] else 'swapping_device_essence'
                    stats=specialist_stats.setdefault(name,dict(played=0,skipped=0))
                    bucket='low' if ctx[2]<math.asinh(1.) else 'high'
                    key=bucket+('_skipped' if label=='board_skip' else '_played')
                    stats[key]=stats.get(key,0)+1
                if 'board_skip' in moves and not ('essence_context' in s and len(moves)==2 and
                        moves[0]=='board_skip' and moves[1].startswith(('swap:','respin:'))):
                    raise RuntimeError('Unrestricted board decision leaked into PPO')
        with torch.no_grad():
            toggle_mask=(packed['action_kinds']==model.toggle_kind)&packed['action_mask']
            toggle_mass=(distribution.probs*toggle_mask).sum()
            targets=packed['action_targets'].gather(1,actions[:,None]).squeeze(1).clamp_min(0)
            chosen_disabled=packed['token_values'][torch.arange(len(actions),device=device),targets,encoder.columns['disabled']]
            selected_toggle=toggle_mask.gather(1,actions[:,None]).squeeze(1)
            aux.append(torch.stack((toggle_mass,(selected_toggle & (chosen_disabled>0)).sum())))
        toggle_opportunities+=sum(any(label.startswith('toggle:') for label in s['action_labels']) for s in batch_states)
        segment=time.perf_counter()
        rows=actors.step(labels,plan)
        if config.get('model',{}).get('symbol_gate'):
            for row,label in zip(rows,labels):
                band=row.get('draft_band')
                if band and (label in ('reroll','skip') or label.startswith('pick:')):
                    if band not in draft_stats:draft_stats[band]=dict(pick=0,skip=0,reroll=0)
                    draft_stats[band][label.split(':',1)[0]]+=1
        if config.get('model',{}).get('removal_timing'):
            for row in rows:
                if 'removal_decision' in row:
                    band,removed=row['removal_decision']
                    counts=removal_stats.setdefault(band,dict(n=0,removed=0))
                    counts['n']+=1;counts['removed']+=int(removed)
        if config.get('board_specialist'):
            for row in rows:
                for name,move in row.get('board_events',()):
                    totals=specialist_stats.setdefault(name,dict(played=0,skipped=0))
                    totals['skipped' if move=='board_skip' else 'played']+=1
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
            if course_steps is not None:
                bucket=before['summary'].get('curriculum_bucket') or 'normal'
                course_steps[bucket.partition(':')[0]]+=1
            if row['episode']:
                episodes.append((t,row['episode']));new_episodes+=1
                spins+=max(0,row['episode']['spins']-before['summary']['spins'])
            else:spins+=max(0,row['summary']['spins']-before['summary']['spins'])
        observations=rows
        progress(t+1)
    # Only actions must reach the CPU before stepping. Move all other outputs in bulk.
    with torch.no_grad():
        last_values=model(tensor_batch(encoder,[o['state'] for o in observations],device))['values'].cpu().numpy()
        logps=list(torch.stack(logps).cpu().numpy())
        old_policy=None
        if policies is not None:
            # One bulk transfer. Rows retain the exact order of their legal actions.
            width=max(p.size(1) for p in policies)
            old_policy=torch.cat([torch.nn.functional.pad(p,(0,width-p.size(1)),value=-1e9)
                                  for p in policies]).cpu().numpy()
        value_rows=list(torch.stack(value_rows).cpu().numpy())
        toggle_probability_sum,enables=torch.stack(aux).double().sum(0).tolist()
        toggle_enable_choices=int(enables)
        for (meta,_),values in zip(summaries,torch.stack([s[1] for s in summaries]).cpu().tolist()):
            for (kind,n),(h,p) in zip(meta,values):
                z=decision_entropy[kind];z[0]+=1;z[1]+=h;z[2]+=h/max(1e-8,math.log(max(2,n)));z[3]+=p>.99
    collection_seconds=time.perf_counter()-started
    if config.get('board_specialist'):
        board_choices=sum(x['played'] for x in specialist_stats.values())
        board_skips=sum(x['skipped'] for x in specialist_stats.values())
        board_opportunities=board_choices+board_skips
    return {'states':states,'removal_by_size':removal_stats,'draft_by_size':draft_stats,'old_policy':old_policy,'action_rows':action_rows,'logps':logps,'value_rows':value_rows,'reward_rows':reward_rows,'done_rows':done_rows,'results':results,'new_episodes':new_episodes,'spins':spins,'entropy_coefficients':entropy_coefficients,'packing_seconds':packing_seconds,'inference_seconds':inference_seconds,'actor_seconds':actor_seconds,'decision_entropy':decision_entropy,'origin_steps':origin_steps,'course_steps':course_steps,'toggle_choices':toggle_choices,'toggle_opportunities':toggle_opportunities,'item_use_choices':item_use_choices,'toggle_enable_choices':toggle_enable_choices,'toggle_probability_sum':toggle_probability_sum,'board_by_item':specialist_stats,'board_choices':board_choices,'board_opportunities':board_opportunities,'board_skips':board_skips,'last_values':last_values,'episodes':episodes,'collection_seconds':collection_seconds},observations
