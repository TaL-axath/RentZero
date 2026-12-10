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
    toggle_choices=0;toggle_opportunities=0;item_use_choices=0;toggle_enable_choices=0;toggle_probability_sum=0.
    board_choices=0;board_opportunities=0;board_skips=0
    model.eval()
    for t in range(config['rollout_steps']):
        progress(t)
        batch_states=[o['state'] for o in observations]
        entropy_coefficients.extend(state_entropy_coefficient(o['summary'],config,entropy_coefficient) for o in observations)
        segment=time.perf_counter();packed=tensor_batch(encoder,batch_states,device)
        packing_seconds+=time.perf_counter()-segment;segment=time.perf_counter()
        with torch.no_grad():
            out=model(packed);distribution=torch.distributions.Categorical(logits=out['logits']);actions=torch.multinomial(distribution.probs,1,generator=generator).squeeze(1)
            logps.append(distribution.log_prob(actions).cpu().numpy());value_rows.append(out['values'].cpu().numpy());indices=actions.cpu().tolist()
            if t%16==0:
                entropy_values=distribution.entropy().cpu().tolist();max_probs=distribution.probs.max(-1).values.cpu().tolist()
                for observation,state,h,p in zip(observations,batch_states,entropy_values,max_probs):
                    z=decision_entropy[observation['summary']['decision_kind']];z[0]+=1;z[1]+=h;z[2]+=h/max(1e-8,math.log(max(2,len(state['action_labels']))));z[3]+=p>.99
        inference_seconds+=time.perf_counter()-segment
        labels=[s['action_labels'][i] for s,i in zip(batch_states,indices)]
        toggle_choices+=sum(label.startswith('toggle:') for label in labels)
        item_use_choices+=sum(label.startswith('use:') for label in labels)
        board_choices+=sum(label.startswith(('swap:','respin:')) for label in labels)
        board_skips+=sum(label=='board_skip' for label in labels)
        board_opportunities+=sum('board_skip' in s['action_labels'] for s in batch_states)
        with torch.no_grad():
            toggle_mask=(packed['action_kinds']==model.toggle_kind)&packed['action_mask']
            toggle_probability_sum+=float((distribution.probs*toggle_mask).sum().item())
            targets=packed['action_targets'].gather(1,actions[:,None]).squeeze(1).clamp_min(0)
            chosen_disabled=packed['token_values'][torch.arange(len(actions),device=device),targets,encoder.columns['disabled']]
            selected_toggle=toggle_mask.gather(1,actions[:,None]).squeeze(1)
            toggle_enable_choices+=int((selected_toggle & (chosen_disabled>0)).sum().item())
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
                episodes.append((t,row['episode']));new_episodes+=1
                spins+=max(0,row['episode']['spins']-before['summary']['spins'])
            else:spins+=max(0,row['summary']['spins']-before['summary']['spins'])
        observations=rows
        progress(t+1)
    with torch.no_grad():last_values=model(tensor_batch(encoder,[o['state'] for o in observations],device))['values'].cpu().numpy()
    collection_seconds=time.perf_counter()-started
    return {'states':states,'action_rows':action_rows,'logps':logps,'value_rows':value_rows,'reward_rows':reward_rows,'done_rows':done_rows,'results':results,'new_episodes':new_episodes,'spins':spins,'entropy_coefficients':entropy_coefficients,'packing_seconds':packing_seconds,'inference_seconds':inference_seconds,'actor_seconds':actor_seconds,'decision_entropy':decision_entropy,'origin_steps':origin_steps,'toggle_choices':toggle_choices,'toggle_opportunities':toggle_opportunities,'item_use_choices':item_use_choices,'toggle_enable_choices':toggle_enable_choices,'toggle_probability_sum':toggle_probability_sum,'board_choices':board_choices,'board_opportunities':board_opportunities,'board_skips':board_skips,'last_values':last_values,'episodes':episodes,'collection_seconds':collection_seconds},observations
