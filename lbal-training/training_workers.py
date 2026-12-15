"""CPU actors; deterministic-only UI actions are folded into policy steps."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lbal-env'))
import multiprocessing as mp
import pickle
import random
import traceback
import numpy as np
from pure_env import PureDecisionEnv
from pure_encoding import StateEncoder
from training_arrays import state_arrays


def compact(encoder,obs):
    proposal=obs.get('essence_proposal')
    if proposal is not None:
        # Encode only a binary item decision. Restore the executable action for env.step.
        labels=obs['actions']
        index,features=proposal
        obs=dict(obs,actions=['board_skip',f'use:{index}'],
                 decision_context=dict(obs['decision_context'],board=[],board_multipliers=[]))
    direct=getattr(encoder,'array_only',False) and getattr(encoder,'direct_arrays',True)
    state=encoder.encode(obs,array_output=direct);state.pop('draft_distributions')
    if getattr(encoder,'relation_features',False):
        from candidate_relations import candidate_features, FINGERPRINT
        state['relations'],state['relation_mask']=getattr(encoder,'_native_relations',candidate_features)(obs)
        state['relation_sha256']=FINGERPRINT
    if getattr(encoder,'economic_features',False):
        from candidate_economics import candidate_features as economic_features,FINGERPRINT as ECONOMIC_FINGERPRINT
        state['economics'],state['economic_mask']=getattr(encoder,'_native_economics',economic_features)(obs)
        state['economic_sha256']=ECONOMIC_FINGERPRINT
    if getattr(encoder,'rent_budget',False):
        from rent_features import budget
        state['budget']=budget(obs)
    arrays=state['_arrays'] if direct else state_arrays(state);state['_arrays']=arrays
    if proposal is not None:
        state['action_labels']=labels
        state['essence_context']=features
    if getattr(encoder,'array_only',False):
        state.pop('tokens',None);state.pop('actions',None)
        return state
    values=arrays['token_values'];masks=arrays['value_mask']
    for i,token in enumerate(state['tokens']):
        token['values']=values[i]
        token['value_mask']=masks[i]
    return state


def draft_band(obs):
    """Pre-action size for optional symbol offers with a legal pick and skip."""
    if (obs['decision_context']['offer_kind']!='symbols' or 'skip' not in obs['actions']
        or not any(a.startswith('pick:') for a in obs['actions'])):return None
    n=len(obs['symbols'])
    return 'under' if n<20 else 'large' if n>=25 else 'normal'


class Actor:
    def __init__(self,seed,config):
        self.rng=random.Random(seed);self.env=PureDecisionEnv();self.encoder=StateEncoder();self.config=config
        if config.get('native_hotspots',False):
            from native_hotspots import encoder
            self.encoder=encoder()
        self.curriculum_rng=random.Random(seed ^ 0x6A09E667)
        self.encoder.state_profile=config.get('model',{}).get('state_profile')
        self.encoder.item_control_scope=config.get('model',{}).get('item_control_scope')
        self.encoder.relation_features=bool(config.get('model',{}).get('relation_dim',0))
        self.encoder.economic_features=bool(config.get('model',{}).get('economic_dim',0))
        self.encoder.rent_budget=config.get('model',{}).get('rent_budget')
        self.encoder.array_only=config.get('array_only_ipc',False)
        self.encoder.direct_arrays=config.get('direct_array_encoding',True)
        self.board_net=None
        if config.get('board_specialist') or config.get('model',{}).get('board_controller'):
            from frozen_board import controller
            self.board_net=controller(config)
        self.board_events=[]

    def _resolve_board(self):
        if self.board_net is None:return
        from frozen_board import choose,propose
        while self.obs['phase']=='board_modify':
            item=self.obs['decision_context']['board_items'][0]
            if self.config['model'].get('essence_timing') and item.endswith('_essence'):
                from pure_items import DATA
                move,gain=propose(self.board_net,self.obs)
                index,held=next((i,it) for i,it in enumerate(self.obs['items']) if it['type']==item and not it['disabled'])
                limit=DATA[item]['values'][0]
                remaining=max(0,limit-held['saved_value'])
                features=np.asarray([item=='oil_can_essence',item=='swapping_device_essence',
                    np.arcsinh(gain/5.),remaining/limit,max(0,held.get('destroy_counters',1)-1),
                    self.obs['rent_paid']/12,self.obs['spins_left']/10,self.obs['boss']['active']],np.float32)
                self.obs=dict(self.obs,actions=['board_skip',move],essence_proposal=(index,features))
                return
            move=choose(self.board_net,self.obs)
            self.obs,*_=self.env.step(move,revision=self.obs['revision'])
            self.board_events.append((item,move))

    def reset(self,plan):
        self.control_toggles=set()
        self.pressure_start=None
        self.mixed_start=None;self.prefix_labels=None
        self.item_toggles=0;self.item_uses=0
        from exploration_states import maybe_restore
        if maybe_restore(self,plan):
            if self.board_net is not None and self.obs['phase']=='board_modify':
                raise ValueError('Curriculum must start at a main-policy decision')
            self._filter_controls()
            if self.prefix_labels is not None and self.obs['actions']!=self.prefix_labels:
                raise ValueError('Restored prefix action mask changed')
            return dict(state=compact(self.encoder,self.obs),summary=self.summary())
        self.episode_origin='normal';self.curriculum_bucket=None;self.future_seed=None
        self.start_rent_paid=0;self.start_spins=0
        floor=self.rng.choices(plan['floors'],plan['weights'])[0]
        self.game_seed=self.config.get('environment_seed_offset',0)+self.rng.randrange(500_000_000)
        self.obs=self.env.reset(seed=self.game_seed,floor=floor,unlocked=True)
        self._filter_controls()
        self.item_toggles=0;self.item_uses=0;self.action_count=0;self.rerolls=0;self.removals=0;self.boss_seen=False
        # The opening spin is mandatory and has no controllable decision.
        while not self.obs['terminal'] and len(self.obs['actions'])==1:
            self._step(self.obs['actions'][0])
        if self.obs['terminal']:raise RuntimeError('Initial forced actions reached terminal unexpectedly')
        return dict(state=compact(self.encoder,self.obs),summary=self.summary())
    def summary(self):
        return dict({k:self.obs[k] for k in ('phase','floor','coins','rent','rent_paid','spins','spins_left')},
                    curriculum_bucket=self.curriculum_bucket,
                    origin=self.episode_origin,boss_active=self.obs['boss']['active'],decision_kind='essence_timing' if 'essence_proposal' in self.obs else self.obs['decision_context']['offer_kind'] or 'spin_remove')
    def _filter_controls(self):
        if self.config.get('model',{}).get('item_control_scope'):
            from pure_item_scope import EXTRA_OPERATION_ITEMS,toggle_relevant
            from pure_fine_print import FinePrint
            rules=FinePrint(self.obs['boss']['fine_print'])
            toggle_context=None
            if self.config.get('state_item_toggle_mask'):
                from pure_toggle_context import ToggleContext,VERSION,TARGETS,SPECIAL
                if self.config['state_item_toggle_mask']!=VERSION:raise ValueError('Unknown state toggle scope')
                if self.obs['phase']=='spin' and self.obs['decision_context']['offer_kind'] is None and any(not i['disabled'] and (i['type'] in TARGETS or i['type'] in SPECIAL) for i in self.obs['items']):toggle_context=ToggleContext(self.obs)
            def allowed(action):
                if action.startswith('use:'):
                    item=self.obs['items'][int(action.split(':')[1])]
                    if item['type']=='coffee' and self.obs['phase']=='rent_due' and self.obs['coins']>=self.obs['rent']:return False
                if not action.startswith('toggle:'):return True
                # Native Item._input/update only allow toggles with no email open.
                # Rent rescue uses explicit prompt buttons, not toggling in drafts.
                if self.obs['phase']!='spin' or self.obs['decision_context']['offer_kind'] is not None:return False
                item=self.obs['items'][int(action.split(':')[1])]
                if toggle_context is not None:return toggle_context.reason(item,taxed=rules.has(17,item['type'])) is None
                return toggle_relevant(item['type'],disabled=item['disabled'],taxed=rules.has(17,item['type']))
            self.obs['actions']=[a for a in self.obs['actions'] if allowed(a)]
        if self.config.get('disable_item_toggles',False):
            self.obs['actions']=[a for a in self.obs['actions'] if not a.startswith('toggle:')]
        elif self.config.get('canonical_item_toggles',True):
            self.obs['actions']=[a for a in self.obs['actions'] if not a.startswith('toggle:') or self.obs['items'][int(a.split(':')[1])]['type'] not in self.control_toggles]

        # Restrict legal draft actions only. Leave generated symbols and the
        # environment intact. Forced all-banned offers need a legal fallback.
        banned=self.config.get('no_mining')
        if banned and self.obs['cards']:
            excluded={f"pick:{c['slot']}" for c in self.obs['cards'] if c['type'] in banned}
            kept=[a for a in self.obs['actions'] if a not in excluded]
            if excluded and kept:
                self.obs['actions']=kept
                for card in self.obs['cards']:
                    if card['selectable'] and card['type'] in banned:
                        card.update(selectable=False,blocked_reason='excluded_by_training_scope')

    def _step(self,action):
        if action not in self.obs['actions']:raise ValueError('Action excluded by policy scope or toggle canonicalization')
        if self.config.get('disable_item_toggles',False) and action.startswith('toggle:'):
            raise ValueError('Item toggle actions are disabled by sampler configuration')
        self.action_count+=1
        if self.action_count>self.config['max_episode_actions']:raise RuntimeError('Episode action cap exceeded; refusing to relabel truncation as failure')
        self.rerolls+=action=='reroll';self.removals+=action.startswith('remove:')
        before=self.obs
        if action.startswith('toggle:'):
            self.item_toggles+=1
            self.control_toggles.add(before['items'][int(action.split(':')[1])]['type'])
        else:self.control_toggles.clear()
        self.item_uses+=action.startswith('use:')
        self.obs,*_=self.env.step(action,revision=before['revision'])
        if 'essence_proposal' in before:
            self.board_events.append((before['decision_context']['board_items'][0],action))
        # Fold ordinary moves into the preceding step. Only charge decisions enter PPO.
        if self.obs['phase']=='board_modify':self._resolve_board()
        # Canonicalize only the sampler: each item can change state once before
        # the next non-toggle decision. All final enabled/disabled subsets are
        # still reachable; reversing an idle toggle adds no game outcome.
        # PureDecisionEnv retains the unrestricted native toggle semantics.
        self._filter_controls()
        self.boss_seen|=before['boss']['active'] or self.obs['boss']['active']
        rewards=np.array([float(self.obs['won']),max(0,min(12,self.obs['rent_paid'])-min(12,before['rent_paid']))/12,
            max(0,before['boss']['hp']-self.obs['boss']['hp'])/before['boss']['max_hp'] if before['boss']['active'] else 0],dtype=np.float32)
        income=self.env.last_spin_net if self.obs['spins']>before['spins'] else None
        return rewards,income,self.obs['rent_paid']>before['rent_paid']
    def step(self,action,plan):
        self.board_events=[]
        removal=None
        draft=draft_band(self.obs) if self.config.get('model',{}).get('symbol_gate') else None
        if (self.config.get('model',{}).get('removal_timing') and (action=='spin' or action.startswith('remove:'))
                and any(a.startswith('remove:') for a in self.obs['actions'])):
            n=len(self.obs['symbols'])
            removal=('under' if n<20 else 'full' if n==20 else 'over',action!='spin')
        rewards=np.zeros(3,dtype=np.float32);first_income=None;rent_event=None
        while True:
            r,income,paid=self._step(action);rewards+=r
            if income is not None and first_income is None:first_income=income
            if paid and rent_event is None:rent_event=1.
            if self.obs['terminal'] or len(self.obs['actions'])!=1:break
            action=self.obs['actions'][0]
        done=self.obs['terminal'];episode=None
        if done:
            if rent_event is None:rent_event=float(self.obs['won'])
            episode=dict(seed=self.game_seed,won=self.obs['won'],phase=self.obs['phase'],floor=self.obs['floor'],rent_paid=self.obs['rent_paid'],spins=self.obs['spins'],actions=self.action_count,boss_entered=self.boss_seen,
                         rent_gap=max(0,(self.obs['rent'] or 0)-self.obs['coins'])/max(1,self.obs['rent'] or 1),rerolls_used=self.rerolls,removals_used=self.removals,rerolls_left=self.obs['resources']['rerolls'],removals_left=self.obs['resources']['removals'])
            episode.update(item_toggles=self.item_toggles,item_uses=self.item_uses)
            episode.update(origin=self.episode_origin,start_rent_paid=self.start_rent_paid,start_spins=self.start_spins,
                           curriculum_bucket=self.curriculum_bucket,future_seed=self.future_seed)
            if self.pressure_start is not None:
                episode.update(pressure_start=self.pressure_start,pressure_paid=int(self.obs['rent_paid']>self.start_rent_paid))
            if self.mixed_start is not None:episode['mixed_start']=self.mixed_start
            next_state=self.reset(plan)
        else:next_state=dict(state=compact(self.encoder,self.obs),summary=self.summary())
        result=dict(next_state,rewards=rewards,done=done,episode=episode,income=first_income,rent_event=rent_event)
        if self.board_events:result['board_events']=self.board_events
        if removal:result['removal_decision']=removal
        if draft:result['draft_band']=draft
        return result


def pack_rows(rows):
    """Use two contiguous arrays per state on the pipe, not two per token."""
    packed=[]
    for row in rows:
        state=row['state'];tokens=state['tokens']
        arrays=state.get('_arrays')
        values=arrays['token_values'] if arrays is not None else np.asarray([t['values'] for t in tokens],dtype=np.float32)
        masks=arrays['value_mask'] if arrays is not None else np.asarray([t['value_mask'] for t in tokens],dtype=np.bool_)
        metadata=[{k:v for k,v in t.items() if k not in ('values','value_mask')} for t in tokens]
        packed.append(dict(row,state=dict(state,tokens=metadata),_numeric=(values,masks)))
    return packed


def unpack_rows(rows):
    for row in rows:
        values,masks=row.pop('_numeric')
        for i,token in enumerate(row['state']['tokens']):
            token['values']=values[i];token['value_mask']=masks[i]
    return rows


def worker(connection,seeds,config,slot=None):
    try:
        if config.get('board_specialist'):
            import torch
            torch.set_num_threads(1)
        actors=[Actor(seed,config) for seed in seeds]
        while True:
            command,payload=connection.recv()
            if command=='close':break
            if command=='reset':result=[a.reset(payload) for a in actors]
            else:
                actions,plan=payload;result=[a.step(action,plan) for a,action in zip(actors,actions)]
            if slot is not None:
                # One outstanding command per worker. Receiver takes ownership
                # of a private copy before the next step can overwrite this slot.
                payload=pickle.dumps(result,protocol=5)
                if len(payload)<=len(slot):
                    memoryview(slot).cast('B')[:len(payload)]=payload
                    connection.send(('shared',len(payload)))
                else:connection.send(('large',payload))
            else:connection.send(('ok',pack_rows(result) if config.get('packed_ipc',True) and not config.get('array_only_ipc',False) else result))
    except BaseException:connection.send(('error',traceback.format_exc()))
    finally:connection.close()


class VectorActors:
    def __init__(self,config):
        self.config=config;self.processes=[];self.connections=[];self.counts=[];self.slots=[]
        seeds=[config['seed']+i*9973 for i in range(config['num_envs'])]
        if config['workers']==0:self.local=[Actor(s,config) for s in seeds];return
        ctx=mp.get_context('spawn');self.local=None
        workers=min(config['workers'],len(seeds));offset=0
        for i in range(workers):
            count=len(seeds)//workers+int(i<len(seeds)%workers);parent,child=ctx.Pipe()
            slot=ctx.RawArray('B',config.get('ipc_slot_bytes',2**21)) if config.get('shared_ipc') and config.get('array_only_ipc') else None
            self.slots.append(slot)
            p=ctx.Process(target=worker,args=(child,seeds[offset:offset+count],config,slot),daemon=True);p.start();child.close()
            self.processes.append(p);self.connections.append(parent);self.counts.append(count);offset+=count
    def _read(self,i,connection):
        status,data=connection.recv()
        if status=='shared':
            slot=self.slots[i]
            if not 0<data<=len(slot):raise RuntimeError('Bad shared batch length')
            return pickle.loads(memoryview(slot).cast('B')[:data])
        if status=='large':return pickle.loads(data)
        if status!='ok':raise RuntimeError(data)
        return unpack_rows(data) if self.config.get('packed_ipc',True) and not self.config.get('array_only_ipc',False) else data

    def _receive(self):
        if self.config.get('ready_worker_receive',True):
            from multiprocessing.connection import wait
            pending=dict(enumerate(self.connections));batches=[None]*len(pending)
            while pending:
                ready=wait(list(pending.values()),timeout=5.)
                if not ready:
                    dead=[self.processes[i].pid for i in pending if not self.processes[i].is_alive()]
                    if dead:raise RuntimeError(f'Environment workers exited without a response: {dead}')
                    continue
                for i,connection in list(pending.items()):
                    if connection not in ready:continue
                    batches[i]=self._read(i,connection)
                    del pending[i]
            # Completion order must never change environment/action alignment.
            return [row for batch in batches for row in batch]
        result=[]
        for i,connection in enumerate(self.connections):
            result.extend(self._read(i,connection))
        return result
    def reset(self,plan):
        if self.local is not None:return [a.reset(plan) for a in self.local]
        for c in self.connections:c.send(('reset',plan))
        return self._receive()
    def step(self,actions,plan):
        if self.local is not None:return [a.step(action,plan) for a,action in zip(self.local,actions)]
        offset=0
        for c,count in zip(self.connections,self.counts):c.send(('step',(actions[offset:offset+count],plan)));offset+=count
        return self._receive()
    def close(self):
        for c in self.connections:
            try:c.send(('close',None))
            except (BrokenPipeError,EOFError,OSError):pass
        for p in self.processes:
            p.join(5)
            if p.is_alive():p.terminate();p.join(5)
        for c in self.connections:c.close()
