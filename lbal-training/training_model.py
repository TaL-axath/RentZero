"""Entity transformer, three candidate heads, three critics and two auxiliaries."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lbal-env'))
import numpy as np
import torch
from torch import nn
import math
from pure_encoding import StateEncoder,FIELDS,LEAN_STATE,STATE_PROFILES
from training_arrays import state_arrays,token_count,action_count
from training_arrays import policy_heads,essence_batch,ESSENCE_DIM

CANDIDATE_SLOT_MODE='shared-middle-v1'


def training_model_config(config):
    """Resume legacy weights with the same tensor layout and lean observations."""
    return dict(config,candidate_slot_mode=CANDIDATE_SLOT_MODE,state_profile=LEAN_STATE)


def resume_compatible(saved,requested):
    if saved==requested:return True
    return (saved.get('candidate_slot_mode',CANDIDATE_SLOT_MODE)==CANDIDATE_SLOT_MODE
            and saved.get('state_profile') in STATE_PROFILES
            and training_model_config(saved)==requested)


def tensor_batch(encoder,states,device,*,compact_actions=False):
    raw=numpy_batch(encoder,states);result={}
    if compact_actions:
        result['valid_actions']=torch.as_tensor(np.flatnonzero(raw['action_mask']),dtype=torch.long,device=device)
    integer={'token_ids','token_kinds','token_attributes','action_kinds','action_targets','action_distributions'}
    boolean={'attribute_mask','value_mask','token_mask','action_mask'}
    for key in integer|boolean|{'token_values','action_values'}:
        dtype=np.int64 if key in integer else np.bool_ if key in boolean else np.float32
        result[key]=torch.as_tensor(np.asarray(raw[key],dtype=dtype),device=device)
    result['policy_head']=torch.as_tensor(policy_heads(encoder,raw['token_attributes'][:,0]),device=device)
    if any('essence_context' in s for s in states):
        result['essence_context']=torch.as_tensor(essence_batch(states),device=device)
    if 'relations' in states[0]:
        from pure_relations import FEATURES,FINGERPRINT
        if any(s.get('relation_sha256')!=FINGERPRINT for s in states):raise ValueError('Relation schema mismatch')
        d=len(FEATURES);extra=np.zeros((len(states),raw['action_mask'].shape[1],2*d),np.float32)
        for i,state in enumerate(states):
            a=action_count(state);extra[i,:a,:d]=state['relations'];extra[i,:a,d:]=state['relation_mask']
        result['relations']=torch.as_tensor(extra,device=device)
    elif any('relations' in s for s in states):raise ValueError('Mixed relation feature batches')
    if 'economics' in states[0]:
        from candidate_economics import FIELDS as ECONOMIC_FIELDS,FINGERPRINT as ECONOMIC_FINGERPRINT
        if any(s.get('economic_sha256')!=ECONOMIC_FINGERPRINT for s in states):raise ValueError('Economic schema mismatch')
        d=len(ECONOMIC_FIELDS);extra=np.zeros((len(states),raw['action_mask'].shape[1],2*d),np.float32)
        for i,state in enumerate(states):
            a=action_count(state);extra[i,:a,:d]=state['economics'];extra[i,:a,d:]=state['economic_mask']
        result['economics']=torch.as_tensor(extra,device=device)
    elif any('economics' in s for s in states):raise ValueError('Mixed economic feature batches')
    if 'budget' in states[0]:
        from rent_features import FIELDS as BUDGET_FIELDS
        arr=np.zeros((*raw['action_mask'].shape,len(BUDGET_FIELDS)),np.float32)
        for i,s in enumerate(states):arr[i,:action_count(s)]=s['budget']
        result['budget']=torch.as_tensor(arr,device=device)
    return result


def numpy_batch(encoder,states):
    """Pack directly into contiguous arrays, without expanding numeric arrays into Python scalars."""
    if not states:raise ValueError('Empty batch')
    if any(s['schema_sha256']!=encoder.fingerprint for s in states):raise ValueError('Mixed encoder schemas')
    n=len(states);nt=max(token_count(s) for s in states)
    na=max(1,max(action_count(s) for s in states))
    prepared=[s['_arrays'] if '_arrays' in s else state_arrays(s) for s in states]
    nk=max(arr['token_attributes'].shape[1] for arr in prepared)
    raw={}
    for key in ('token_ids','token_kinds'):raw[key]=np.zeros((n,nt),np.int64)
    raw['token_attributes']=np.zeros((n,nt,nk),np.int64)
    raw['attribute_mask']=np.zeros((n,nt,nk),bool)
    raw['token_values']=np.zeros((n,nt,len(FIELDS)),np.float32)
    raw['value_mask']=np.zeros((n,nt,len(FIELDS)),bool)
    raw['token_mask']=np.zeros((n,nt),bool)
    raw['action_kinds']=np.zeros((n,na),np.int64)
    for key in ('action_targets','action_distributions'):raw[key]=np.full((n,na),-1,np.int64)
    raw['action_values']=np.zeros((n,na,2),np.float32)
    raw['action_mask']=np.zeros((n,na),bool)
    for i,state in enumerate(states):
        t=token_count(state);a=action_count(state)
        raw['token_mask'][i,:t]=True;raw['action_mask'][i,:a]=True
        arrays=prepared[i];k=arrays['token_attributes'].shape[1]
        for key in ('token_ids','token_kinds','token_values','value_mask'):raw[key][i,:t]=arrays[key]
        for key in ('token_attributes','attribute_mask'):raw[key][i,:t,:k]=arrays[key]
        for key in ('action_kinds','action_targets','action_distributions','action_values'):raw[key][i,:a]=arrays[key]
    return raw


def mlp(input_dim,hidden,output):return nn.Sequential(nn.Linear(input_dim,hidden),nn.GELU(),nn.Linear(hidden,output))


def toggle_policy_logits(logits,gate,toggles,legal):
    """A learned Bernoulli gate controls total toggle mass, independent of count.

    Conditional preferences within each branch remain unchanged. States with
    only one available branch keep the original policy, including forced actions.
    """
    toggles=toggles & legal;ordinary=legal & ~toggles
    both=toggles.any(-1,keepdim=True) & ordinary.any(-1,keepdim=True)
    base=logits.masked_fill(~ordinary,-1e9).log_softmax(-1)
    control=logits.masked_fill(~toggles,-1e9).log_softmax(-1)
    gated=torch.where(toggles,control+nn.functional.logsigmoid(gate),base+nn.functional.logsigmoid(-gate))
    return torch.where(both,gated,logits).masked_fill(~legal,-1e9)


class PolicyValueNet(nn.Module):
    def __init__(self,encoder,config):
        super().__init__();d=config['width']
        mode=config.get('candidate_slot_mode')
        if mode not in (None,CANDIDATE_SLOT_MODE):raise ValueError('Unknown candidate slot mode')
        self.shared_candidate_slots=mode==CANDIDATE_SLOT_MODE
        self.candidate_kind=encoder.kinds['candidate']
        self.fixed_candidate_kind=encoder.kinds['fixed_candidate']
        self.slot_column=FIELDS.index('slot_index')
        self.content=nn.Embedding(len(encoder.ids),d,padding_idx=0)
        self.kind=nn.Embedding(len(encoder.kinds),d,padding_idx=0)
        self.numeric=nn.Linear(2*len(FIELDS),d)
        self.binding=mlp(d,2*d,d)
        layer=nn.TransformerEncoderLayer(d,config['heads'],config['ff_width'],dropout=0.,activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,config['layers'],norm=nn.LayerNorm(d),enable_nested_tensor=False)
        self.global_mix=mlp(2*d,2*d,d)
        self.action=nn.Embedding(len(encoder.action_kinds),d,padding_idx=0)
        self.cost=nn.Linear(2,d)
        self.policy=nn.ModuleList([mlp(4*d,2*d,1) for _ in range(3)])
        self.values=nn.ModuleList([mlp(d,2*d,1) for _ in range(3)])
        self.rent_aux=mlp(d,2*d,1);self.income_aux=mlp(d,2*d,3)
        self.relation_projection=None
        if config.get('relation_dim',0):
            from pure_relations import FEATURES,FINGERPRINT
            if config['relation_dim']!=len(FEATURES) or config.get('relation_sha256')!=FINGERPRINT:raise ValueError('Relation model schema mismatch')
            self.relation_projection=nn.Linear(2*len(FEATURES),d)
            nn.init.zeros_(self.relation_projection.weight);nn.init.zeros_(self.relation_projection.bias)
        self.economic_projection=None
        if config.get('economic_dim',0):
            from candidate_economics import FIELDS as ECONOMIC_FIELDS,FINGERPRINT as ECONOMIC_FINGERPRINT
            if config['economic_dim']!=len(ECONOMIC_FIELDS) or config.get('economic_sha256')!=ECONOMIC_FINGERPRINT:raise ValueError('Economic model schema mismatch')
            self.economic_projection=nn.Linear(2*len(ECONOMIC_FIELDS),d)
            nn.init.zeros_(self.economic_projection.weight);nn.init.zeros_(self.economic_projection.bias)
        for head in self.policy:
            nn.init.orthogonal_(head[-1].weight,gain=.01);nn.init.zeros_(head[-1].bias)
        for head in self.values:nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)
        # Append the module so existing optimizer parameter IDs keep their order.
        encoder.state_profile=config.get('state_profile')
        if encoder.state_profile not in STATE_PROFILES:raise ValueError('Unknown state profile')
        encoder.item_control_scope=config.get('item_control_scope')
        self.pruned_disabled_column=None
        if encoder.item_control_scope:
            from pure_item_scope import SCOPE_VERSION, OMIT_ENABLED_STATE
            if encoder.item_control_scope != SCOPE_VERSION:raise ValueError('Unknown item control scope')
            self.pruned_disabled_column=FIELDS.index('disabled')
            self.item_kind=encoder.kinds['item']
            mask=torch.zeros(len(encoder.ids),dtype=torch.bool)
            for t in OMIT_ENABLED_STATE:mask[encoder.ids['item:'+t]]=True
            self.register_buffer('passive_enabled_ids',mask,persistent=False)
        self.toggle_kind=encoder.action_kinds.get('toggle',-1)
        self.toggle_gate=None
        if 'toggle_gate_prior' in config:
            prior=float(config['toggle_gate_prior'])
            if not 0<prior<1:raise ValueError('toggle_gate_prior must be between zero and one')
            self.toggle_gate=nn.Linear(d,1)
            nn.init.zeros_(self.toggle_gate.weight)
            nn.init.constant_(self.toggle_gate.bias,math.log(prior/(1-prior)))

        self.board_gate=None
        self.board_kinds=(encoder.action_kinds['swap'],encoder.action_kinds['respin'])
        if config.get('board_controller') and ('board_gate_prior' in config or config['board_controller']!='board-delta-v1'):
            raise ValueError('Expected one external board controller and no trainable board gate')
        if 'board_gate_prior' in config:
            prior=float(config['board_gate_prior'])
            if not 0<prior<1:raise ValueError('Invalid board gate prior')
            self.board_gate=nn.Linear(d,1)
            nn.init.zeros_(self.board_gate.weight)
            nn.init.constant_(self.board_gate.bias,math.log(prior/(1-prior)))

        self.survival_aux=None
        if config.get('survival_aux',False):
            self.survival_aux=mlp(d,2*d,3)
            nn.init.zeros_(self.survival_aux[-1].weight);nn.init.zeros_(self.survival_aux[-1].bias)

        # Optional donor branch: never replace symbol/item drafts or removals.
        self.item_operation_policy=None
        self.item_operation_kinds=tuple(encoder.action_kinds[k] for k in ('toggle','use','swap','respin'))
        if config.get('item_operation_policy',False):
            self.item_operation_policy=mlp(4*d,2*d,1)
        self.timing=None
        if config.get('essence_timing'):
            if config['essence_timing']!='gain-v1' or not config.get('board_controller'):
                raise ValueError('Essence timing requires a frozen proposal network')
            self.use_kind=encoder.action_kinds['use']
            self.timing=mlp(d+ESSENCE_DIM,64,1)
            self.timing_prior=nn.Linear(ESSENCE_DIM,1,bias=False)
            self.timing_context=nn.Linear(ESSENCE_DIM,d,bias=False)
            nn.init.zeros_(self.timing[-1].weight);nn.init.zeros_(self.timing[-1].bias)
            nn.init.zeros_(self.timing_context.weight);nn.init.zeros_(self.timing_prior.weight)
            # Warm-start greedy play at the specialist's zero-gain boundary.
            with torch.no_grad():self.timing_prior.weight[0,2]=1.7
        self.removal_timing=None
        if config.get('removal_timing'):
            from removal_policy import RemovalTiming
            self.removal_timing=RemovalTiming(d,encoder,config['removal_timing'])

        encoder.rent_budget=config.get('rent_budget')
        self.budget_state=self.action_rent=None
        if encoder.rent_budget:
            from rent_features import GLOBAL,FIELDS as BUDGET_FIELDS,VERSION
            if encoder.rent_budget!=VERSION:raise ValueError('Unsupported rent features')
            self.budget_state=nn.Linear(len(GLOBAL),d,bias=False)
            self.budget_action=nn.Linear(len(BUDGET_FIELDS),d,bias=False)
            nn.init.zeros_(self.budget_state.weight)
            nn.init.zeros_(self.budget_action.weight)
        if config.get('action_rent'):
            if config['action_rent']!='selected-v1' or not self.budget_state:raise ValueError('Unsupported action rent version')
            self.action_rent=mlp(4*d+len(BUDGET_FIELDS),96,1)
            nn.init.zeros_(self.action_rent[-1].weight)
            nn.init.zeros_(self.action_rent[-1].bias)

        self.symbol_gate=None
        if config.get('symbol_gate'):
            from symbol_policy import SymbolGate
            self.symbol_gate=SymbolGate(d,encoder,self.policy[0],config['symbol_gate'])

    def forward(self,batch,*,encoder_dtype=None,compact_attributes=False,predict_rent=False):
        b=batch
        if compact_attributes:
            # Avoid materializing [batch, tokens, attributes, width].
            ids=b['token_attributes'].masked_fill(~b['attribute_mask'],0)
            attrs=nn.functional.embedding_bag(ids.flatten(0,1),self.content.weight,
                mode='sum',padding_idx=0).reshape(*ids.shape[:2],-1)
        else:
            attrs=(self.content(b['token_attributes'])*b['attribute_mask'].unsqueeze(-1)).sum(2)
        attrs=attrs/b['attribute_mask'].sum(2).clamp_min(1).unsqueeze(-1)
        numeric_input=torch.cat((b['token_values'],b['value_mask'].float()),-1)
        if self.shared_candidate_slots:
            # Normalize at the shared numeric encoder, after Python/native packing
            # and cache lookup. Never edit cached inputs or action target indices.
            cards=(b['token_kinds']==self.candidate_kind)|(b['token_kinds']==self.fixed_candidate_kind)
            numeric_input[...,self.slot_column].masked_fill_(cards,math.log1p(1))
        x=self.content(b['token_ids'])+self.kind(b['token_kinds'])+attrs+self.numeric(numeric_input)
        if self.pruned_disabled_column is not None:
            # Reconstruct the OLD constant enabled-state contribution from static
            # item identity, without transmitting the redundant numeric field.
            # This makes migration exactly preserve old logits and value estimates.
            col=self.pruned_disabled_column
            inferred=(b['token_kinds']==self.item_kind) & self.passive_enabled_ids[b['token_ids']] & ~b['value_mask'][:,:,col]
            x=x+inferred.unsqueeze(-1)*self.numeric.weight[:,len(FIELDS)+col]
        x=x+self.binding(x)
        if encoder_dtype is not None:
            # Keep residuals, prediction heads and all PPO math in float32.
            with torch.autocast('cuda',dtype=encoder_dtype):
                if 'packed_layout' in b and encoder_dtype==torch.float16:
                    from packed_encoder import encode
                    x=encode(self.encoder,x,*b['packed_layout'])
                else:
                    x=self.encoder(x,src_key_padding_mask=~b['token_mask'])
            x=x.float()
        else:
            x=self.encoder(x,src_key_padding_mask=~b['token_mask'])
        pooled=(x*b['token_mask'].unsqueeze(-1)).sum(1)/b['token_mask'].sum(1).clamp_min(1).unsqueeze(-1)
        g=self.global_mix(torch.cat((x[:,0],pooled),-1));n,a=b['action_targets'].shape;d=x.shape[-1]
        context=b.get('essence_context')
        if context is not None:
            if self.timing is None:raise ValueError('Timing observation requires a timing checkpoint')
            g=g+self.timing_context(context)
        def referenced(key):
            index=b[key];r=x.gather(1,index.clamp_min(0).unsqueeze(-1).expand(-1,-1,d))
            return r*(index>=0).unsqueeze(-1)
        action=self.action(b['action_kinds'])+self.cost(b['action_values'])
        if self.relation_projection is not None:action=action+self.relation_projection(b['relations'])
        if self.economic_projection is not None:action=action+self.economic_projection(b['economics'])
        if self.budget_state is not None:
            g=g+self.budget_state(b['budget'][:,0,:self.budget_state.in_features])
            action=action+self.budget_action(b['budget'])
        valid=b.get('valid_actions')
        if valid is not None and self.item_operation_policy is None:
            row=valid//a
            def selected(key):
                idx=b[key].reshape(-1)[valid]
                return x[row,idx.clamp_min(0)]*(idx>=0).unsqueeze(-1)
            z=torch.cat((g[row],selected('action_targets'),action.flatten(0,1)[valid],selected('action_distributions')),-1)
            scores=torch.stack([head(z).squeeze(-1) for head in self.policy],-1)
            chosen=scores.gather(-1,b['policy_head'][row,None]).squeeze(-1)
            logits=chosen.new_full((n*a,),-1e9).scatter_(0,valid,chosen).view(n,a)
        else:
            z=torch.cat((g[:,None].expand(-1,a,-1),referenced('action_targets'),action,referenced('action_distributions')),-1)
            scores=torch.stack([head(z).squeeze(-1) for head in self.policy],-1)
            logits=scores.gather(-1,b['policy_head'][:,None,None].expand(-1,a,1)).squeeze(-1)
        if self.item_operation_policy is not None:
            operation=torch.zeros_like(b['action_mask'])
            for kind in self.item_operation_kinds:operation |= b['action_kinds']==kind
            operation &= b['policy_head'][:,None]==2
            logits=torch.where(operation,self.item_operation_policy(z).squeeze(-1),logits)
        logits=logits.masked_fill(~b['action_mask'],-1e9)
        if self.symbol_gate is not None:
            logits=self.symbol_gate(b,g,x,z,logits,valid if self.item_operation_policy is None else None)
        if self.toggle_gate is not None:
            logits=toggle_policy_logits(logits,self.toggle_gate(g),b['action_kinds']==self.toggle_kind,b['action_mask'])
        if self.board_gate is not None:
            board=(b['action_kinds']==self.board_kinds[0]) | (b['action_kinds']==self.board_kinds[1])
            logits=toggle_policy_logits(logits,self.board_gate(g),board,b['action_mask'])
        if context is not None:
            active=(context[:,:2].sum(-1,keepdim=True)>0) & b['action_mask']
            spend=self.timing_prior(context)+self.timing(torch.cat((g,context),-1))
            logits=torch.where(active,torch.where(b['action_kinds']==self.use_kind,spend,0.),logits)
        if self.removal_timing is not None:
            logits=self.removal_timing(b,x,g,logits)
        result=dict(logits=logits,values=torch.cat([head(g) for head in self.values],-1),rent=self.rent_aux(g).squeeze(-1),income=self.income_aux(g))
        if predict_rent and self.action_rent is not None:
            # Learn a per-action correction to the current state forecast.
            # No target or future information enters the policy.
            compact=valid is not None and self.item_operation_policy is None
            features=b['budget'].flatten(0,1)[valid] if compact else b['budget']
            delta=self.action_rent(torch.cat((z,features),-1)).squeeze(-1)
            if compact:delta=delta.new_zeros(n*a).scatter_(0,valid,delta).view(n,a)
            result['action_rent']=(result['rent'].detach()[:,None]+delta).masked_fill(~b['action_mask'],-torch.inf)
        if self.survival_aux is not None:result['survival']=self.survival_aux(g)
        return result
