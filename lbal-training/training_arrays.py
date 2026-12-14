"""Contiguous arrays for immutable rollout states; no PyTorch in CPU workers."""
import numpy as np

ESSENCE_DIM=8

def essence_batch(states):
    rows=np.zeros((len(states),ESSENCE_DIM),np.float32)
    for i,state in enumerate(states):
        if 'essence_context' in state:rows[i]=state['essence_context']
    return rows

def policy_heads(encoder,attrs):
    return np.where((attrs==encoder.ids['phase:choose_item']).any(1),1,
                    np.where((attrs==encoder.ids['phase:choose_symbol']).any(1),0,2)).astype(np.int64,copy=False)

def token_count(state):
    return len(state['_arrays']['token_ids']) if '_arrays' in state else len(state['tokens'])

def action_count(state):
    return len(state['_arrays']['action_kinds']) if '_arrays' in state else len(state['actions'])

def state_arrays(state):
    tokens=state['tokens'];actions=state['actions'];t=len(tokens);a=len(actions)
    k=max(1,max(len(x['attributes']) for x in tokens))
    arrays={
        'token_ids':np.asarray([x['id'] for x in tokens],dtype=np.int64),
        'token_kinds':np.asarray([x['kind'] for x in tokens],dtype=np.int64),
        'token_values':np.asarray([x['values'] for x in tokens],dtype=np.float32),
        'value_mask':np.asarray([x['value_mask'] for x in tokens],dtype=bool),
        'token_attributes':np.zeros((t,k),np.int64),
        'attribute_mask':np.zeros((t,k),bool),
        'action_kinds':np.asarray([x['kind'] for x in actions],dtype=np.int64),
        'action_targets':np.asarray([x['target'] for x in actions],dtype=np.int64),
        'action_distributions':np.asarray([x['distribution'] for x in actions],dtype=np.int64),
        'action_values':np.asarray([x['values'] for x in actions],dtype=np.float32).reshape(a,2),
    }
    for i,token in enumerate(tokens):
        n=len(token['attributes']);arrays['token_attributes'][i,:n]=token['attributes'];arrays['attribute_mask'][i,:n]=True
    return arrays
