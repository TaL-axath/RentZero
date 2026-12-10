"""Offline conditional symbol selection audit; never part of training collection."""
import argparse,json,hashlib
from collections import Counter,defaultdict
from pathlib import Path
import torch
import evaluation_selection as selection
from training_model import StateEncoder,PolicyValueNet
from train import evaluate,atomic_json
from pure_items import GROUPS
from pure_fine_print import FinePrint

FRUIT={'apple','banana','cherry','coconut','coconut_half','orange','peach','pear','strawberry','watermelon','void_fruit'}
FOCUS=FRUIT|{'dog','comedian','farmer','chef','mrs_fruit'}
BUCKET=lambda n:'0' if n==0 else '1' if n==1 else '2+'

def conditions(symbol,obs):
    counts=Counter(s['type'] for s in obs['symbols']);fp=FinePrint(obs['boss']['fine_print'])
    usable=lambda s:counts[s] if not fp.no_effect(s) else 0
    group=lambda g:sum(n for s,n in counts.items() if g in GROUPS[s])
    item=lambda t:sum(x.get('count',1) for x in obs['items'] if x['type']==t and not x.get('disabled'))
    result={'same_symbol':BUCKET(counts[symbol]),'mining_core':'present' if usable('archaeologist') else 'absent'}
    if symbol=='dog':
        result.update(comedian=BUCKET(usable('comedian')),other_humans=BUCKET(sum(n for s,n in counts.items() if 'doglikes' in GROUPS[s] and s!='comedian')))
    if symbol=='comedian':result.update(dogs=BUCKET(counts['dog']),funny_targets=BUCKET(group('funny')))
    if symbol in FRUIT:
        farmers=usable('farmer') if 'farmerlikes' in GROUPS[symbol] else 0
        chefs=usable('chef') if 'food' in GROUPS[symbol] else 0
        consumers=usable('mrs_fruit') if 'fruitlikes' in GROUPS[symbol] else 0
        result.update(compatible_buffers=BUCKET(farmers+chefs),fruit_basket='present' if item('fruit_basket') else 'absent',fruit_engine='both' if farmers+chefs and consumers else 'buffer' if farmers+chefs else 'consumer' if consumers else 'none')
        if 'farmerlikes' in GROUPS[symbol]:result['farmer']=BUCKET(farmers)
        if 'food' in GROUPS[symbol]:result['chef']=BUCKET(chefs)
        if 'fruitlikes' in GROUPS[symbol]:result['mrs_fruit']=BUCKET(consumers)
    if symbol in ('farmer','chef','mrs_fruit'):
        target_group={'farmer':'farmerlikes','chef':'food','mrs_fruit':'fruitlikes'}[symbol]
        result.update(compatible_targets=BUCKET(group(target_group)),compatible_fruit=BUCKET(sum(n for s,n in counts.items() if s in FRUIT and target_group in GROUPS[s])))
    return result

class Audit(selection.SymbolSelection):
    def __init__(self):
        super().__init__();self.cells=defaultdict(Counter);self.games=defaultdict(set);self.chosen_games=defaultdict(set);self.alternatives=defaultdict(Counter);self.current_seed=None
    def observe(self,obs,action):
        super().observe(obs,action)
        if obs['decision_context']['offer_kind']!='symbols':return
        legal=[a for a in obs['actions'] if a in ('skip','reroll') or a.startswith('pick:')]
        if len(legal)<=1 or action not in legal:return
        cards=[c for c in obs['cards'] if c['selectable']]
        picked=next((c['type'] for c in cards if action==f"pick:{c['slot']}"),None)
        stage='boss' if obs['boss']['active'] else 'rent_0_4' if obs['rent_paid']<=4 else 'rent_5_8' if obs['rent_paid']<=8 else 'rent_9_plus'
        outcome='picked' if picked else action
        for symbol in {c['type'] for c in cards}&FOCUS:
            for axis,bucket in conditions(symbol,obs).items():
                for period in ('all',stage):
                    key=(symbol,axis,bucket,period);row=self.cells[key];row['offered']+=1
                    result='picked' if picked==symbol else 'other_picked' if picked else outcome
                    row[result]+=1;self.games[key].add(self.current_seed)
                    if picked==symbol:self.chosen_games[key].add(self.current_seed)
                    elif picked:self.alternatives[key][picked]+=1
    def report(self):
        report=super().report();rows=[]
        for key,count in sorted(self.cells.items()):
            row=dict(zip(('symbol','axis','bucket','stage'),key));row.update({k:count[k] for k in ('offered','picked','other_picked','skip','reroll')})
            assert row['offered']==sum(row[k] for k in ('picked','other_picked','skip','reroll'))
            row.update(pick_rate=count['picked']/count['offered'],games=len(self.games[key]),picked_games=len(self.chosen_games[key]),alternatives=self.alternatives[key].most_common(5));rows.append(row)
        report['conditional_rows']=rows
        return report

class ContextActor(selection.SelectionActor):
    def _step(self,action):
        if isinstance(self.selection_audit,Audit):self.selection_audit.current_seed=self.game_seed
        return super()._step(action)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--episodes',type=int,default=500);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    blob=torch.load(args.checkpoint,map_location='cpu',weights_only=True);config=dict(blob['config'],eval_episodes_per_floor=args.episodes,eval_floors=[20],eval_batch_size=8,state_curriculum=None)
    torch.set_num_threads(2);e=StateEncoder();model=PolicyValueNet(e,config['model']).to('cuda');model.load_state_dict(blob['model'])
    selection.SymbolSelection=Audit;selection.SelectionActor=ContextActor
    def progress(floor,done,total):
        atomic_json(args.output/'progress.json',dict(state='evaluating',update=blob['update'],done=done,total=total));print(f'{done}/{total}',flush=True)
    result=evaluate(model,e,config,'cuda',progress)
    report=dict(update=blob['update'],checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),notes=['Greedy F20 normal starts using the existing development seed set','Inventory partners counted before choosing; not actual board adjacency','Fine-print-disabled provider effects excluded; target counts describe inventory','Conditional exposures are correlated within a game; distinct game counts are included','Observed association only, not a causal evaluation of archetype strength'],evaluation=result)
    atomic_json(args.output/'selection.json',report);atomic_json(args.output/'progress.json',dict(state='completed',update=blob['update'],done=args.episodes,total=args.episodes))
    print(json.dumps(dict(update=blob['update'],wins=result[0]['wins'],episodes=args.episodes)),flush=True)

if __name__=='__main__':main()
