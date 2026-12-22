"""Loopback-only, read-only inference service using one explicit frozen model."""
import argparse,hashlib,json,sys,time,traceback
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'runtime/lbal-training'))
sys.path.insert(0,str(HERE/'runtime/lbal-env'))
import torch
from training_model import StateEncoder,PolicyValueNet,tensor_batch
from training_workers import compact
from adapter import observation,action_label
from removal_policy import greedy_actions
from frozen_board import controller,propose
from pure_items import DATA
import numpy as np
import psutil


def running_game(exe, pid=None):
    # Only attach to the configured Steam executable. Never stop another process.
    try:
        processes=[psutil.Process(pid)] if pid else psutil.process_iter(['name'])
    except psutil.NoSuchProcess:
        return None
    for process in processes:
        try:
            if not pid and (process.info['name'] or '').casefold()!=exe.name.casefold():
                continue
            if Path(process.exe()).resolve()==exe and process.is_running():
                return process
        except (psutil.NoSuchProcess,psutil.AccessDenied,OSError):
            continue
    return None


def serve_game(server, exe, pid):
    # launch.cmd and isolated tests may start the service before launching the game.
    deadline=time.monotonic()+(0 if pid else 30)
    game=running_game(exe,pid)
    server.timeout=.5
    while True:
        if game is None or not game.is_running():
            game=running_game(exe)
            if game is None and time.monotonic()>=deadline:
                print('Game closed or launch timed out. Exiting RentZero.',flush=True)
                return
        if game is not None:
            deadline=0
        server.handle_request()


@torch.inference_mode()
def advice(model,encoder,net,o,names,estimates=None):
    joint = hasattr(model,'decide')
    if joint:
        # Match the evaluated ensemble. In particular toggles must not change the encoder input.
        actions=[a for a in o['actions'] if not a.startswith('toggle:')]
        if not actions:raise ValueError('当前没有支持的操作')
        o=dict(o,actions=actions)
        if o['phase']=='choose_item':
            ctx=o['decision_context']
            o=dict(o,decision_context=dict(ctx,offer_source='effect'))
    legal=o['actions']
    info={}
    if o['phase']=='board_modify' and net is not None:
        item=o['decision_context']['board_items'][0]
        held=next(((i,it) for i,it in enumerate(o['items']) if it['type']==item and not it['disabled']),None)
        if held is None:raise ValueError('等待棋盘物品状态同步')
        move,gain=propose(net,o)
        info=dict(proposal=move,estimated_gain=gain,deterministic=not item.endswith('_essence'))
        if not info['deterministic']:
            index,it=held
            limit=DATA[item]['values'][0]
            features=np.asarray([item=='oil_can_essence',item=='swapping_device_essence',
                np.arcsinh(gain/5.),max(0,limit-it['saved_value'])/limit,max(0,it.get('destroy_counters',1)-1),
                o['rent_paid']/12,o['spins_left']/10,o['boss']['active']],np.float32)
            o=dict(o,actions=['board_skip',move],essence_proposal=(index,features))
    if info.get('deterministic'):
        preferred=move if gain>0 else 'board_skip'
        probs={preferred:1.0}
    elif joint:
        state=compact(encoder,o)
        ix,_,prob,route=model.decide([state],probabilities=True)[0]
        preferred=state['action_labels'][ix]
        probs=dict(zip(state['action_labels'],prob,strict=True))
        if estimates is not None:
            # The imitation heads were frozen while their backbones changed.
            # Keep the original, unmodified model's forecast as a labelled reference only.
            base=model.models['base']
            b=tensor_batch(encoder,[state],'cpu')
            _,_,after=base(b)
            prediction=base.forecast(after[0,ix].float()).sigmoid()
            estimates.update(win=float(prediction[4]),reference='u11750')
            if o['rent_paid']<12 and not o['boss']['active'] and o.get('rent'):
                estimates['rent']=float(prediction[0])
    else:
        state=compact(encoder,o)
        b=tensor_batch(encoder,[state],'cpu',compact_actions=True)
        out=model(b,compact_attributes=True)
        logits=out['logits']
        if estimates is not None:
            # Value[0] regresses the undiscounted win return, it is not a logit.
            estimates['win']=float(out['values'][0,0].clamp(0,1))
            if o['rent_paid']<12 and not o['boss']['active'] and o.get('rent'):
                estimates['rent']=float(out['rent'][0].sigmoid())
        preferred=state['action_labels'][greedy_actions(model,logits,b).item()]
        probs=dict(zip(state['action_labels'],logits[0].softmax(-1).tolist(),strict=True))
    # Preserve every legal action for the human decision audit. The only two
    # reachable board actions are the proposed target and skipping.
    result=[]
    for a in legal:
        p=probs.get(a,0.)
        result.append(dict(action=a,label=action_label(a,o,names),probability=p,percent=f'{100*p:.1f}%'))
    result.sort(key=lambda r:(r['action']==preferred,r['probability']),reverse=True)
    return result,info


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8876)
    parser.add_argument('--game-pid',type=int)
    args=parser.parse_args()
    exe=Path(json.loads((HERE/'client-config.json').read_text(encoding='utf-8-sig'))['game_exe']).resolve()
    checkpoint=HERE/'model/best.pt';manifest=json.loads((HERE/'model/manifest.json').read_text(encoding='utf8'))
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest!=manifest['sha256']:raise RuntimeError('Frozen checkpoint checksum mismatch')
    torch.set_num_threads(2);blob=torch.load(checkpoint,map_location='cpu',weights_only=True);encoder=StateEncoder()
    if blob['schema_sha256']!=encoder.fingerprint or manifest['update']!=blob['update']:
        raise RuntimeError('Client schema or version mismatch')
    metadata=dict(update=blob['update'],sha256=digest,schema_sha256=encoder.fingerprint,model_config=blob['config']['model'],policy='fixed',device='cpu')
    if 'policies' in blob:
        from v84_joint import Joint
        model=Joint(blob)
        encoder,net=model.encoder,model.board
        metadata.update(edition='V84 · 99,800',format=blob['format'],base_update=blob['base_update'],
                        controls='removal_and_active_use',item_toggles=False)
    else:
        net=controller(blob['config']) if blob['config'].get('board_specialist') else None
        encoder.relation_features=bool(blob['config']['model'].get('relation_dim'))
        encoder.economic_features=bool(blob['config']['model'].get('economic_dim'))
        encoder.array_only=True;encoder.direct_arrays=True
        model=PolicyValueNet(encoder,blob['config']['model']).eval();model.load_state_dict(blob['model'])
    if net is not None:metadata['board_specialist']=blob['config']['board_specialist']
    class Handler(BaseHTTPRequestHandler):
        timeout=4
        def log_message(self,*args):pass
        def reply(self,data,status=200):
            body=json.dumps(data,ensure_ascii=False,allow_nan=False).encode('utf8')
            self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def do_GET(self):
            if self.path=='/health':self.reply(metadata)
            else:self.reply({'error':'Unknown endpoint'},404)
        def do_POST(self):
            if self.path!='/advise':return self.reply({'error':'Unknown endpoint'},404)
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=2_000_000:raise ValueError('Invalid request size')
                s=json.loads(self.rfile.read(size));o=observation(s)
                if o is None:return self.reply(dict(metadata,status='waiting',actions=[]))
                started=time.perf_counter()
                estimates={}
                result,info=advice(model,encoder,net,o,s['names'],estimates)
                self.reply(dict(metadata,status='ready',phase=o['phase'],actions=result,estimates=estimates,board_advice=info,unsupported_cards=[c['slot'] for c in o['cards'] if c.get('blocked_reason')=='extra_operation_not_supported'],latency_ms=round(1000*(time.perf_counter()-started),1)))
            except (ValueError,KeyError,TypeError) as error:self.reply(dict(metadata,status='unsupported',error=str(error),actions=[]))
            except Exception:
                traceback.print_exc();self.reply(dict(metadata,status='error',error='状态处理失败，请查看服务日志',actions=[]),500)
    with HTTPServer(('127.0.0.1',args.port),Handler) as server:
        print(json.dumps(metadata),flush=True)
        serve_game(server,exe,args.game_pid)


if __name__=='__main__':main()
