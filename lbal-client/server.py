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


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8876);args=parser.parse_args()
    checkpoint=HERE/'model/best.pt';manifest=json.loads((HERE/'model/manifest.json').read_text(encoding='utf8'))
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest!=manifest['sha256']:raise RuntimeError('Frozen checkpoint checksum mismatch')
    torch.set_num_threads(2);blob=torch.load(checkpoint,map_location='cpu',weights_only=True);encoder=StateEncoder()
    assert blob['schema_sha256']==encoder.fingerprint
    encoder.relation_features=bool(blob['config']['model'].get('relation_dim'))
    encoder.economic_features=bool(blob['config']['model'].get('economic_dim'))
    encoder.array_only=True;encoder.direct_arrays=True
    model=PolicyValueNet(encoder,blob['config']['model']).eval();model.load_state_dict(blob['model'])
    metadata=dict(update=blob['update'],sha256=digest,schema_sha256=encoder.fingerprint,model_config=blob['config']['model'],policy='fixed',device='cpu')
    class Handler(BaseHTTPRequestHandler):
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
                started=time.perf_counter();state=compact(encoder,o)
                with torch.inference_mode():probs=model(tensor_batch(encoder,[state],'cpu'))['logits'][0].softmax(-1).tolist()
                result=[dict(action=a,label=action_label(a,o,s['names']),probability=p,percent=f'{100*p:.1f}%') for a,p in zip(state['action_labels'],probs)]
                result.sort(key=lambda r:r['probability'],reverse=True)
                self.reply(dict(metadata,status='ready',phase=o['phase'],actions=result,unsupported_cards=[c['slot'] for c in o['cards'] if c.get('blocked_reason')=='extra_operation_not_supported'],latency_ms=round(1000*(time.perf_counter()-started),1)))
            except (ValueError,KeyError,TypeError) as error:self.reply(dict(metadata,status='unsupported',error=str(error),actions=[]))
            except Exception:
                traceback.print_exc();self.reply(dict(metadata,status='error',error='状态处理失败，请查看服务日志',actions=[]),500)
    print(json.dumps(metadata),flush=True);HTTPServer(('127.0.0.1',args.port),Handler).serve_forever()


if __name__=='__main__':main()
