"""Read-only localhost training dashboard; JSONL is the source of truth."""
import argparse
from datetime import datetime,timezone
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import time
from pathlib import Path
from urllib.parse import urlparse,parse_qs

HERE=Path(__file__).resolve().parent

def read_json(path,default):
    try:return json.loads(path.read_text(encoding='utf8'))
    except (FileNotFoundError,json.JSONDecodeError,PermissionError):return default

def run_data(root,name):
    path=(root/name).resolve()
    if path.parent!=root.resolve() or not path.is_dir():raise ValueError('Unknown run')
    status=read_json(path/'status.json',{});config=read_json(path/'config.json',{});rows=[]
    try:
        with (path/'metrics.jsonl').open(encoding='utf8') as file:
            for line in file:
                try:rows.append(json.loads(line))
                except json.JSONDecodeError:pass  # concurrently appended final line
    except (FileNotFoundError,PermissionError):pass
    trains=[r for r in rows if r.get('type')=='train'];evals=[r for r in rows if r.get('type')=='eval']
    bg=path/'background'
    parallel=read_json(bg/'progress.json',{})
    expanded=[]
    known={r['update'] for r in evals if r.get('floor')==20}
    for job in sorted(bg.glob('u*/full.json')):
        full=read_json(job,{})
        if not full:continue
        expanded.append({k:v for k,v in full.items() if k not in ('seeds','symbol_selection')})
        if full['update'] not in known:
            core=read_json(job.parent/'core.json',{})
            if core:evals.append(core)
    expanded.sort(key=lambda x:x['update'])
    evals.sort(key=lambda x:x['update'])
    if parallel:
        parallel.update(queued=max(0,len(list(path.glob('eval-u*.pt')))-len(expanded)-int(parallel['state']=='running')),
                        age_seconds=max(0,time.time()-parallel.get('updated',0)))
    heartbeat_age=None
    if status.get('updated_at'):
        heartbeat_age=max(0.,(datetime.now(timezone.utc)-datetime.fromisoformat(status['updated_at'])).total_seconds())
    guard_root=config.get('training_guard',{}).get('root')
    guard=read_json(Path(guard_root)/'state.json',{}) if guard_root else {}
    guard_progress=read_json(Path(guard_root)/'progress.json',{}) if guard_root else {}
    return dict(background=parallel,expanded=expanded,background_best=read_json(bg/'best.json',{}),
                guard=guard,guard_progress=guard_progress,status=status,config=config,train=trains[-2500:],evaluation=evals[-1500:],heartbeat_age_seconds=heartbeat_age,episode_records=sum(r.get('type')=='episode' for r in rows))

def make_handler(root):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            parsed=urlparse(self.path)
            try:
                if parsed.path in ('/','/index.html'):
                    body=(HERE/'dashboard/index.html').read_bytes();mime='text/html; charset=utf-8'
                elif parsed.path=='/api/runs':
                    root.mkdir(exist_ok=True);runs=[]
                    for path in sorted(root.iterdir(),key=lambda p:p.stat().st_mtime,reverse=True):
                        if path.is_dir() and (path/'status.json').exists():runs.append(dict(name=path.name,status=read_json(path/'status.json',{})))
                    body=json.dumps(runs,ensure_ascii=False).encode();mime='application/json; charset=utf-8'
                elif parsed.path=='/api/state':
                    name=parse_qs(parsed.query).get('run',[''])[0]
                    body=json.dumps(run_data(root,name),ensure_ascii=False,allow_nan=False).encode();mime='application/json; charset=utf-8'
                else:self.send_error(404);return
                self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)
            except ValueError:self.send_error(400,'Invalid run')
            except BrokenPipeError:pass
    return Handler

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8772);parser.add_argument('--runs',type=Path,default=HERE/'runs');args=parser.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),make_handler(args.runs.resolve()))
    print(f'Training dashboard: http://127.0.0.1:{args.port}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()

if __name__=='__main__':main()
