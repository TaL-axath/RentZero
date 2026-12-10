"""Export locally recorded decisions for review; never starts SFT or uploads data."""
import argparse,collections,html,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/'runtime/lbal-env'),str(HERE/'runtime/lbal-training')]
from adapter import observation

def export(records,out):
    out.mkdir(parents=True,exist_ok=True)
    rows=[];candidates=[];sessions={};errors=[]
    for path in sorted(records.glob('*.jsonl')):
        for n,line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(),1):
            try:r=json.loads(line)
            except (ValueError,TypeError):
                errors.append(f'{path.name}:{n}: invalid JSON');continue
            sid=r.get('session_id',path.stem)
            sessions.setdefault(sid,{'outcome':'unknown','test':False})
            if r.get('kind')=='session_start':sessions[sid]['test']=r.get('test',False)
            if r.get('kind')=='outcome':sessions[sid]['outcome']=r['outcome']
            if r.get('kind')!='decision':continue
            r['source_file']=path.name;r['source_line']=n
            r['export_eligible']=False
            if r.get('candidate_for_sft') and r.get('identified'):
                try:
                    o=observation(r['snapshot'])
                    if o is not None and r['actual_action'] in o['actions']:
                        r['export_eligible']=True
                        candidates.append(dict(session_id=sid,decision_id=r['decision_id'],observation=o,target_action=r['actual_action'],behavior_policy=r.get('model',{}),advice_visible=r.get('advice_visible'),disagreement=r.get('disagreement'),quality_label=None,review_required=True))
                except Exception as e:errors.append(f'{path.name}:{n}: {type(e).__name__}: {e}')
            rows.append(r)
    for r in candidates:r['episode_outcome']=sessions[r['session_id']]['outcome']
    summary=dict(sessions=len(sessions),decisions=len(rows),disagreements=sum(r.get('disagreement') is True for r in rows),identified=sum(bool(r.get('identified')) for r in rows),candidates=len(candidates),ambiguous=sum(not r.get('identified') for r in rows),errors=errors,automatic_training=False,quality_labels_assigned=False,action_counts=dict(collections.Counter(str(r.get('actual_action','unknown')).split(':')[0] for r in rows)))
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    (out/'candidates.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in candidates),encoding='utf8')
    def esc(s):return html.escape(str(s))
    def label(r,a):return next((v['label'] for v in r.get('model',{}).get('actions',[]) if v['action']==a),a or '无法确定')
    table=[]
    for r in rows:
        probability=r.get('actual_probability');pct='—' if probability is None else f'{100*probability:.1f}%'
        table.append('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in [r['session_id'],r['decision_id'],r['snapshot']['phase'],label(r,r.get('actual_action')),label(r,r.get('model_action')),pct,'分歧' if r.get('disagreement') else '一致' if r.get('disagreement') is False else '未知','是' if r.get('advice_visible') else '否','待人工复核' if r['export_eligible'] else '仅审计',r['identification']])+'</tr>')
    page='''<!doctype html><meta charset="utf-8"><title>RentZero 游玩决策记录</title><style>body{font:15px system-ui;background:#101923;color:#e6edf3;padding:24px}table{border-collapse:collapse;width:100%}th,td{padding:10px;border-bottom:1px solid #344454;text-align:left}th{position:sticky;top:0;background:#243447}p{max-width:1000px;color:#b9c9d8}</style><h1>RentZero 游玩决策记录</h1><p>记录玩家与模型的分歧，不代表玩家一定正确。候选数据仍需人工复核；未自动训练或上传。未出现明确终局的对局结果保留为未知。</p>'''
    page+=f'<p>{summary["sessions"]} 个会话 · {len(rows)} 次决策 · {summary["disagreements"]} 次分歧 · {len(candidates)} 条待复核候选 · {summary["ambiguous"]} 条无法唯一识别</p>'
    page+='<table><thead><tr>'+''.join('<th>'+t+'</th>' for t in ['会话','决策','阶段','玩家选择','模型首选','玩家动作概率','比较','建议可见','用途','识别依据'])+'</tr></thead><tbody>'+''.join(table)+'</tbody></table>'
    (out/'report.html').write_text(page,encoding='utf8')
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--records',type=Path,default=HERE/'records');p.add_argument('--out',type=Path,default=HERE/'decision-report');a=p.parse_args();print(json.dumps(export(a.records,a.out),ensure_ascii=False,indent=2))
