"""Build an incremental paired evaluation report for the running mixed-start trial."""
import argparse,json,statistics,time,hashlib
from pathlib import Path

def read(p):return json.loads(p.read_text(encoding='utf8'))

def table(run,cfg):
    parent=cfg['experiment']['source_update']
    reference=None;results=[]
    for u in [parent]+cfg['eval_updates']:
        job=run/'background'/f'u{u}'
        if not (job/'full.json').exists():continue
        info=read(job/'full.json')
        assert info['checkpoint_sha256']==hashlib.sha256((run/f'eval-u{u}.pt').read_bytes()).hexdigest()
        assert info['update']==u and info['floor']==20 and info['origin']=='normal' and info['policy']=='greedy'
        episodes=read(job/'episodes.json')
        current={e['seed']:int(e['won']) for e in episodes}
        assert len(current)==len(episodes)==info['episodes']==cfg['background_eval_episodes']
        assert all(e.get('origin')=='normal' and e.get('start_rent_paid')==0 for e in episodes)
        assert sum(current.values())==info['wins'] and set(current)==set(info['seeds'])
        if reference is None:
            assert u==parent and info['checkpoint_sha256']==cfg['parent_sha256']
            reference=current
        assert set(current)==set(reference)
        diffs=[v-reference[k] for k,v in current.items()]
        results.append(dict(update=u,wins=info['wins'],n=len(episodes),delta=100*statistics.mean(diffs),
            half95=196*statistics.stdev(diffs)/len(diffs)**.5,gain=diffs.count(1),loss=diffs.count(-1),
            entry=info['boss_entry_rate'],boss=info['boss_win_rate']))
    return results

def publish(run,cfg):
    parent=cfg['experiment']['source_update']
    rows=table(run,cfg)
    title=f"F20 混合开局实验 · u{parent} 至 u{cfg['updates']}"
    notes=[f'# {title}','',
      f"正常开局 20%，历史对局 30%，高探索 20%，现金充足但回合金低 20%，扣现金压力局 10%。计划训练 {cfg['experiment']['length']} 轮。每 50 轮从正常开局独立评测 1,000 局。",'',
      f"以下只列完整评测，与暂停点 u{parent} 按实际游戏种子逐一比较。多赢指原本输、现在赢，多输反之。区间按逐局胜负差的标准误估算。多轮共用同一批种子，最高分仍需要新种子复核。",'',
      '| 权重 | 胜局 | 通关率 | 多赢 | 多输 | 通关率差与近似 95% 区间，百分点 | 进入房东战 | 房东战胜率 |',
      '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:
        d=r['delta'];err=r['half95'];base=r['update']==parent
        comparison='基准' if base else f"{d:+.1f} [{d-err:+.1f}, {d+err:+.1f}]"
        notes.append(f"| u{r['update']} | {r['wins']}/{r['n']} | {r['wins']/r['n']:.1%} | {r['gain']} | {r['loss']} | {comparison} | {r['entry']:.1%} | {r['boss']:.1%} |")
    if not rows:notes+=['','正在评测暂停点。']
    notes+=['','[课程池统计](starts.json) · [训练配置](config.json) · [训练看板](http://127.0.0.1:8773/?run='+run.name+')']
    for file,text in [('paired.md','\n'.join(notes)+'\n'),('paired.json',json.dumps(rows,indent=2))]:
        tmp=run/(file+'.part')
        tmp.write_text(text,encoding='utf8')
        tmp.replace(run/file)
    print('finished snapshots',[(r['update'],r['wins']) for r in rows],flush=True)
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('--follow',action='store_true')
    a=p.parse_args()
    cfg=read(a.run/'config.json')
    assert cfg['experiment']['name']=='mixed-v1'
    seen=-1
    while True:
        n=len(list((a.run/'background').glob('u*/full.json')))
        if n!=seen:
            rows=publish(a.run,cfg);seen=n
            if rows and rows[-1]['update']==cfg['updates']:break
        if not a.follow:break
        s=read(a.run/'status.json')
        if s['state'] in ('stopped','failed','interrupted','waiting'):break
        if time.time()-max((a.run/'status.json').stat().st_mtime,(a.run/'background/progress.json').stat().st_mtime)>3600:break
        time.sleep(12)

if __name__=='__main__':main()
