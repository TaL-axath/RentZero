"""Rebuild a standalone Chinese report after the tactical studies finish."""
import json, html, sys, hashlib, pickle
from pathlib import Path
from collections import Counter
from statistics import mean,stdev
from itertools import groupby

root=Path(sys.argv[1] if len(sys.argv)>1 else 'runs/tactical-10200-v1')
def load(path):return json.loads((root/path).read_text(encoding='utf8'))
def pc(v):return f'{100*v:.1f}%'
def diff(v):return f'{100*v:+.2f}'
def ci(v,h):return f'{v*100:+.2f} [{(v-h)*100:+.2f}, {(v+h)*100:+.2f}]'
def col(v,maxval=1):return f'<td class="m" style="--w:{100*v/maxval:.3f}%">{pc(v)}</td>'
def row(*cells):return '<tr>'+''.join(x if str(x).startswith('<td') else '<td>'+html.escape(str(x))+'</td>' for x in cells)+'</tr>'
def table(names,body):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in names.split())+'</tr></thead><tbody>'+body+'</tbody></table></div>'
def read_all():
    for key,count,total in [('rent1','states','total'),('saving','games','total'),('cash-covered','games','total'),('matches','games','total')]:
        s=load(key+'/progress.json')
        if s[count]!=s[total]:raise RuntimeError('Incomplete '+key)
    return load('saving/records.json'),load('cash-covered/summary.json'),load('matches/summary.json')
rows,final,m=read_all()
n=m['games'];gold=load('collection.json');prog=load('rent1/progress.json')
plan=load('matches/plan.json')
assert all(hashlib.sha256((root/'experts'/f'{k}.pt').read_bytes()).hexdigest()==h for k,h in plan['experts'].items())
assert len({r['ep'] for r in rows})==len(rows)
assert all(r['reserve']['rent1']==r['search']['rent1'] for r in rows)
assert all(r['reserve']['post_token']==r['reserve']['rent1'] for r in rows)
assert len(set(map(tuple,load('cash-covered/plan.json')['states'])))==final['all']['games']
raw=Counter()
for path in root.glob('bank-*.json'):raw.update(json.loads(path.read_text())['seen'])
assert load('features.json')['unmatched']==0
match_rows=[x for path in (root/'matches').glob('match-*.json') for x in json.loads(path.read_text())]
match_seeds=[x['seed'] for x in match_rows]
offers=[x for r in match_rows for x in r['rolls'] if x['ok'] and x['token']==1 and x['needs'] and not x['offered']]
post=[x for x in offers if x['source']=='post_rent' and 6<=x['paid']<=11]
normal=[x for x in offers if x['source']=='normal' and not x['forced'] and 5<=x['paid']<=10]
def opportunity(data):
    return dict(n=len(data),spent=sum(x['rolls'] for x in data),available=sum(x['ok'] for x in data))
matched_offers={name:opportunity(xs) for name,xs in [('普通选牌',normal),('交租后',post),
    ('普通选牌 · 下次不补发',[x for x in normal if x['paid']%2]),
    ('交租后 · 本次不补发',[x for x in post if not x['paid']%2])]}
print('single-token opportunities',matched_offers)
last_spend=Counter()
for game in match_rows:
    for i,o in enumerate(game['rolls']):
        if o['source']!='post_rent' or o['paid'] not in (6,8,10) or not o['needs'] or o['offered']:continue
        prev=[r for r in game['rolls'][:i] if r['paid']==o['paid']-1 and r['rolls']]
        if o['ok']:label='仍有代币'
        elif not prev:label='没有观察到上一租期的重掷'
        elif prev[-1]['source']=='normal' and not prev[-1]['forced']:
            label='上期普通选牌时花完，现金已够交租' if prev[-1]['can_pay'] else '上期普通选牌时花完，现金尚不足'
        elif prev[-1]['source']=='post_rent':label='上次交租的特殊选牌已花完'
        else:label='其他时点，如连续重掷或特殊效果'
        last_spend[label]+=1
bank_seeds=[x['seed'] for path in root.glob('bank-*.json') for x in json.loads(path.read_text())['episodes']]
assert len(set(match_seeds))==n and not set(match_seeds).intersection(bank_seeds)
changes=Counter()
for path in (root/'matches').glob('match-*.json'):
    for x in json.loads(path.read_text()):
        for mode,paid,size,old,new in x['actions']:
            if mode=='remove':
                changes['初次移除' if old=='spin' else '取消移除' if new=='spin' else '更换目标']+=1
                if size<=20 and old=='spin':changes['库存不超过 20 时新增移除']+=1
            else:changes['放弃重掷' if old=='reroll' else '新增重掷']+=1
assert sum(changes[k] for k in ('放弃重掷','新增重掷'))==m['roll']['moves']
assert sum(changes[k] for k in ('初次移除','取消移除','更换目标'))==m['remove']['moves']
T=[]
T.append(f'<header><small>RENTZERO　 /　 F20　 /　 2026.12.15</small><h1>最后一枚重掷，要留到交租后吗？</h1><p>以 u10200 为固定策略，分别观察核心符号获取、交租和终局结果。所有专项替换仅用于离线实验。</p></header>')
T.append('<div class="kpis">'+''.join(f'<div><b>{v:,}</b><span>{s}</span></div>' for v,s in [(gold['states'],'采集局面'),(prog['new_paths'],'短期分支'),(load('saving/progress.json')['paths'],'跨租期分支'),(load('cash-covered/progress.json')['paths'],'终局分支'),(n,'独立开局种子')])+'</div>')
T.append('<section><h2>01　从头开局的实际通关率</h2><p>同一组新种子分别运行原策略、只接入移除专家和只接入重掷专家。首次决策分歧前共享同一局，分歧后独立续玩。翻胜与翻负都相对原策略。</p>')
b=''
for k,title in [('original','原策略'),('remove','只改移除'),('roll','只改重掷')]:
    a=m[k];b+=row(title,f"{a['wins']} / {n}",col(a['wins']/n),pc(a['entered']/n),a['changed_games'],a['moves'],f"{a['gain']} / {a['loss']}",ci(a['pp']/100,a['half95_pp']/100) if k!='original' else '基准')
T.append(table('版本 胜局 通关率 进入房东战 有改动的局数 改动次数 翻胜/翻负 差值及95%区间',b))
T.append('<p>'+'，'.join(f'{k} {changes[k]} 次' for k in ['取消移除','更换目标','库存不超过 20 时新增移除','新增重掷','放弃重掷'])+'。这些数字按各自分支实际遇到的局面统计。</p></section>')
T.append('<section><h2>02　保留代币的收益与代价</h2><p>400 个局面来自 400 局不同游戏。已交租 5–10 次，普通选牌只剩一枚重掷。库存至少有 2 个符号能被尚未拿到的地质学家或潜水员消化，当前候选没有对应核心。同一局优先抽取模型想重掷的时点。每种做法续玩 6 组新随机未来。</p>')
arms=[('now','立刻花掉'),('decline','仅这次不花'),('reserve','留到交租后再判断'),('search','留到交租后主动找核心')]
def outcomes(rr):
    b=''
    for arm,title in arms:
        def rate(metric):return mean(x[arm][metric] for x in rr)
        b+=row(title,col(rate('rent1')),col(rate('rent2')),pc(rate('post_token')),pc(rate('post_roll')),col(rate('offer'),.25),col(rate('taken'),.25))
    return table('方案 交过本期 连过两期 特殊抽可重掷 实际重掷 遇到核心 拿到核心',b)
T.append(outcomes(rows))
T.append('<p>“留到交租后”只保留最后一枚，期间额外拿到的代币仍可用。“主动找核心”在特殊抽未见目标时强制重掷一次，已见目标则不重掷。是否拿牌仍由模型决定。遇到与拿到核心覆盖两个租期内所有选牌。特殊抽相关两列均以全部分支为分母。</p>')
for covered in [True,False]:
    group=[x for x in rows if (x['coins']>=x['rent'])==covered]
    T.append('<details><summary>'+('已有足够金币' if covered else '当前金币仍有缺口')+f' · {len(group)} 局</summary>'+outcomes(group)+'</details>')
T.append('<p>正常三选一且没有其他强制效果时，交租第 1–5 次后保底 3 个非普通，第 6–8 次后保底 1 个稀有，第 9 次后 2 个，第 10 次起 3 个。重掷复制强制稀有度列表。F20 奇数次交租从第 3 次开始另发一枚重掷，仍有其他道具和条款影响。</p></section>')
T.append('<section><h2>03　钱已经够了，追核心能赢得更多吗？</h2><p>从上面的 400 局中选出当前现金已覆盖租金的 108 局，每局使用另一组 8 个未来种子，直接打到真正终局。核心获取仍只统计最初两个租期。差值按保留减立刻使用计算，单位为百分点。</p>')
b=''
for key,title in [('all','现金足够'),('model_spends','其中原模型想花'),('no_refill','其中下次交租不发代币')]:
    data=final[key];s=data['won'];c=data['taken']
    b+=row(title,data['games'],pc(c['now']),pc(c['reserve']),col(s['now']),col(s['reserve']),ci(s['delta'],s['half95']))
T.append(table('群体 局面数 立刻花·拿核心 保留·拿核心 立刻花·通关 保留·通关 通关差值及95%区间',b))
T.append('<p>这组终局对照测的是保留到特殊选牌后由模型自由决定，没有强制追牌。子组可能重叠。区间按来源对局聚类近似计算，同一局的 8 次续玩不当作 8 个独立局面。</p></section>')
T.append('<section><h2>04　模型平时怎样用重掷</h2><p>来自第 01 节原策略的自然访问记录。普通选牌限定已付 5–10 次租、没有强制保底且只剩 1 枚代币。交租后限定第 6–11 次交租的首次符号选择，代币数不限。两组库存、经济和抽取条件不同。</p>')
b=''
for k,t in [('normal','普通机会'),('normal_need','普通 · 缺核心'),('normal_secure','普通 · 缺核心且钱够'),('normal_short','普通 · 缺核心且钱不够'),('post','交租后'),('post_need','交租后 · 缺核心'),('post_no_refill','交租后 · 本次不补代币'),('post_refill','交租后 · 本次补代币')]:
    a=m['original_offers'][k];b+=row(t,a['n'],a['available'],a['spent'],col(a['spent']/a['available']) if a['available'] else '—')
T.append(table('情境 访问次数 可重掷次数 重掷次数 可用时使用率',b))
T.append('<h3>两种场合都仅剩一枚代币、库存缺核心且本次没出</h3>')
T.append(table('情境 可重掷次数 重掷次数 使用率',''.join(row(title,x['n'],x['spent'],col(x['spent']/x['n']) if x['n'] else '—') for title,x in matched_offers.items())))
T.append('<h3>没代币的时候，最后一次重掷用在哪里？</h3><p>限定第 6、8、10 次交租后，系统本次不补代币、库存缺核心且候选中没有目标。按上一租期最后一次实际重掷回溯。此表只包括已经成功交租的局面，不能推出提前花掉的因果效果。</p>')
T.append(table('到达特殊选牌时的情况 次数 占比',''.join(row(k,v,col(v/last_spend.total())) for k,v in last_spend.most_common())))
T.append('<p>缺核心采用和分叉实验一致的库存定义。这是一个用于拆分统计的近似条件。例如两颗珍珠同时满足两种核心的筛选标准，不一定值得强追。次数按访问统计，同一局可多次入表。</p></section>')
T.append('<section><h2>05　专项网络学到了什么</h2><p>主网络保持冻结。每个专项训练 3 个不同初始化、各 60,243 参数的小网络，输入来自做决定前的库存、经济特征与主网络表示。表中为从未用于训练或选轮次的对局。误差降幅相对始终预测两种动作等价的基线计算，负数代表变差。</p>')
b=''
for key,title in [('remove','移除'),('roll','重掷'),('reserve','跨期保留')]:
    x=load(f'experts/{key}.json');nset=x['n']
    b+=row(title,nset['train'],nset['valid'],nset['test'],*[pc(1-u/v) for u,v in zip(x['mse'],x['zero_mse'])])
T.append(table('任务 训练局面 验证局面 测试局面 下次交租 经济效用或两期存活 后续估值',b))
T.append('<p>移除对照为旋转与最多两个目标，重掷对照为当前最好的非重掷动作与重掷。两者以交租为界，现金覆盖达到 100% 得 0.9 分，达到 150% 封顶。房东战不纳入这两类训练。跨期保留另用连续交租两次的标签，未接入开局对照。</p><p>离线开局对照按交租、经济和冻结主网后续估值的 25%、25%、50% 加权差值，预测优势超过 0.01 才改动。后续估值是模型预测，不能视为真实胜率。所有分支共享起始随机种子，操作改变后随机数消耗会分化。样本量、筛选偏差和后续冻结策略限制了结论的适用范围。</p></section>')
css="""
:root{font-family:'Microsoft YaHei UI','PingFang SC',system-ui,sans-serif;color:#182e38;background:#f1f5f5;font-variant-numeric:tabular-nums}
body{max-width:1160px;margin:32px auto;padding:0 18px 56px}header{padding:30px 36px;background:#123745;color:#fff;border-radius:18px}
h1{font-size:clamp(23px,3vw,34px);margin:12px 0}small{color:#9ae5cd;letter-spacing:2px}header p{color:#c5e2e5;margin:0}
h2{font-size:21px;margin:0 0 13px}p,summary{font-size:14px;line-height:1.9;color:#4d626c}summary{cursor:pointer;color:#006b63}
section,.kpis{background:#fff;border-radius:16px;margin-top:18px;padding:24px 28px;border:1px solid #dbe6e9}
.kpis{display:flex;justify-content:space-between;flex-wrap:wrap;gap:20px}b,span{display:block}b{font-size:24px;color:#09645e}span{font-size:13px;color:#607987}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px}th,td{white-space:nowrap;text-align:right;padding:12px 10px;border-bottom:1px solid #e6eeef}
th{background:#eff5f5;font-size:12px;color:#47616d}td:first-child,th:first-child{text-align:left;font-weight:600}
td.m{background:linear-gradient(90deg,#c2ebde var(--w),transparent var(--w)) no-repeat left center / 100% 65%}details{margin:10px 0}
@media(max-width:640px){body{margin:10px auto;padding:0 8px}header,section,.kpis{padding:19px 15px}}
"""
(root/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RentZero · F20 专项研究</title><style>'+css+'</style><body>'+''.join(T)+'</body></html>',encoding='utf8')
print(root/'index.html',dict(changes))
