"""Supplement the main tactical report without overwriting the first experiment."""
from pathlib import Path
from collections import Counter
import json,html
p=Path('runs/tactical-10200-v1')
def load(f):return json.loads((p/f).read_text(encoding='utf8'))
a=load('removal-ablation/summary.json');s=load('pressure/summary.json');r=load('removal-ablation/replay.json')
g=[row for path in sorted((p/'removal-ablation').glob('games-*.json')) for row in json.loads(path.read_text())]
orig={row['seed']:row for path in (p/'matches').glob('match-*.json') for row in json.loads(path.read_text())}
assert set(orig)=={x['seed'] for x in g} and len(g)==a['games']==384
win_differences=[sum(x['stats'][k]['won']!=orig[x['seed']]['stats'][old]['won'] for x in g) for k,old in [('original','original'),('combined','remove')]]
assert not r['unmatched'] and sum(a['original']['just_added'].values())==len(r['found'])
assert s['regular']['n']==s['pressure']['n']==s['screen']['sample']==202
assert all(t['removed_coins']>=0 for t in r['found'])
def table(labels,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in labels.split())+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(c))+'</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table></div>'
base=(p/'index.html').read_text(encoding='utf8').split('<body>')[0].replace('F20 专项研究','移除与压力测试')
doc=[base+'<body><header><small>RENTZERO　 /　 F20　 /　 u10200</small><h1>什么时候该删，应该删谁？</h1><p>本机移除专项复测 · 384 个新开局种子与 202 个经济压力对照局面</p></header>']
doc.append('<section><h2>01　单独启用时机或目标调整</h2><p>原策略冻结。每个种子跑五种策略，首次改动前共享同一条路径。时机组仅接受旋转与移除之间的切换，目标组仅接受移除对象变化。金币组只用专项网络预测的封顶现金效用差，仍保留超过 0.01 的改动门槛。没有更改 PPO 奖励。</p>')
arms={'original':'原版','timing':'只改时机','target':'只改目标','combined':'时机和目标都改','cash':'只看金币效用'}
doc.append(table('策略 胜局 通关率 进入房东战 第9租死亡 改动次数 翻胜/翻负 相对原版·百分点',[
    [name,z['wins'],f"{z['wins']/384:.2%}",z['entered'],z['death']['9'],z['edits'],f"{z['gain']} / {z['loss']}",
     f"{z['pp']:+.2f} ± {z['half95']:.2f}" if k!='original' else '基准'] for k,name in arms.items() for z in [a[k]]]))
doc.append(f"<p>区间为按种子配对的近似 95% 区间。共享种子无法保证动作分歧后仍抽到相同结果。与上次三组实验相比，本次原版有 {win_differences[0]} 局胜负不同，联合组有 {win_differences[1]} 局不同。这里全部使用本批对照，跨批差异原因尚未确认。</p>")
doc.append(table('策略 总移除数 不足20 恰好20 超过20 新增移除决策 改为旋转 换目标',[[nm,z['total'],*[z['sizes'].get(b,0) for b in ('under','full','over')],*[z['decision'].get(k,0) for k in ('extra','defer','target')]] for arm,nm in arms.items() for z in [a[arm]]]))
doc.append('<p>改为旋转表示该时点没有使用移除。后续仍然可以移除，相同对象可能被连续保留多次。每局可改动多个时点，单项的胜负变化不能简单相加。</p></section>')
doc.append('<section><h2>02　从富余局面演练交租压力</h2><p>在 1,724 个房东战前的移除局面中，1,513 个局面的所有原始分支都交租成功。600 个局面全部分支的现金覆盖率都至少为 150%，触及效用上限。取其中现金已经够交租的局面，每局最多保留一条。</p>')
doc.append(f"<p>固定构筑、剩余转数与物品。用旧的 6 条旋转分支估计交租后现金中位数，从初始现金中扣除这个数，最低保留 1 金币。然后用 12 组新的未来种子分别测试原始和调整后的状态，合计 {s['actual_paths']:,} 条分支。模型能观察到新现金余额。</p>")
doc.append(table('条件 现金中位数 全分支交租成功 全分支金币封顶 交租率有差异 金币效用差超过0.01',[[title,z['cash'],z['all_pass'],z['capped'],z['distinct'],z['cash_signal']] for k,title in [('regular','原始'),('pressure','调低现金')] for z in [s[k]]]))
z=s['pressure']
doc.append(f"<p>把 12 次试跑拆成两组，比较原模型首选移除对象与直接旋转。在两组都能分出高低的 {z['informative']} 个局面中，{z['agree']} 个方向一致，另 {z['informative']-z['agree']} 个方向相反。压力演练增加了可观察的差异，少量试跑还不能稳定地判定最优动作。不能用调低现金后的标签替换原始局面的标签。</p></section>")
rows=r['found']
direct=[x for x in rows if not x['between']]
sus=[x for x in direct if x['skip_coins'] is not None and x['token_cost']>0 and x['picked_coins']==x['removed_coins']==0]
print('immediate',len(direct),'suspect',Counter(x['symbol'] for x in sus),'free',sum(x['token_cost']==0 for x in rows),'unsuitable',sum(x['skip_coins'] is None for x in rows))
names=dict(jellyfish='水母',coin='硬币',d3='三面骰',archaeologist='地质学家',cultist='邪教徒',chicken='鸡',coal='煤炭',owl='猫头鹰',milk='牛奶',turtle='乌龟',item_capsule='物品胶囊',sand_dollar='沙钱',pear='梨',mine='矿场',urn='骨灰瓮',spades='黑桃',shiny_pebble='闪亮鹅卵石',pinata='皮纳塔',bar_of_soap='肥皂')
doc.append(f'<section><h2>03　原策略拿完就删的 {len(rows)} 个实例</h2><p>核对新加入的库存实例，追踪至下一次旋转或新的符号选择。以下全部成功回放。其中 {len(direct)} 次在下一个可控决策立即移除，{len(sus)} 次同时满足允许跳过、拿取与移除本身均没有即时金币、净消耗移除代币。这里只核对动作自身的金币和代币，其他触发、消耗与长期效果未计入。</p>')
doc.append(table('符号 已交租 库存 选取概率 移除概率 净耗代币 拿取金币 移除金币 跳过金币 间隔操作数 对局种子',[
    [names.get(x['symbol'],x['symbol']),x['paid'],x['removed_at_size'],f"{x['pick_prob']:.1%}",f"{x['remove_prob']:.1%}",x['token_cost'],x['picked_coins'],x['removed_coins'],x['skip_coins'] if x['skip_coins'] is not None else '不可跳过',len(x['between']),x['seed']] for x in rows]))
doc.append('<p>移除概率列为该实例的联合动作概率。实际选择先比较是否移除，再比较目标。跳过列来自选择符号时的单步分支。移除列不包含之后强制旋转或交租的现金变化。</p></section><p><a href="index.html">返回首轮专项报告</a></p></body></html>')
(p/'removal.html').write_text(''.join(doc),encoding='utf8')
