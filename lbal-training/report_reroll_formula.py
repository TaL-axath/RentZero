"""Summarize the frozen F20 reroll experiment and export the two small parameter files."""
from pathlib import Path
import json
import reroll_formula as R
from check_reroll_formula import ROOT,read,sha,math_checks,verify

NAMES=dict(original='原模型',hand='手写规则',formula='独立判断时机',adjusted='结合原重掷分数')
FIELDS=['主模型重掷相对分数','本次跳过相对拿牌的分数','本次交租失败概率','可用次数增加','下次补发带来的可用次数',
        '当前非普通及以上槽位占比期望','当前稀有及以上槽位占比期望','当前命中缺失组件的概率','保留给下期稀有槽的价值，取负','保留后额外命中组件的概率，取负']
def report():
    math_checks()
    d=ROOT/'eval-u11000'
    verify(d)
    history=read(ROOT/'fit.json')
    summary=read(d/'summary.json')
    plan=read(d/'plan.json')
    params={k:v['params'] for k,v in history['models'].items()}
    for k,model in params.items():
        path=ROOT/(k+'.json')
        path.write_text(json.dumps(dict(model,source_policy=history['checkpoint'],formula_sha256=history['formula']),
                                   indent=2,ensure_ascii=False),encoding='utf8')
        assert R.score(read(path),[1.]*len(R.FIELDS))==R.score(model,[1.]*len(R.FIELDS))
    rows=[r for r in read(ROOT/'data.json')['rows'] if r['ep']%6==0]
    lines=['# F20 重掷时机的参数实验','',
      f"每组使用相同的 {summary['n']} 个新种子，从正常开局打到终局。冻结 u11000，主网络决定拿哪张牌、是否跳过以及其他动作。四组都使用原模型的移除策略。分歧前共享轨迹，分歧后各自续玩。相同种子不能保证不同动作产生相同的后续选项。",'',
      '## 完整对局','',
      '| 策略 | 胜局 | 通关率 | 比原模型多赢 / 多输 | 胜率差与近似 95% 区间，百分点 | 局均重掷 | 其中有稀有及以上保底 | 局均剩余代币 |',
      '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for k,title in NAMES.items():
        r=summary[k];a=r['vs_original'];m=a['pp'];err=a['half95_pp']
        change=f"{m:+.1f} [{m-err:+.1f}, {m+err:+.1f}]" if k!='original' else '—'
        paired=f"{a['gain']} / {a['loss']}" if k!='original' else '—'
        lines.append(f"| {title} | {r['wins']} | {r['rate']:.2%} | {paired} | {change} | {r['rolls_per_game']:.2f} | {r['rare_share']:.1%} | {r['left_per_game']:.2f} |")
    lines+=['','保底包含交租、胶囊和其他效果产生的稀有或更高固定槽。置信区间按每个种子的胜负差计算。手写规则沿用上一轮的完整实现。两版新公式只接管房东战前、有跳过选项的普通符号选择和保底选择。强制选择及指定组抽取沿用原模型。手写规则和新公式在这些特殊场景也有差异。','',
      '## 同一批历史局面上的选择','',
      '下表统计从相同局面立即重掷的次数，避免不同策略走到的局面不同而影响行为比较。旧样本按是否花代币、所处阶段分层采集，频率不能直接当作正常开局的使用率。','',
      '| 测试子集 | 局面数 | 原 u10200 | 独立判断时机 | 结合原重掷分数 |',
      '| --- | ---: | ---: | ---: | ---: |']
    for label,group in [('所有保留测试局面',rows),
                        ('普通选择且只剩一枚',[r for r in rows if r['stock']==1 and r['band']=='ordinary']),
                        ('交租后首次选择',[r for r in rows if r['band']=='special']),
                        ('至少两枚',[r for r in rows if r['stock']>1])]:
        spend=[sum(r['base'] for r in group)]+[sum(R.score(params[k],r['x'])>0 for r in group) for k in ('formula','adjusted')]
        lines.append(f"| {label} | {len(group)} | "+' | '.join(f"{s} ({s/len(group):.1%})" for s in spend)+' |')
    def without_reserve(m):
        j=R.FIELDS.index('reserve_target')
        return sum(R.score(m,r['x'])<=0<R.score(m,r['x'])-r['x'][j]*m['weights'][j] for r in rows)
    changes=[without_reserve(params[k]) for k in ('formula','adjusted')]
    lines+=['',f"仅把“多留一次重掷带来的额外命中率”这一项设为零，保持其余参数和输入不动。在 {len(rows)} 个测试局面里，独立版有 {changes[0]} 次从保留改为重掷，结合版有 {changes[1]} 次。这反映该特征对决策的影响，无法据此推算收益。",'',
      '## 参数和限制','',
      '得分为截距加各项特征乘以对应权重。得分大于零就重掷，否则执行主模型最优的非重掷动作。两版都使用主模型的跳过与拿牌分差以及交租预测。独立版将原重掷分数的系数固定为零。','',
      '| 特征 | 独立判断时机 | 结合原重掷分数 |','| --- | ---: | ---: |']
    for i,title in enumerate(['截距',*FIELDS]):
        weights=[params[k]['bias'] if i==0 else params[k]['weights'][i-1] for k in ('formula','adjusted')]
        lines.append(f"| {title} | {weights[0]:.6f} | {weights[1]:.6f} |")
    lines+=['',
      '稀有或非常稀有的缺失组件按现有消耗、成长及增益关系筛选，需要场上至少两个配合对象。不同组件等权，候选抽取使用当前符号池与稀有度分布。留到下次交租的价值估计使用当前库存、默认幸运值和固定补发量，不预知新物品或下一次胶囊。','',
      '设免费选项的命中率为 f，后续单次重掷命中率为 p，含补发在内可用次数为 b。多存一枚的额外命中率按 (1−f) × (1−p)^(b−1) × p 估算，再乘本期交租成功率。默认能在这个窗口连续使用其余代币。','',
      '历史样本来自冻结的 u10200。每个局面用六组未来分别模拟立即重掷和当前不重掷，随后沿用主模型。交租失败记零，成功用下一交租节点的主模型通关估值。按原游戏分割，训练、验证、测试分别为 382、96、95 局。以每局等权的非负岭回归拟合成对估值差，截距自由，按验证集误差选正则强度。权重符号受预设方向约束，零系数不能证明某条机制没有价值。','',
      '## 复现与文件','',
      '在 lbal-training 目录运行下列命令。需要本机已有的局面库、分支记录及两个冻结权重。','',
      '~~~powershell','python reroll_data.py','python fit_reroll_formula.py',
      f"python match_reroll_formula.py --workers 4 --batch {plan['batch']} --batches {summary['n']//plan['batch']}",
      'python report_reroll_formula.py','~~~','',
      '[独立版参数](formula.json) · [结合版参数](adjusted.json) · [拟合和验证指标](fit.json) · [完整局汇总](eval-u11000/summary.json) · [评测种子和权重摘要](eval-u11000/plan.json)']
    (ROOT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

if __name__=='__main__':report()
