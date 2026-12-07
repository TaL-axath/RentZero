# 纯逻辑环境：范围、状态与接口

## 已实现范围

规则依据本机 v1.2.24。151 种有效符号状态包括全部 145 种可抽取符号，以及 empty、dud 和套娃后续形态。目录的其他条目是骰子点数等显示状态或非对局条目，不作为额外可选符号计算。

226 项物品／精华目录中，26 项按已约定训练范围禁止选择，剩余 200 项均有处理逻辑。内部有 203 项处理器：多出的 3 项用于已生成／禁用物品及底层测试，不意味着选择界面开放。幸运值、稀有度修改、所有胶囊、箭头与箭袋、精华永久效果、Popsicle 额外次数均保留。

屏蔽物品仍可能出现在候选中，`selectable=False`，不会补抽好牌替代。策略只能使用 `actions` 中的合法动作。生成效果可以保留范围外物品的已实现被动状态；未实现的主动物品以禁用状态保留库存，均不提供主动使用能力。完整排除列表：

- `adoption_papers`
- `barrel_o_dwarves`
- `blue_suits`
- `booster_pack`
- `coffee`
- `comfy_pillow`
- `comfy_pillow_essence`
- `copycat`
- `copycat_essence`
- `credit_card`
- `credit_card_essence`
- `devils_deal`
- `goldilocks`
- `lunchbox`
- `oil_can`
- `oil_can_essence`
- `piggy_bank`
- `red_suits`
- `swapping_device`
- `swapping_device_essence`
- `swear_jar`
- `symbol_bomb_big`
- `symbol_bomb_quantum`
- `symbol_bomb_small`
- `symbol_bomb_very_big`
- `treasure_map`

量子炸弹普通版本身需要主动使用，因此屏蔽。历史未选符号集合 taken/passed 已维护；量子炸弹精华仍在范围内。没有把所有改变抽牌的物品一并屏蔽。主动关闭／开启物品的功能也不开放。

## 完整对局接口

```python
from pure_env import PureDecisionEnv
env = PureDecisionEnv()
obs = env.reset(seed=42, floor=20, unlocked=True)
obs, reward, terminated, truncated, info = env.step('spin', revision=obs['revision'])
```

`reset` 返回观测字典。`unlocked=True` 开启精华并默认启用房东战；可用 `bossfight=False` 单独关闭房东战，评测时必须记录这些参数。每个实例持有独立随机数发生器和状态；没有共享引擎进程或游戏存档。

`step` 返回 Gymnasium 风格五元组，但未继承 Gymnasium，也没有固定张量空间。奖励只在 `won` 终局为 1，其他步骤为 0。环境自身不设步数截断；运行器的 `--max-actions` 是外部采样上限。

| 动作 | 语义 |
|---|---|
| `spin` | 抽盘并完成一次全逻辑结算 |
| `pick:i` | 选择当前候选槽位 i |
| `skip` | 跳过当前允许跳过的候选 |
| `reroll` | 按当前房东条款扣券并重抽符号候选 |
| `remove:i` | 移除库存索引 i 的符号，执行移除回调及扣券 |
| `pay_rent` | 交租，推进租期及后续选牌／精华／物品事件 |

动作索引仅在当前观测有效。提供过期 revision 或非法动作会抛出 ValueError。强制选择时没有 skip。物品主动使用、启停及显示确认按钮不属于策略动作。房东条款确认自动处理，但保留原游戏的延迟生效顺序。

观测包含：phase、revision、terminal/won、floor、coins、spins、rent、rent_paid、spins_left；resources；符号实例、物品实例；当前 cards/actions；销毁／移除历史、永久效果和房东状态。候选有 type、slot、selectable、blocked_reason。库存实例包含永久加值、倍率、计数器等。观测不暴露未来抽样结果或 RNG 状态。

普通模式交完 12 次租金获胜。房东战模式进入战斗后保留后续租期与条款，房东 HP 清零获胜。付不起租金、金币耗尽进入 game_over；断头台精华达到其特殊终止条件进入 executed。终局没有合法动作。

## 结算内核

```python
from pure_logic import settle
board = ['empty'] * 20  # 5 列 × 4 行，行优先
board[:3] = ['cat', 'milk', 'cat']
result = settle(board)
assert result.income == 21
```

`settle` 返回符号状态、收益、逐格收益、物品状态、资源及事件等；income 不包含转动费。完整对局的 PureRun.spin 才扣除 1 金币并推进租期。`PureRun` 和底层 fixture API 用于构造测试，不应向训练策略提供任意增添符号或指定抽盘的权限。

支持同轮连续生成／变形、旧形态回调、满盘溢出、破坏与移除区分、邻接修正、鸽子拦截、Wildcard/Card Shark、永久增长和屏外库存。抽盘按原游戏五转轴算法实现。箭袋产生两个不同方向的射线，不是简单收益翻倍。

原游戏在一些边界存在重复回调和重复结算：如咖啡收尾与晚加入符号的代币计入。迁移以观察到的收益和持久状态为准，保留这些影响训练的行为。纯环境内部使用自己的 Python RNG；不承诺与原游戏在相同 seed 下走相同轨迹。概率、候选规则与固定随机结果下的逻辑才是对照目标。

## 验证证据与限制

以下为开发工作区曾完成的原生对照验证记录；原生 oracle、游戏文件和大型对照 fixtures 不随本仓库发布。本仓库可运行 check_pure_env.py、check_pure_episodes.py、check_pure_encoding.py 做独立集成检查。开发验证主要包括：

- 5,450 组结算对照：收益、盘面、库存溢出、物品状态、资源及各用例指定的永久状态。
- 84 组抽盘、21 组获取顺序、98 组抽盘前处理、36 组资源消费、80 组加入符号。
- 54 组额外选牌事件，包括相关物品两两组合；20 层规则。
- 65 组房东伤害、24 组战斗边界、2 组战斗租期、31 种可抽取条款生效，以及 4 类局外决策收益。
- 公开动作接口检查与 60 条整局集成轨迹：全部 20 层分别验证普通胜利、房东战胜利和交租失败。胜利使用人工加强的初始库存，不是训练模型。

固定随机结果的对照不会证明 Python 与 Godot 随机数流一致，也不能穷举所有库存组合。覆盖清单区分实现与已测试子集；不能把某个物品出现在 fixture 中等同于其所有交互均已验证。完整审计报告保留在原开发工作区，不是本仓库可重跑的验证结果。

已提供版本化的对象／动作编码和可变长批处理，见 `ENCODING.md`。神经网络、PPO 与实时看板见 ../lbal-training；尚未实现搜索树接口。
