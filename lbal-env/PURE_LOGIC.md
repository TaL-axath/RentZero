# 纯逻辑环境：范围、状态与接口

## 已实现范围

规则依据本机 v1.2.24。151 种有效符号状态包括全部 145 种可抽取符号，以及 empty、dud 和套娃后续形态。目录的其他条目是骰子点数等显示状态或非对局条目，不作为额外可选符号计算。

226 项物品／精华均接入规则，取消旧的 26 项选择排除。全部 145 种可抽符号原本已有处理；本次补充的是物品交互与决策阶段，而非增加虚构符号。

新增主动消耗、物品启停、信用卡扩展候选、Copycat、舒适枕头与交租救场，以及油壶／交换装置的抽盘后决策。精华次数经过现有 Popsicle 生命周期处理。

物品启停遵守条款 31；popsicle、popsicle_essence、frozen_pizza_essence 不可关闭。关闭保留计数器，不重抽已显示候选。主动物品按其使用阶段和成熟计数提供动作。支付失败前先保留存钱罐、脏话罐、咖啡、魔鬼交易的救场机会。

规则来源：本机 v1.2.24 的 Item、Items、Pop-up、Reels、Slot Icon 行为。源码与资源不随仓库发布。新规则已经做纯环境专项检查，尚未对全部新交互完成原生引擎差分验证；“有实现”不等于所有组合均已验证。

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
| `toggle:i` | 开启／关闭库存物品 i，受物品类型和条款约束 |
| `use:i` | 使用／销毁库存物品 i；成熟条件和使用阶段决定是否合法 |
| `respin:c` | 油壶阶段重转第 c 列（0–4） |
| `swap:a:b` | 交换装置阶段交换盘面格 a、b（0–19，行优先） |
| `board_skip` | 放弃当前物品的盘面操作机会 |
| `give_up` | 交租不足、仍处于救场菜单时确认失败 |

动作索引仅在当前观测有效。提供过期 revision 或非法动作会抛出 ValueError。强制选择时没有 skip。主动使用及启停均为策略动作；纯显示确认按钮仍自动处理。房东条款确认自动处理，但保留原游戏的延迟生效顺序。

观测包含：phase、revision、terminal/won、floor、coins、spins、rent、rent_paid、spins_left；resources；符号实例、物品实例；当前 cards/actions；销毁／移除历史、永久效果和房东状态。候选有 type、slot、selectable、blocked_reason。库存实例包含永久加值、倍率、计数器等。观测不暴露未来抽样结果或 RNG 状态。只有 board_modify 阶段公开已抽出的 20 格及库存引用，隐藏转轴槽位仍留在环境内部。进入该阶段已扣转动费；完成所有操作后仅结算一次。没有相关物品时仍走同步 spin 路径。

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

## 新规则验证和迁移

运行 `python lbal-env/check_controls.py` 检查开放选择、启停、主动使用、交租救场、扩展候选、Copycat 和盘面控制；原有三组纯环境检查也须通过。训练侧运行 check_training.py、check_relations.py、check_economics.py。

编码升级至 v2，旧权重必须用 `lbal-training/migrate_controls.py SOURCE TARGET` 显式迁移到新文件。保留旧 embedding 行、其他参数和 Adam 状态；新增行的优化器矩归零。迁移后重置旧 best_score，并禁用旧状态池。旧池的环境指纹不再匹配，需用新环境重建，不可跳过校验。

训练采样器默认 `canonical_item_toggles=true`：在相邻两个非开关动作之间，每项物品最多开关一次，去掉无收益的往返开关；规则环境自身仍允许反向开关。可配置为 false，但旧策略可能产生无穷空转。选择率统计不把开关当成新的选牌机会。
