# 状态与动作编码 v2

入口 `pure_encoding.StateEncoder`。只使用 Python 标准库，输出可直接转换成 NumPy／PyTorch 张量的列表。此交付包含状态编码、概率特征、合法动作映射和批处理；不包含神经网络或 PPO。

## 使用

```python
from pure_env import PureDecisionEnv
from pure_encoding import StateEncoder

env = PureDecisionEnv()
encoder = StateEncoder()  # 每个采样进程创建一次，重复使用
obs = env.reset(seed=42, floor=20, unlocked=True)
state = encoder.encode(obs)
batch = encoder.batch([state])

# 网络返回当前合法动作列表中的索引；这里只取 0 作接口演示。
action = encoder.decode_action(state, 0, revision=obs['revision'])
obs, reward, terminal, truncated, info = env.step(action, revision=obs['revision'])
```

运行演示：`python pure_encoding.py`。运行语义与概率检查：`python check_pure_encoding.py`。物品控制检查入口是 `check_controls.py`。

## 表示结构

v2 有 **526 个词表项（含 PAD）、23 类记录、77 个数值列、12 类动作**。数量是编码规格，不是网络参数量。记录数随库存和对局历史变化，不固定为 20 格棋盘。

| 记录 | 编码的信息 |
|---|---|
| global | 楼层、阶段、金币、租金、租期、剩余旋转、租金缺口／每次所需收益、库存规模、代币及其成本、幸运倍率、基础概率、房东状态 |
| symbol | 每个库存实例的类型、类别、规则参数、成长计数、永久加值／倍率、是否可移除和库存顺序 |
| item | 类型、数量、获取顺序、累计进度、剩余消耗次数、禁用状态 |
| candidate | 当前可见候选及槽位、可选标记、当前稀有度；符号还包含获得后继承的永久加值／倍率 |
| symbol_memory / item_memory | 按类型累计的销毁／移除次数、taken/passed、精华消耗历史和物品重现冷却 |
| bonus | 对未来新符号也有效的永久类型／类别加值和倍率 |
| contract_* | 生效条款与动态目标、可抽取条款及顺序；尚未公开的待生效条款只编码数量 |
| current_offer / forced_* / pending_* | 当前保底、后续强制稀有度与选择队列、固定可知候选、恢复阶段 |
| draw_distribution / draw_slot / pool_summary | 抽取分布摘要、每个候选槽的稀有度概率及当前各稀有度池大小 |
| stolen_* | 房东暂存、胜利后返还的内容 |

身份与类别使用冻结的离散 ID。数值有 presence mask，区分“不适用”与真实的零。概率和布尔量原值输入；金币、计数、加值、倍率等采用 `sign(x) * log(1 + abs(x))`，不裁剪大数。静态规则参数保留各自槽位，不把属性值提前平均到对象集合里。动作成本两列保留原始数值。

同类型符号仍按实例编码，例如两只猫的永久加值分别为 0 和 99，移除动作会引用不同记录。物品、库存和事件队列保留顺序；历史仅在当前逻辑只读取类型计数／集合的部分进行压缩。

物品／符号间的交互由网络从对象记录、类别和规则参数学习。本版没有逐条将所有回调转换成关系图，也没有提前计算未来盘面的收益。

## 幸运与重掷

`pure_probabilities.py` 根据当前可知状态精确计算一次新符号候选抽取的稀有度数量分布，不调用 RNG，不做蒙特卡洛预抽。

- 输入当前租期概率、幸运倍率、符号池、候选数、强制稀有度及 `or_better`。
- 保留高幸运值阈值饱和、强制槽位随机排列、同次候选去重、空池回退。
- 返回每个槽位的四档概率、各档候选期望数量、至少出现一张的概率，以及联合数量分布。
- 普通抽取、按当前约束重新生成、实际重掷分别计算。当前候选已经可见，“当前约束分布”不是对已显示卡片的预测。
- 重掷按原游戏保留 `forced_rarity` 和指定的 `forced_group`、不复制 `or_better`；因此交租初次选牌和重掷可以有不同分布。
- 当前牌组导致的 Highlander 排除、解锁限制、虚空派对／雨云／幸运七精华等稀有度变更计入符号池。

神经网络输入包含每槽概率、期望数量、至少一张概率和池大小。完整联合分布与池成员保存在 `draft_distributions` 诊断字段，不默认作为大张量输入。

目前精确分布服务针对**符号选牌／重掷**。物品基础概率、拥有物品及重现冷却已编码；尚未额外计算物品抽取的联合概率。当前动作空间没有重掷物品，因此不会把符号概率错误套给物品。

## 动作与批处理

原有六类动作是 `spin / pay_rent / pick / skip / reroll / remove`，新增六类控制动作见下方 v2 扩展。`pick` 引用具体候选记录，`remove` 引用具体库存实例，`reroll` 引用其实际概率分布记录。网络只对当前合法列表评分；未知内容仍会阻止执行；目录内容不再按旧训练范围屏蔽。

批处理张量形状如下，B 是批大小，T 是批内最大记录数，A 是最大合法动作数，K 是最大属性 ID 数：

| 字段 | 形状 | 含义 |
|---|---|---|
| token_ids / token_kinds | B×T | 身份与记录类型 |
| token_attributes / attribute_mask | B×T×K | 类别、稀有度、阶段等离散属性 |
| token_values / value_mask | B×T×77 | 数值及适用标记 |
| token_mask | B×T | True 为真实记录 |
| action_kinds / action_targets / action_distributions | B×A | 动作类型、对象引用和概率记录引用 |
| action_values | B×A×2 | 重掷／移除代币成本 |
| action_mask | B×A | True 为真实合法动作 |

ID／索引转 int64，数值转 float32，mask 转 bool。注意 PyTorch 的部分 padding-mask 接口约定 True 表示屏蔽，与这里的有效记录 mask 相反，需要取反。引用 -1 表示不存在，gather 前必须替换为安全索引并施加引用有效掩码。

末端状态没有动作，批处理中动作轴至少补至 1，但 action_mask 全 False；不能对这样的行直接做策略 softmax。终局行用于价值／终止处理，应排除策略损失。

不会静默截断库存或历史，检查覆盖 800 个符号实例。训练时宜按记录长度分桶组批；若要设容量上限，必须显式处理超限，不能丢掉可移除实例。

`revision`、`action_labels` 和 schema 散列是外部元数据，不进入网络。执行动作前用 revision 拦截过期映射。词表固定在 `encoding-schema.json`，扩展时显式追加 ID；检查点应保存 schema 散列，不能把另一版字典直接套入旧模型。

## 信息边界与验证

编码只读取 `observe()` 的结果，不接触环境对象、seed 或 RNG 状态。改变 RNG 状态但保持可见局面不变，编码应完全相同。强制队列和待处理事件来自已经触发的规则，不包括尚未抽取的随机候选。

原始观测中的 `boss.queued` 含引擎提前抽出的、尚未展示的条款。编码器主动屏蔽其身份与目标，只保留可由伤害阈值推知的待处理数量；生效后才编码具体条款。不要把原始调试字典直接绕过编码器输入策略。

验证包括概率饱和与保底边界、24,000 次生产抽取与解析分布的统计对照、成长与精华状态区分、动作引用和合法掩码、深拷贝隔离、终局及可变长组批、全部 145 种可抽取符号和 226 种物品，以及通过编码执行的整局轨迹。

`encoding-validation.json` 保存结果；这证明编码接口与覆盖到的规则一致，不代表网络已学会策略。


## v2 物品控制扩展

v1 的内容 ID、token kind 和 action kind 保持为前缀，新增 board_cell/control_state、board_modify 及 toggle/use/board_skip/respin/swap/give_up。数值维度仍为 77。盘面格采用 slot_index 表示位置、order 表示可见库存索引；空格引用缺失。控制记录编码当前待处理物品、临时倍率、信用卡与枕头状态。

swap 的 target 和 distribution 两个既有引用分别指向两个盘面 token；对该动作，后者是第二目标，不是抽牌分布。respin 指向所选列顶格。use/toggle 指向库存物品 token。变长动作不截断；信用卡可超过三个候选，概率编码采用精确计数 DP，避免对重复保证稀有度做阶乘排列。

旧检查点由 migrate_controls.py 显式迁移；不得直接篡改旧 checkpoint 的 schema 哈希。
