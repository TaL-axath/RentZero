# RentZero · 租神

**2026-12-22 · V84 示范学习**　[下载 99,800 局联合策略](training-artifacts/v84-99800/joint.pt) · [训练设计、复测与独立价值网络](training-artifacts/v84-99800/README.md) · [客户端部署](lbal-client/README.md)。选牌与移除联合版在同组自然开局 F20 中通关 193/256 局。此版本独立发布，其他设备无需切换训练。

**2026-12-15 · 可选实验**　[混合开局与看板](lbal-training/MIXED_STARTS.md) · [F20 千局最佳 u11335 和续训包](training-artifacts/f20-mixed-u11285-20261215/README.md) · [移除与重掷专项](lbal-training/TACTICAL_STUDIES.md)。u11335 在固定种子普通开局中通关 602/1,000 局。该实验独立发布，各设备可继续现有训练。

**2026-12-15 · 【要这样做】远端训练设备也必须应用这次优化。** 负责 `f20-draft-unlocked-u9100-20261214` 的远端 agent 请在下次定时拉取时[按说明切换 F20 训练](lbal-training/STABLE_PPO.md#remote-f20-20261215)。保留旧实验，从 u10200 千局最佳新开独立运行，直接启用五组学习率、行为策略 KL 惩罚、256 步轨迹和通关价值 λ 0.997。已切换的设备无需重复启动。

**2026-12-14**　[五层解禁矿石 u8850、续训配置和客户端部署说明](training-artifacts/f20-depth5-unlocked-u8850-20261214/README.md) · [棋盘小网络](lbal-training/BOARD_SPECIALIST.md) · [PPO 分批和变长注意力](lbal-training/LOGICAL_PPO.md)。本机 u8850 在固定 F20 千局中通关 551 局。另一个设备的禁矿实验继续使用独立的 `f20-depth5-nomine-20261214` 目录。

《幸运房东》（Luck be a Landlord）的纯 Python 规则环境、状态编码、PPO 训练与实时指标看板。

训练环境不依赖 Steam、Godot、游戏安装目录、图形界面或网络。仓库不包含游戏程序、美术、音频或原生脚本；选定的训练检查点与评测记录位于 `training-artifacts/`。游戏名称与内容标识归其权利人所有；本项目非官方。规则目标版本为 v1.2.24，随机数流不要求与原游戏逐次一致。

## 安装

从仓库根目录执行。建议 Python 3.11+，实际开发验证使用 Windows / Python 3.14.3 / NumPy 2.4.4 / PyTorch 2.12.0+cu126 / RTX 4060 Ti。Linux 可用相同 Python 入口，但尚未在该平台实测。

```bash
git clone https://github.com/TaL-axath/RentZero.git
cd RentZero
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell 改为：.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

先按 [PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/)选择适配目标机器驱动的 CPU/CUDA wheel，再执行：

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

requirements 是兼容范围，不是所有版本均经验证。迁移现有检查点优先使用与源机器相同的 PyTorch 版本。默认配置要求 CUDA；CPU 联调配置见下文。

## 验证与训练

```bash
python lbal-env/check_controls.py
python lbal-env/check_pure_env.py
python lbal-env/check_pure_episodes.py
python lbal-env/check_pure_encoding.py
python lbal-training/check_training.py
python lbal-training/train.py --config lbal-training/configs/smoke.json --run smoke-001
python lbal-training/train.py --run ppo-001
```

整局集成检查中的胜利来自人工加强库存，不代表模型通关率。正式训练使用正常开局。单次只启动一个同名 run；不同机器独立训练请使用不同 run 名称和 seed。

另开终端启动看板：

```bash
python lbal-training/dashboard.py
```

浏览器打开 http://127.0.0.1:8772/ ，选中运行，每 3 秒读取真实指标。训练和看板是独立进程；结束浏览器不停止训练。服务器部署时可在本机使用 `ssh -N -L 8772:127.0.0.1:8772 user@server` 转发，不必公开端口。长训可放在 tmux 等持久终端中。

## 跨设备续训

Git 只传源码。将源设备 `lbal-training/runs/<run>/` 中的 **latest.pt 和 config.json** 单独复制到目标设备的 `checkpoints/<run>/`；需要旧曲线时另外复制 metrics.jsonl。检查点用临时文件原子替换，读取已完成的 latest.pt 不需要停止源设备训练。

```bash
python lbal-training/train.py --config checkpoints/ppo-001/config.json --run ppo-server-001 --resume checkpoints/ppo-001/latest.pt
```

源运行保存的 config.json 已展开继承，可直接迁移。默认继续原 2500 次更新的总计划；若检查点已到上限可加 `--updates 5000`，但这会按新总长度重算学习率和熵退火日程。续训恢复模型、优化器和更新数，环境从新对局开始，不恢复精确随机轨迹。两台设备的优化结果不会自动合并。

## 更强设备

先跑 `configs/calibrate.json` 标定，再决定是否增大并发。首版是单 GPU、CPU 多进程采样，不支持 DDP 多 GPU。更多显存本身不保证更快，环境模拟和变长状态也可能成为瓶颈。

可新建 `lbal-training/configs/server.json`：

```json
{
  "extends": "ppo_4060ti.json",
  "name": "ppo_server",
  "seed": 20261208,
  "num_envs": 64,
  "workers": 8,
  "rollout_steps": 64,
  "minibatch_size": 256,
  "minibatch_token_budget": 32768
}
```

这是未标定的调参示例，每轮仍是 4096 样本；采样段变短会改变 GAE 和辅助标签覆盖，应对照通关率。先保持网络和奖励不变。若改每轮样本数，课程、评测和退火均以 update 计数，应同步调整预算。CPU 联调可继承 smoke.json 并设 `device: "cpu"`；检查点续训请基于其原始 config.json 调整资源参数。

## 文档与范围

- [训练方案、奖励、超参数与指标](lbal-training/README.md)
- [默认训练配置](lbal-training/configs/ppo_4060ti.json)
- [纯逻辑规则范围与接口](lbal-env/PURE_LOGIC.md)
- [状态和动作编码](lbal-env/ENCODING.md)

保留全部 145 种可抽符号、幸运值、胶囊、箭头与箭袋等规则；已开放 226 项物品／精华、主动使用与启停，并支持 Credit Card、Copycat 和油壶／交换装置的盘面决策；旧权重需显式迁移到编码 v2，详见规则文档。尚未宣称全交互穷举正确或稳定通关。

独立评测使用训练种子之外的种子，每 50 次更新按 F1/F10/F20 各 100 局粗评；最终复测：

```bash
python lbal-training/evaluate_checkpoint.py --checkpoint lbal-training/runs/ppo-001/best.pt --episodes 1000 --floors 20
```

## 开发约定

不要将游戏资源、凭据、运行日志和模型权重提交到 Git。修改编码需维护 schema 与检查点兼容性。修改规则后运行集成检查，修改训练后运行 check_training.py 与短程 smoke。原生差分测试工具和完整对照语料保留在开发工作区，不随本次纯运行仓库发布。

## 游戏内决策提示（Windows）

使用固定权重在原版客户端显示选符号、选物品、重掷与移除建议；动作概率保留一位小数，不跟随训练更新。部署与使用见 [客户端提示说明](lbal-client/README.md)。

## GPU 异步训练与最新发布权重

[有界异步训练说明](lbal-training/ASYNC_TRAINING.md)包含恢复命令与指标解释。
本次发布的 [F20 异步最佳权重](training-artifacts/f20-async-20261210/)为 u4400，固定开发种子评测 261/500（52.2%），包括优化器、配置和选符号报告。
使用原小批次 KL 停止判据；已回退的代表样本 KL 实验不在发布版本中。
