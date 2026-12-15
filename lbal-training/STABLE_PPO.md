# F20 长轨迹与 PPO 稳定性实验

<a id="remote-f20-20261215"></a>

## 【要这样做】远端设备必须应用本次优化

2026-12-15，应用标识 `f20-stable-remote-u10200-20261215`。本指令针对运行 `f20-draft-unlocked-u9100-20261214` 的远端训练设备。远端 agent 在下一次定时拉取时执行一次。若该运行已启动或之后已换用更新方案，跳过本次切换，避免重复启动或回退。

1. 在停止旧训练前检查 CUDA、可用空间和 u10200。使用仓库中的 `best-1000.pt`，核对下方 SHA-256。若最佳已刷新，可从提交 `edd2f4b2d794d9d8ba78a7c5e6a1a93d2cb0b121` 单独取回该文件。保留新最佳与旧实验数据。
2. 在旧运行目录放置 `STOP_AFTER_UPDATE`，等待当前轮完成及 `latest.pt` 保存。在旧运行的 `background/` 下放置 `STOP`，让评测进程完成队列后退出。将自动续训任务指向新运行，防止旧任务重启。仅切换这台远端设备的 F20 解禁实验。
3. 用[远端配置](configs/ppo_f20_stable_remote.json)从 u10200 新开训练。保留 AdamW 动量和棋盘网络。自 u10201 起启用下表中本机 u10567 后的全部学习率，直接使用新方案。旧分支的最新进度已超过 12000，不能套用本机的轮次上限。
4. 切换看板和既有定时发布任务，远端新产物写到 `training-artifacts/f20-stable-remote-u10200-20261215/`。下次同步注明已应用的提交、运行名、首个成功更新的轮次和实际学习率，附上配置与训练指标。若切换失败，保留存档并报告具体原因。

### 首次启动

从仓库根目录运行以下命令。先做校验，校验通过后再按第 2 步结束旧训练。

```powershell
$parent = 'training-artifacts/f20-draft-unlocked-u9100-20261214/best-1000.pt'
if ((Get-FileHash -LiteralPath $parent -Algorithm SHA256 -ErrorAction Stop).Hash -ne '13c3abd98ce949182018a5420cb59eb64c184907c6eaefb95e8631db6e3726f0') { throw 'Wrong u10200 checkpoint' }
python -c "import torch; assert torch.cuda.is_available()"
if ($LASTEXITCODE) { throw 'CUDA unavailable' }
python lbal-training/check_stable_ppo.py $parent
if ($LASTEXITCODE) { throw 'PPO check failed' }
python lbal-training/check_layer_rates.py $parent
if ($LASTEXITCODE) { throw 'AdamW check failed' }
```

旧训练保存并退出后，在同一终端启动新任务。将基准快照放入后台评测队列，分别维护 500 局和 1000 局的最佳成绩。下方使用默认运行目录，若远端已有独立数据盘，可将 `$run` 改到该盘的新目录。

```powershell
$run = 'lbal-training/runs/f20-stable-remote-u10200-20261215'
if (Test-Path -LiteralPath $run) { throw 'Inspect existing run before resuming' }
New-Item -ItemType Directory -Path $run -ErrorAction Stop | Out-Null
Copy-Item -LiteralPath $parent -Destination (Join-Path $run 'eval-u10200.pt') -ErrorAction Stop
python -u lbal-training/launch_training.py --config lbal-training/configs/ppo_f20_stable_remote.json --run-dir $run --resume (Join-Path $run 'eval-u10200.pt')
```

后续恢复时先确认新训练已停止，保持同一配置和目录，将 `--resume` 指向该目录的 `latest.pt`。不要重复复制基准。远端保留 12 个采样进程、4 个评测进程、关闭本地原生扩展和 20000 轮上限。训练种子偏移为 63000000000，独立评测仍用相同种子，每 50 轮评测 1000 局，批次 24。

### 核对实际生效

检查新目录的 `config.json` 和 `metrics.jsonl` 中第一条成功学习的 `train` 记录。应为 64 个环境 × 256 步，合计 16384 个样本。策略 GAE λ 保持 0.99，`win_value_lambda` 为 0.997，`behavior_kl_coefficient` 为 0.10，`kl_mode` 为 `full-action`。五组 `layer_learning_rates` 依次为 `input_first=4e-6`、`second=5e-6`、`base=6e-6`、`added=1.8e-5`、`heads=1.2e-5`。保留原有动作空间和物品设置。评测看完整千局通关率、房东战进入率和 ≤20 移除率，训练看 KL 早停率、首遍覆盖率与有效遍数。

## 本机实验背景

本机从远端解禁分支 `f20-draft-unlocked-u9100-20261214` 的 u10200 接续，独立运行名为 `f20-stable-u10200-20261215`。原权重在固定评测中通过 565/1000 局，在另一批种子上通过 526/1000 局。同期 u11390 在后一批种子上通过 494/1000 局。选择 u10200 作为起点，保留权重、AdamW 动量、策略版本、累计采样量和冻结的棋盘网络。

## 训练改动

| 参数 | 远端 u10200 | 本机实验 |
| --- | ---: | ---: |
| 并行环境 × 每条轨迹步数 | 128 × 128 | 64 × 256 |
| 每轮总样本 | 16384 | 16384 |
| 每批样本 / 每轮最多遍数 | 512 / 4 | 512 / 4 |
| 基准学习率 | 0.000020 | 0.000012 |
| 前三层及基础参数 / 后两层 / 输出头倍率 | 0.5 / 1.5 / 1 | 0.5 / 1.5 / 1 |
| 策略 GAE λ | 0.99 | 0.99 |
| 通关价值目标 λ | 0.99 | 0.997 |
| 行为策略 KL 损失系数 | 0 | 0.10 |
| 入口和批次 KL 早停上限 | 0.03 | 0.03 |

策略优势和交租、房东伤害两路价值目标沿用原来的 GAE。只有通关价值头使用更长的 λ 回报。在折扣率为 1 的情况下，100 次决策后一个时序差分误差的权重从 0.366 变为 0.740。实现保留真实终局边界，轨迹在局中截断时沿用最后状态的估值。长回报可能增加方差。

训练在原有 PPO 裁剪损失上增加 0.10 × KL(采样策略 ‖ 当前策略)，按合法动作的完整概率分布计算，按样本数合并拆分批次。采样策略使用本批生成数据时的概率，每轮更新，无需额外跑模型。u10200 只作为起点。入口拒收与优化批次早停依旧生效。旧配置不填两个新增字段时保持原有训练行为。

通关仍是唯一的策略奖励。物品开关、选牌、跳过、重掷、移除的合法动作、已有辅助损失和熵系数均沿用原配置。训练环境使用新的种子区间，独立评测种子保持一致。

## 如何看结果

每 50 轮后台独评 1000 局，批次 24，4 个 CPU 进程。初始 u10200 也进入本机评测队列。看板中的 500 局核心集和 1000 局完整集各自维护最佳记录。评估强度看完整集的多轮表现，再对候选权重另用未参与筛选的同组种子复测。

训练记录中的 `terminal_in_rollout_fraction` 是在本条轨迹结束前能看到自己这局结局的决策占比，按环境分开统计。`win_target_shift_mae` 是同一批样本上，新旧 λ 所得通关价值目标的平均绝对差，不能当作预测误差。还要一同观察 `entry_kl`、`kl_early_stop`、`first_pass_coverage`、`effective_epochs` 和每轮耗时。

远端 u10951–11390 的 440 轮平均入口 KL 为 0.0136，早停率为 43.86%，首遍覆盖率为 92.15%，平均训练 3.19 遍。新实验同时改动轨迹切分和学习参数，短期指标只用于排查运行异常。单项因果归因需要额外的对照实验。

## 启动检查

本机独立复测 u10200 的结果是 **562/1000**，其中 680 局进入房东战。评测种子集合与远端完全相同，权重文件哈希已核对，两个环境仍相差 3 胜，具体分歧原因未定位。后续本机看板以 **56.2%** 为完整集起点。基准按最高概率选择时，库存不足 20 的 2980 次移除机会和恰好 20 的 2655 次机会中都没有移除。训练采样保留随机探索，不能直接用这两个数比较训练时的移除次数。

排除本机恢复时没有采样滞后的第一轮，取两个分支的 u10202–10211。旧分支与新分支的机器、采样种子和环境切分不同。下表仅反映这个窗口。

| 指标 | 远端原分支 | 本机新分支 |
| --- | ---: | ---: |
| 入口 KL | 0.01465 | 0.00736 |
| 训练批次平均 KL | 0.01377 | 0.00663 |
| 触发早停 | 3/10 | 0/10 |
| 有效 PPO 遍数 | 3.69 | 4.00 |
| 首遍覆盖 | 100% | 100% |
| PPO 裁剪占比 | 7.23% | 4.57% |

这 10 轮本机共采样 163840 次决策，55.63% 能在轨迹内看到本局结局。对同一批数据在 128 步处切开，该比例最多为 33.27%。上界用每次终局在对应半段内的位置计算，从半段起点到终局的决策都计入，若半段中有多局则可能重复计数。未看到结局的决策仍有价值网络给出的后续估值。

## u10567 起的分层学习率

主训练在 u10566 完整更新后保存了 `before-slope-u10566.pt`，并沿用原有 AdamW 动量和累计步数。从 u10567 起使用 [方案 A 配置](configs/ppo_f20_stable_slope.json)，它继承初始配置，仅覆盖学习率分组并记录切换轮次。每轮的实际值记录在 `layer_learning_rates`。

| 参数范围 | u10566 及以前 | u10567 起 |
| --- | ---: | ---: |
| 输入编码与第 1 层 | 6e-6 | 4e-6 |
| 第 2 层 | 6e-6 | 5e-6 |
| 第 3 层、全局和动作特征 | 6e-6 | 6e-6 |
| 第 4、5 层 | 18e-6 | 18e-6 |
| 决策、价值及辅助预测头 | 12e-6 | 12e-6 |

## 本机校验和恢复

在 `lbal-training` 目录使用带 CUDA 的 Python。基准快照 SHA-256 为 `13c3abd98ce949182018a5420cb59eb64c184907c6eaefb95e8631db6e3726f0`。训练配置在 [ppo_f20_stable_u10200.json](configs/ppo_f20_stable_u10200.json) 中。

```powershell
python check_action_kl.py
python check_stable_ppo.py runs/f20-stable-u10200-20261215/eval-u10200.pt
python check_layer_rates.py runs/f20-stable-u10200-20261215/latest.pt
```

仅在进程停止后使用最近一次完整存档恢复。恢复时环境从新对局开始。

```powershell
python -u train.py --config configs/ppo_f20_stable_slope.json --run f20-stable-u10200-20261215 --resume runs/f20-stable-u10200-20261215/latest.pt
```
