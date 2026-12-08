# 在另一台机器继续 F20 训练

当前可恢复的源码和权重在 `main`。仓库建议放在数据盘；默认输出目录是
`lbal-training/runs/<run>`，不要把大体积训练产物放在系统盘。
当前便携配置设有 `disable_item_toggles: true`，训练和评估均屏蔽物品开关；
网络和权重结构不变，主动使用物品、换位、重转仍保留。

在仓库根目录使用已经安装项目依赖、可用 CUDA 的 Python 环境：

```powershell
git pull --ff-only
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python lbal-training/launch_training.py --config lbal-training/configs/ppo_f20_toggle_portable.json --resume training-artifacts/ppo-f20-toggle-gate-20261208/best.pt --run f20-other-machine --updates 3000
```

CUDA 检查应为 `True`。已有本机修改时，先保存修改再拉取。运行名应唯一；
再次续训时显式指定该次运行的 `latest.pt`。`--updates` 是累计目标更新数，
必须大于检查点更新数，不是“额外训练多少次”。
便携配置每 100 次更新评估一次，评估列表覆盖到 3000；若训练超过 3000，
同时延长配置中的 `eval_updates`，避免只在最终更新时评估。

- `best.pt`：最近备份中的最佳独立评估权重，推荐从它开始另一台机器的训练。
- `latest.pt`：最近备份的训练检查点；需要沿当前分支持续训练时使用它。
- 两种权重都包含优化器状态。不要对这些已含门控的权重重复执行迁移工具。
- 门控参数 `model.toggle_gate_prior` 和模型结构必须与检查点一致。
  使用旧的通用 PPO 配置会缺少门控／关系／经济特征配置，不能直接恢复。

便携配置继承备份配置，但解除本机的 CPU 0–11 绑定，并使用较保守的
32 环境、4 worker、128 小批量和 512 MB 采样缓存。硬件不同仍需实测；
显存不足可继续减小小批量及 token budget。模型结构、128 步采样长度、
奖励设置、开关门控和 17% 评估停止阈值保持不变。种子与原机不同，避免
两台机器产生相同的训练轨迹。评估种子保持一致，便于比较。

继承配置中的 `experiment.source_checkpoint` 是历史来源记录，不会读取
那条本机 F 盘路径；实际加载位置由 `--resume` 决定。旧探索状态池已禁用。

每次备份的 `status.json` 与指标可能比 `latest.pt` 新几个更新，这是正常的
周期保存行为；恢复进度以权重内部的 `update` 为准。评估保护触发后会保存
`latest.pt` 并将状态写为 `stopped / evaluation_regression`，不要自动重启。

本聊天的两小时备份只监控原机器；另一台机器需单独设置备份。两台机器的
训练目录和提交目录应使用不同名字，避免互相覆盖权重；不要强推。

门控设计与迁移校验见 [TOGGLE_GATE.md](TOGGLE_GATE.md)。
