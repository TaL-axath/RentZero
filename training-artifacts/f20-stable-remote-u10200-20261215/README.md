# F20 稳定 PPO · f20-stable-remote-u10200-20261215

已应用提交 b11605b89b7a2ec148033b26dc0551eb38be74df。从解禁分支 u10200 的千局权重恢复 AdamW 动量和冻结棋盘网络，首次成功学习为 u10201。u10200 是启动基准，训练日志从 u10201 开始。旧分支停在 u12952，保留独立的评测历史。

## 训练设置

首轮实测分组学习率为 input_first=4e-06、second=5e-06、base=6e-06、added=1.8e-05、heads=1.2e-05。策略 GAE λ 为 0.99，通关价值 λ 为 0.997，完整动作分布的行为 KL 惩罚系数为 0.10。每轮使用 64 个环境、每条轨迹 256 步，共 16384 个样本。采样进程 12 个，PPO 小批量 512，最多 4 遍。训练种子偏移为 63000000000。

最新完整权重 latest.pt 为 u11335。每 50 轮异步独评 1000 局，最近完成 u11300，通过 558/1000。best-1000.pt 对应 u10900，通过 581/1000。manifest.json 包含文件校验值、首轮实测参数和评测历史。原始评测快照与另存的最佳权重分别计算校验值。评测结果见 evaluations.jsonl，逐轮训练记录见 metrics.jsonl。

## 在另一台机器续训

使用包含上述提交的项目和 CUDA Python 环境，从仓库根目录执行，输出到新的运行目录。

    python lbal-training/launch_training.py --config training-artifacts/f20-stable-remote-u10200-20261215/config.json --resume training-artifacts/f20-stable-remote-u10200-20261215/latest.pt --run-dir F:/python/RentZero-training/runs/f20-stable-resumed

如从最佳续训，改用 best-1000.pt。两份权重均含 AdamW 和棋盘子模型。当前上限 u20000，达到上限后可通过 --updates 指定更高的总轮数。跨设备配置取消 CPU 绑核，关闭 native_hotspots、shared_board、direct_ipc 和 graph_sampler，保留训练算法和参数。
