# F20 解禁矿石续训

从五层禁矿 u9100 迁移到 draft-v1 后解除禁矿。最新完整检查点是 latest.pt（u10895）。千局独立评测最佳是 best-1000.pt（u10200，565/1000）。最近完成的千局评测为 u10600，546/1000。

在已安装项目依赖的 CUDA 环境中，从仓库根目录执行以下命令。请把输出目录换成可用的新目录。

    python lbal-training/train.py --config training-artifacts/f20-draft-unlocked-u9100-20261214/config.json --resume training-artifacts/f20-draft-unlocked-u9100-20261214/latest.pt --run-dir F:/python/RentZero-training/runs/f20-draft-resumed

如需从最佳续训，替换文件名为 best-1000.pt。配置上限为 u20000，每 50 轮进行一次千局评测。若继续延长训练，请同时提高 config.json 中的 updates 并按相同间隔补齐 eval_updates。两份权重都带优化器和冻结棋盘子模型。续训会重新开局。

配置适配原版 train.py（基于 619a057），取消 CPU 绑核，关闭 native_hotspots、shared_board、direct_ipc 和 graph_sampler。自 u9287 起采用 128 个环境 × 128 步、12 个采样进程和 512 的 PPO 小批量。模型和训练超参数沿用本次正式训练。

manifest.json 记录两份文件各自的 SHA-256 和评测历史。最佳权重保存时写入了千局分数，文件哈希与原始评测快照的 checkpoint_sha256 不同。latest.pt 中的 best_score 对应 500 局口径。千局排名以 evaluations.jsonl 为准。evaluation.json 和 best-symbol-selection.json 对应最佳轮次。metrics.jsonl 包含截至最新权重的逐轮训练指标。
