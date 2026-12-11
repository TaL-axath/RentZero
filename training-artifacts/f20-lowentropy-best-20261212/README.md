# 本机低熵训练最佳 u6700

F20 固定开发集 **295/500，59.0%**。这是开发集择优结果，尚未对该权重进行新种子独立复测。

`best.pt` 保留原始模型、优化器、配置和计数。已校验 SHA256、ZIP CRC，并使用仓库代码严格加载模型及优化器。详细信息见 `manifest.json`。

`config.json` 为可移植续训配置，上限 10000，每 50 次更新评测；保持学习率 2e-5、GAE 0.99、分阶段低熵及有界 GPU 异步。移除了本机绝对路径 `training_guard`；需要回退保护时，请按 `lbal-training/TRAINING_GUARD.md` 在目标机器初始化。

在仓库根目录执行（使用新的运行目录）：

```powershell
python lbal-training/train.py --config training-artifacts/f20-lowentropy-best-20261212/config.json --run f20-lowentropy-resume-u6700 --resume training-artifacts/f20-lowentropy-best-20261212/best.pt
```

原始检查点仍包含来源配置，命令显式使用附带的可移植配置。`native_hotspots=true` 需要在目标设备构建原生模块；未构建时可关闭。环境数、进程数及缓存大小可按设备资源调整。

- `evaluation.json`：开发集评测及存活数据。
- `symbol-selection-u6700-f20.json`：符号选择统计。
- `source-audit.md`：生产训练源码与仓库的核对结论。
