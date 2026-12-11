# 本机低熵训练最佳 u6250

F20 固定开发集 287/500，57.4%。这是开发集择优结果，尚未用新种子独立复测此权重。

`best.pt` 为原始检查点，包含模型、优化器、原配置和计数；SHA256 及校验记录见 manifest.json。源码发布基线为 4cac8f1，纯逻辑环境及模型结构与现有训练一致。

附带的 config.json 是可移植的继续训练配置：上限 10000，每 50 次更新评测，保持学习率 2e-5、GAE .99、低熵分阶段设置及有界 GPU 异步。原始检查点预算是 6666。省略本机绝对路径 training_guard，避免另一台设备误用该路径；独立保护流程需按 lbal-training/TRAINING_GUARD.md 初始化。

在仓库根目录恢复到新的运行目录：

```powershell
python lbal-training/train.py --config training-artifacts/f20-lowentropy-best-20261211/config.json --run f20-lowentropy-resume-u6250 --resume training-artifacts/f20-lowentropy-best-20261211/best.pt
```

原始检查点内仍保留来源配置（含本机保护目录），上述命令显式使用可移植配置。跨设备运行前应准备本机依赖；native_hotspots=true 需要该机器对应的原生模块，可在未编译时关闭。已有同名运行目录不应覆盖。

- evaluation.json：对应的开发评测、存活曲线和符号选择统计。
- symbol-selection-u6250-f20.json：独立的符号选择数据。
- manifest.json：权重哈希、模型结构及验证信息。
