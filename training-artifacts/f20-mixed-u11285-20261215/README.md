# F20 混合开局 · u11335

u11335 在 F20 全解锁、普通开局、贪心策略的 1,000 个固定种子中通过 **602 局（60.2%）**。首段从 u11285 训练至 u11585，各轮共用同一组种子。相对 u11285 的 541 胜，有 223 局由负转胜、162 局由胜转负。该成绩是首段最高值，在全新种子上的表现仍待验证。

- [best.pt](best.pt) 包含五层主模型、AdamW 状态和第 1950 步棋盘网络。评测器写入千局成绩后重新保存，模型参数和优化器状态与客户端使用的评测快照逐项一致。两个文件的校验值见 [manifest.json](manifest.json)。
- [evaluation.json](evaluation.json) 记录种子、通关率、各租期存活率和符号选择统计。[progress.json](progress.json) 与 [paired.json](paired.json) 汇总首段全部七次评测。
- [starts.zip](starts.zip) 包含模拟器生成的 19,101 个训练局面。生成机器的一个规则文件使用 CRLF。核对规则源码只有换行差异后，发布包将局面库头部的环境摘要对齐到仓库的 LF 版本，局面数据保持原样。[starts.json](starts.json) 保留原始和发布版摘要。

## 客户端

按[客户端部署说明](../../lbal-client/README.md)选用本目录的 `best.pt`。客户端固定加载部署时的版本，无需解压训练数据。

## 可选续训

[config.json](config.json) 用于从 u11335 另开一次 CUDA 训练，关闭了需要本地编译的加速模块。已有实验可继续使用自己的配置。以下命令适用于仓库根目录和新的运行目录，仅加载可信来源的局面库。已有同名实验时应使用独立目录。

```powershell
$bundle = "training-artifacts/f20-mixed-u11285-20261215"
python -m zipfile -e "$bundle/starts.zip" lbal-training/runs/f20-mixed-from-u11335
python lbal-training/check_mixed.py --config "$bundle/config.json" --checkpoint "$bundle/best.pt"
python lbal-training/train.py --config "$bundle/config.json" --resume "$bundle/best.pt" --run f20-mixed-from-u11335
```

检查脚本会核对权重和局面库的 SHA-256，逐条恢复局面，验证抽样比例及评测隔离。训练上限为 u20000，后台每 50 轮评测 1,000 局，批次 24，启用动作压缩。开局分组与抽样方法见[混合开局说明](../../lbal-training/MIXED_STARTS.md)。
