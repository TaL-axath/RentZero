# 训练备份格式

`latest.pt` 为本次复制的最近完整检查点，`best.pt` 为历史最佳。复制时训练仍在运行，所以指标和 status 的轮次可略晚于 latest；具体轮次与权重 SHA256 见 `snapshot-manifest.json`。

完整指标已无损压缩为 `metrics.jsonl.gz`，避免持续增长超过 GitHub 单文件限制；没有丢弃旧行。manifest 记录解压后 SHA256 与完整行数，每次备份都会解压验证。源训练目录仍使用普通 `metrics.jsonl`。

需要普通 JSONL（例如将本目录复制到另一台机器续训）时，在复制后的运行目录执行：

```python
import gzip, shutil
with gzip.open('metrics.jsonl.gz', 'rb') as src, open('metrics.jsonl', 'xb') as dst:
    shutil.copyfileobj(src, dst)
```

`xb` 避免覆盖已有运行日志。`symbol-selection-u*-f20.json` 保存各次评估的符号选取统计。
