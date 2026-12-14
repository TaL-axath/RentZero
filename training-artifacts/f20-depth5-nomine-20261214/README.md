# F20 五层禁矿续训

默认从最新存档续训，上限 9200 轮。要从最佳权重开始，在下方命令末尾添加 --best，并使用新的空输出目录。后续断点恢复请去掉 --best。best.pt 和 latest.pt 的轮次与校验值见 manifest.json。latest.pt 保存模型、AdamW 状态、步数及配置。manifest.json 记录 SHA-256 和独立评测。历史最佳分数随存档恢复，只有超过它才会在新目录生成 best.pt。恢复时重新开局，不复现未结束的对局。

在仓库根目录使用 Python 3.11，先安装适配显卡的 CUDA 版 PyTorch，再运行以下命令。输出目录请换成本机数据盘上的独立路径。

~~~powershell
python -m pip install -r requirements.txt
python lbal-training/resume_nomine.py --run-dir F:/python/runs/nomine
~~~

首次使用发布快照，之后优先恢复输出目录的 latest.pt。重复启动前先确认旧进程已退出。请勿让两台设备同时写同一个目录。若要从发布快照重新开始，请指定新的空目录。

- 默认采用 Python 编码，避免依赖原机器的编译文件。按 [编译说明](../../lbal-training/NATIVE_HOTSPOTS.md) 在本机编译后加 --native 可启用加速。
- 保留 64 × 256 异步采样和分层学习率。默认 16 个 worker，可用 --workers 8 降低 CPU 并发。--updates 指定总轮次上限。
- 可先用 python lbal-training/resume_nomine.py --smoke --run-dir F:/python/runs/nomine-test 在独立目录完成一次小规模 CPU 更新。测试存档不能用作正式训练。
- 训练和评测都过滤矿工、矿石、大矿石、矿井及矿镐。若过滤后没有任何合法动作，则保留原有合法选项。自然生成的符号正常结算。基线退化截断关闭，每 5 轮存档，每 100 轮做 500 局评测。
