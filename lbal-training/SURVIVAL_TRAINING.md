# 长期生存训练分支

此分支增加可选 `model.survival_aux` 三个辅助logit：未来一次交租、未来两次交租、最终通关。原策略动作空间、策略头和三个critic保持不变。`migrate_survival.py` 复制原参数与Adam状态，仅追加辅助头参数；零初始化输出层，迁移初始策略/critic逐位一致。

标签来自当前rollout实际观察到的后续结果：跨episode边界重置，不把未完成未来标为失败。第12次交租之后的房东阶段只监督最终通关，不混入普通交租标签。损失以有效标签平均BCE乘0.05加入；记录三个头的标签覆盖率。当前实现不补猜rollout之外的终局标签。

`build_survival_pool.py` 从可信本机诊断池生成去重的交租5次以后的可达状态，保留完整环境但移除诊断输出、动作偏好等无关信息。采样现金低/中/高桶目标质量为40%/40%/20%，桶内类别按样本数平方根加权，避免单例桶占过高比例。现金桶不是已验证难度。`state_curriculum.probability=.25` 表示episode重置概率，不保证25%的训练步。

新分支：32环境、6worker、rollout256（8192样本/轮），gamma1、lambda.99、lr2e-5，前300轮熵.012之后.008，1000轮、每100轮正常开局评估500局。评估始终禁用状态课程，终局胜负仍是奖励目标。物品开关仍屏蔽。

缓存成功建立后允许释放CPU端rollout状态，用单独长度数组维持完全相同的minibatch分组；缓存失效时保留原状态正常回退。恢复历史指标改为逐行读取。评估检查点可单独保存`eval-uN.pt`，避免只有评估报告却无法恢复对应权重。

准备命令（必须指定真实存在、已选择的起点）：

```powershell
python lbal-training/prepare_survival_run.py --checkpoint F:/path/to/source.pt --pool F:/python/RentZero-training/survival-curriculum-20261210/states-v2.json --run F:/python/RentZero-training/runs/ppo-f20-survival-20261210
```

启动前需完成目标规模内存检查。不要与重型分叉并行，不覆盖旧训练或最佳权重。本机第3966轮仅有评估报告，未找到3966权重；当前最近完整权重为4000，不能把它标成3966。

验证：原训练9项检查通过；新测试覆盖终局边界、房东mask、未观察未来mask、迁移策略/critic逐位一致、optimizer迁移、辅助梯度、释放CPU状态后的相同批次。独立小规模2轮CUDA smoke完成，辅助loss有效且CPU状态释放生效；4局smoke胜率不作为效果证据。用户已确认从实际保存的4000轮开始；正式长跑前验证目标规模内存。

## 2026-12-10 并发恢复

按用户最新要求，从第4025轮完整检查点恢复为64环境、12worker，rollout从256调回128，仍为每轮8192样本。其余长期生存训练配置不变。小并发阶段为4001–4025，恢复从4026轮起生效；保留CPU状态释放与低commit余量停止保护。初始准备脚本的32/6/256仍是保守起始默认，当前运行以其config.json为准。
