# RentZero 游戏内提示

Steam 属性 → 通用 → 启动选项设置为（替换为部署目录的绝对路径）：

```text
--script "D:/path/to/client-advisor/advisor.gd" --advisor-port=8876
```

以后直接点 Steam 的“开始游戏”，脚本会异步启动或复用本地推理服务。无需专用启动器，也不改原版 exe/pck。清空该启动选项即可恢复原版启动。`launch.cmd` 仍可作为备用入口；它额外备份顶层 `.save` / `.bak` 到 `backups/`。普通 Steam 启动沿用原版存档行为。

符号/物品概率显示在卡框内部右上角；旋转、跳过、重掷旁显示对应动作概率。移除按钮旁为所有 `remove:*` 动作概率之和，打开移除面板后浮窗按概率降序列出具体符号，并显示不移除（旋转）概率；不对移除动作重新归一化。重复符号附带库存编号、出现次数和永久收益供辨认，编号并非屏幕格子序号。

概率为 `80.7%`，保留一位小数，表示模型策略概率而非通关率；四舍五入后合计可能不等于 100.0%。最高概率动作以绿色标记。角标不拦截鼠标，随控件坐标及窗口大小更新。按 **F6** 隐藏/恢复全部建议；移除浮窗可拖动标题、滚动列表。界面变化、动画和过期响应会清除旧建议；断连会重试，模型与部署清单不匹配则不显示建议。所有操作仍由玩家完成，暂不建议开关物品。

首次部署固定权重为 **u2466**，开发集通关率 42.4%，另 500 场独立评测为 37.2%。`model/manifest.json` 记录 SHA-256，服务启动时校验；权重和推理源码均为本目录独立副本，不读取训练目录，不自动更新。只在用户要求时显式重新部署和重启服务。

原版普通楼层支持；无尽模式、自定义楼层、训练未覆盖的候选/物品会明确提示不支持，不给出伪造概率。模型主要训练于 F20，其他楼层的建议质量可能不同。

服务仅监听本机 `127.0.0.1:8876`，使用 CPU 两线程；不修改原版安装包。关闭游戏后服务保持驻留以便下次快速启动。`server-error.log` 保存服务错误。`launch.ps1 -CheckOnly` 仅检查或启动服务，不打开游戏。

配置文件 `client-config.json` 中指定本机 Python、游戏路径和端口。Python 需要兼容当前权重的 PyTorch 等训练依赖；此部署使用本机现有环境。

## 从仓库部署到另一台 Windows 设备

先按仓库根目录说明安装 Python 依赖并安装正版游戏。在仓库根目录执行以下 PowerShell 命令，将 `--checkpoint` 改为希望固定使用的权重文件：

```powershell
python lbal-client/deploy.py `
  --checkpoint "training-artifacts/ppo-f20-lambda099-20261209/best.pt" `
  --destination "work/client-advisor" `
  --game-exe "D:/SteamLibrary/steamapps/common/Luck be a Landlord/Luck be a Landlord.exe"
powershell -NoProfile -ExecutionPolicy Bypass -File work/client-advisor/launch.ps1 -CheckOnly
.\work\client-advisor\launch.cmd
```

部署会复制指定权重、推理所需源码和资源目录表，并生成本机路径配置。仓库中的 `best.pt` 可能已被后续备份更新；部署后的版本以 `model/manifest.json` 为准。上述 u2466 是首次本机部署的版本，并非部署脚本强制指定的版本。

`--destination` 必须是未部署过的新目录；脚本拒绝覆盖已有固定权重。日后更新时，先关闭游戏与旧推理服务，再指定新的权重和部署目录。测试部署可通过 `--port 8877` 与现有服务并存。

验证记录：原版 v1.2.24 的独立测试存档中已跑通选符号、消耗重掷令牌后刷新、选物品、删除提示，以及面板折叠/展开；检查了动作集合、概率归一化、百分比一位小数及权重校验。本功能不包含游戏资源或玩家存档。
## 客户端状态读取回归检查

`check_native_snapshot.gd` 用于验证：带有待加入符号的存档能正常输出建议，随后切换为囤货魔咒的强制选牌状态仍能输出合法、归一化的概率且不含跳过。需要先将测试用存档副本放入 `%APPDATA%/RentZero-Advisor-Test`，并启动本地推理服务。测试会修改这个独立测试目录；不会写入玩家正式存档。没有待加入符号的测试存档会明确失败。

```powershell
& "D:/SteamLibrary/steamapps/common/Luck be a Landlord/Luck be a Landlord.exe" --no-window --script "F:/path/to/RentZero/lbal-client/check_native_snapshot.gd" --advisor-test --advisor-port=8876
```

2026-12-09 修复：原版 `icon_types_to_be_added` 是符号 ID 字符串数组，不能当字典读取。待加入符号按原版初始化字段与永久加成编码；同时保护场景切换期间的节点读取，并在过期响应被丢弃后允许重新请求。独立存档回归通过（1 个待加入符号，强制选牌输出 4 个合法动作），另通过场景重载检查。

## 交租后提示延迟修复（2026-12-10）

原版把已经结算的金币变化放入 `Coins.queued_increase`，再逐帧更新显示余额。旧提示脚本要求该队列完全归零，大额交租后即使卡牌已可选也会长时间显示等待动画。

现在只在符号/物品候选已激活且面板稳定时，使用 `coins + queued_increase` 作为已结算余额，不等待金币数字滚动。Coin Sum 尚未转入显示队列、符号效果、旋转、房东动画与血量结算仍阻止建议。不会修改游戏余额或动画速度。

隔离存档测试：扣除1000金币后，旧逻辑等待超过10秒仍被阻挡；修复后约0.58秒收到建议，模型计算约5.7毫秒，数字滚动期间编码余额始终为9000。普通选牌、重掷、物品、删除提示回归通过。仅更新客户端脚本，固定模型不变。

`check_draft_latency.gd` 在 `--advisor-test` 独立存档中创建测试局，检查大额扣款、稳定余额、效果等待和待加入符号永久加成，结果写入测试存档目录的 `advisor-latency-check.json`。必须提供测试配置/存档副本和运行中的推理服务；不要用玩家正式存档运行测试。

2026-12-10 本机显式更新：固定权重切换为本机 u3216，开发集50.0%，同组新种子500场48.0%。该变更只更新本机部署；其他设备仍以自己的 model/manifest.json 为准，不自动跟随训练更新。

## 控件提示回归检查

`check_inline_ui.gd --advisor-test` 在隔离存档创建测试局，检查选符号、重掷、选物品、旋转和移除五个界面；校验概率对应卡牌、角标在卡框内部、鼠标穿透、F6 和效果动画时清除旧建议。结果写入测试目录 `inline-check.json`，截图为 `client-*.png`。需要原版游戏与运行中的提示服务。
