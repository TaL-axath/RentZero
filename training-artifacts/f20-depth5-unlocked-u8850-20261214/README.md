# F20 五层解禁矿石 · u8850

本目录保存 2026-12-14 的本机客户端固定版本。它从另一台设备的禁矿 u7700 恢复后开放矿石继续训练。相同轮号的禁矿实验单独保存在 [nomine 目录](../f20-depth5-nomine-20261214/)。

| 文件 | 用途 |
|---|---|
| `u8850.pt` | 原始主网断点，含优化器、训练计数和冻结棋盘网络 |
| `board-step1950.pt` | 与内嵌棋盘参数相同的独立模型，另含小网络优化器 |
| `manifest.json` | 两个文件的 SHA-256 以及嵌入式权重的校验值 |
| `evaluation.json` | F20 固定 1,000 局贪心评测，551 局通关，含种子及符号选取率 |
| `board-evaluation.json` | 棋盘增收的独立对照，衡量当次旋转 |
| `config.json` | 面向新机器的续训配置，默认使用 Python 编码器 |

## 从仓库根目录继续训练

安装与设备匹配的 PyTorch 及根目录依赖。下列命令使用 CUDA，在新目录从 u8851 继续。模型文件保留快照时的配置，外部配置将上限扩至 10,000 轮，启用后续验证过的变长注意力，并保留每 50 轮 1,000 局的后台评测。看板在另一个终端启动。

```powershell
$bundle = "training-artifacts/f20-depth5-unlocked-u8850-20261214"
python lbal-training/train.py --config "$bundle/config.json" --resume "$bundle/u8850.pt" --run f20-unlocked-local
python lbal-training/dashboard.py --port 8773
```

再次续训时将 `--resume` 指向 `lbal-training/runs/f20-unlocked-local/latest.pt`。默认配置使用 64 个环境、16 个采样进程、4 个评测进程，可按硬件调整。若要启用本地编译加速，先运行 `python lbal-training/build_native_hotspots.py`，再将配置副本中的 `native_hotspots` 设为 `true`。详见 [PPO 批处理与兼容性](../../lbal-training/LOGICAL_PPO.md)。

## 验证与部署

```powershell
python lbal-training/check_board_refresh.py "$bundle/u8850.pt"
python lbal-training/check_lean_state.py "$bundle/config.json"
python lbal-training/check_packed_encoder.py
python lbal-client/deploy.py --checkpoint "$bundle/u8850.pt" --destination work/client-advisor --game-exe "D:/SteamLibrary/steamapps/common/Luck be a Landlord/Luck be a Landlord.exe"
```

按实际安装位置修改游戏路径，选用空的部署目录，再按[客户端说明](../../lbal-client/README.md)设置 Steam 启动选项。部署后固定权重，关闭游戏会退出本机推理服务。无需另行安装小网络文件。
