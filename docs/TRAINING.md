# 训练指南

[返回首页](../README.md) · [训练机制](MECHANISM.md) · [评估与发布](RELEASE.md)

## 找到游戏与引擎

先按[首页](../README.md)准备环境。默认查找训练仓库同级的 `Tank-Trouble`，其次查找训练仓库上两级目录下的 `Development/Tank-Trouble`。启动器可通过系统路径找到 `godot`，也会尝试常见的 Windows 和 macOS 安装位置。

找不到时可传 `--game` 和 `--godot`，也可以在当前 PowerShell 会话中设置环境变量。下面的路径请换成本机实际位置。

```powershell
$env:GAME = 'D:\Documents\Development\Tank-Trouble'
$env:GODOT = 'D:\Tools\Godot\Godot_mono_console.exe'
.\train.cmd --help
```

`GAME` 指向含 `TankGame.csproj` 的目录。`--help` 只显示用法，运行快速检查才能验证构建、导入、采样和推理。

## 用菜单或脚本运行

不带参数进入菜单。Windows 交互终端可用方向键或数字选择，普通文本终端输入编号。模型可以按编号选择，也可粘贴文件路径。开始前会显示评估总场数和可复制的命令。按 `m` 改地图数、并行进程和种子，按 `b` 返回，按 `q` 退出。

| 任务 | 命令 | 用途 |
| --- | --- | --- |
| 快速检查 | `.\train.cmd train --quick` | 小预算跑通全部阶段 |
| 从零训练 | `.\train.cmd train` | 生成新模型，不需要旧权重 |
| 列出模型 | `.\train.cmd list` | 查找本地正式版、训练产物和实验试玩文件 |
| 评估与对照 | `eval`、`compare` | [如何选择对手与解读胜率](RELEASE.md) |

无参数且任一标准流被重定向时只显示帮助。自动化脚本请显式指定任务，可加 `--no-input`。`--json` 将机器可读结果写入标准输出，进度和错误写入标准错误。旧命令 `--quick` 和 `--eval-only 文件` 仍可用。

## 常用参数

| 参数 | 默认行为 |
| --- | --- |
| `--run 路径` | 使用 `runs/YYYYMMDD-HHMMSS/`。指定目录须尚不存在，且位于游戏目录之外 |
| `-j N` 或 `--workers N` | 最多并行运行 4 个 Godot 采样或评估进程 |
| `--timeout 秒` | 单批游戏进程超时为 3600 秒 |
| `--seed N` | 基础种子为 181000000。[评估种子](RELEASE.md)另有固定偏移 |
| `--pairs N` | 每种模式评估 48 张地图，快速检查默认 1 张 |
| `--opponent 文件` | 默认评估对手为困难电脑。指定 ONNX 只影响评估 |
| `--target-kl 数值` | 默认关闭。开启会改变 [PPO 更新](MECHANISM.md) |

## 输出与排错

训练器在临时副本中构建游戏、导入资源，结束时移除副本。每次运行独立保存结果。当前入口不支持断点恢复。已有最终模型时，可用 `eval` 单独补测。

| 文件 | 用途 |
| --- | --- |
| `config.json` | 参数、Python 和 PyTorch 版本、可获取的训练及游戏提交号 |
| `build.log`、`import.log` | 构建或资源导入失败时先查对应日志 |
| `driver.onnx`、`driver.pt` | 训练目录根部是部署模型和 PyTorch 状态。阶段目录里的采样模型可能使用不同评分 |
| `ppo.json` | 对应阶段每轮策略更新的诊断指标 |
| `summary.json`、`evaluation/` | 最终结果、模型摘要和逐批比赛记录 |
| `.job`、`.log`、`.engine.log`、`.exit` | 每批任务参数、进程输出、引擎日志和退出码 |

Windows 下若出现 `0xC000001D` 或 `0xC0000005`，程序会核对场数、种子、座位、比分及适用的采样记录。通过时发出警告并保留数据。其他异常退出或记录不完整会中止运行。正式复测时请保留异常现场，另行重放核对。
