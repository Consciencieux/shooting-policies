# 训练指南

## 指定游戏和引擎

准备好[运行环境](../README.md)后，先检查两个路径。游戏目录里应当能直接看到 `TankGame.csproj`。Godot 路径要指向 .NET 版的可执行文件。

训练器先找与本仓库同级的 `Tank-Trouble`，再从本仓库的上两级目录查找 `Development/Tank-Trouble`。它会在系统路径中查找 `godot`，也会检查 Windows 和 macOS 的常见安装位置。

如果程序找不到游戏或引擎，可以用 `--game` 或 `--godot` 单独指定。也可以在 PowerShell 中设置环境变量，供本次会话里的多次运行共用。请把示例路径换成本机路径。

```powershell
$env:GAME = 'D:\Documents\Development\Tank-Trouble'
$env:GODOT = 'D:\Tools\Godot\Godot_mono_console.exe'
.\train.cmd train --quick
```

## 菜单和命令

运行 `.\train.cmd` 打开菜单。Windows 终端支持方向键或数字选择，普通文本终端输入编号。选择模型时，可以输入列表编号，也可以粘贴 ONNX 路径。

确认页会显示预计评估场数和下次可直接使用的命令。按回车开始，按 `m` 修改地图数、并行进程数或种子，按 `b` 返回菜单，按 `q` 退出。

| 任务 | PowerShell 命令 |
| --- | --- |
| 检查构建、采样、导出和评估 | `.\train.cmd train --quick` |
| 从零训练并评估最终模型 | `.\train.cmd train` |
| 找到已有模型的路径 | `.\train.cmd list` |
| 评估一个模型或对照两个模型 | [`eval` 和 `compare` 的用法](RELEASE.md) |
| 查看命令帮助 | `.\train.cmd --help` |

脚本里直接写出任务名即可跳过菜单。无参数启动时，如果输入、输出或错误流有一项被重定向，程序只显示帮助。旧脚本里的 `--quick` 和 `--eval-only 文件` 仍可用。

下面的命令把模型路径读入 PowerShell 变量。`--no-input` 禁用交互，`--json` 让标准输出只包含 JSON。进度和报错仍写到标准错误流。

```powershell
$models = .\train.cmd list --no-input --json | ConvertFrom-Json
```

## 运行参数

| 参数 | 作用与默认值 |
| --- | --- |
| `--run 路径` | 默认新建 `runs/YYYYMMDD-HHMMSS/`。自选目录必须位于游戏目录之外，且尚未创建 |
| `-j N` 或 `--workers N` | 最多同时运行 N 个 Godot 进程，默认 4 |
| `--timeout 秒` | 单批游戏进程的时限，默认 3600 秒 |
| `--seed N` | 基础种子，默认 181000000。计算[评估种子](RELEASE.md)时还要加上固定偏移 |
| `--pairs N` | 每种模式使用的评估地图数，默认 48，快速检查默认 1 |
| `--opponent 文件` | 用指定 ONNX 替换评估时的困难电脑，训练陪练保持不变 |
| `--target-kl 数值` | 允许提前结束当前批次的 [PPO 更新](MECHANISM.md)，默认关闭 |

## 查找模型和记录

训练和评估各自在系统临时目录下创建一个 `shooting-policies-*` 文件夹。程序在那里构建游戏、导入资源，退出时清理副本。终端开头打印的输出目录会保留，供复测和排错。

| 要查的内容 | 输出目录中的位置 |
| --- | --- |
| 最终模型和 PyTorch 状态 | 完整训练目录根部的 `driver.onnx` 和 `driver.pt` |
| 参数、Python 与 PyTorch 版本、可读取的两个仓库提交号 | `config.json` |
| 训练中每轮策略的变化 | 各在线训练阶段的 `ppo.json` |
| 两种模式的胜负平、模型摘要和逐场记录 | `summary.json` 和 `evaluation/` |
| 构建和资源导入过程 | `build.log` 和 `import.log` |
| 某批任务的参数、进程输出、引擎日志和退出码 | 文件名相同的 `.job`、`.log`、`.engine.log`、`.exit` |

## 运行中断或编辑器报错

训练中断后，当前入口无法从某个阶段续跑。如果最终模型已经导出，只有评估没完成，可以用 [`eval`](RELEASE.md) 在新目录里补测。

Windows 上偶尔会出现 Godot 已写完比分、退出码却为 `0xC000001D` 或 `0xC0000005` 的情况。训练器会核对场数、种子、座位和比分。采样任务还会检查二进制记录长度和终止标记。通过检查的结果会保留，并附带警告。其他异常退出或数据不完整会中止运行。正式复测时，保留原始日志，按相同参数重跑异常批次并逐场核对。

如果 VS Code 报 `MSB3202`，先看缺失文件的路径。早期版本把游戏副本放在 `runs/` 下，编辑器可能还在尝试加载已经清理的项目。[工作区设置](../.vscode/settings.json) 已排除这里的 C# 工程和解决方案文件。若旧项目仍在编辑器中，等终端任务结束后再执行 `Developer: Reload Window`。
