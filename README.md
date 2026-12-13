# Tank Trouble 车手训练

用一套 `TacticalDriver` 从零训练离线游戏车手。经典和道具模式共用权重。最终 ONNX 包含完整动作评分，输入 `board[1,699]`，输出 `actions[1,18]`，合约为 `tank-trouble.board699.actions18`。游戏只接收油门、转向和发射动作。

## 运行

需要 Python 3.12、Godot 4.7.2 .NET、.NET SDK 11 和配套 Tank-Trouble 源码。建议安装 uv，启动脚本用 `uv run --locked` 读取锁定的依赖。找不到 uv 时脚本使用本地虚拟环境和 requirements.txt。

在训练仓库根目录运行。Windows PowerShell 示例：

```powershell
.\train.cmd --quick --workers 2
.\train.cmd
```

第一条用小样本贯通所有阶段，仅用于检查环境。第二条独立启动完整训练。macOS 或 Linux 用 `./train.sh`，参数相同。也可以在已安装依赖的环境里执行 `python train.py --help`。

脚本查找同级的 Tank-Trouble，或同一 Documents 下 Development 里的 Tank-Trouble。找不到游戏或引擎时，用 `--game` 指定含 TankGame.csproj 的目录，用 `--godot` 指定 .NET 版可执行文件。也可设置环境变量 GAME 和 GODOT。

每次运行在 `runs/YYYYMMDD-HHMMSS/` 新建目录。可用 `--run` 指定一个尚不存在的目录。训练器在临时游戏副本中构建、导入和采样，结束时移除副本。原游戏仓库保持不变。

## 训练流程

| 阶段 | 默认预算 | 训练内容 |
| --- | --- | --- |
| 常规 | 每场景 120 场 | 规则示范 24 轮，混合纠偏 16 轮，在线 PPO 两轮 |
| 道具 | 每场景 140 场 | 道具示范、纠偏、隔条保留的常规样本和散射配对结果，模仿 14 轮，在线 PPO 一轮 |
| 守点 | 每轮 4 组，每组 100 场 | 单网络加 BankShots 评分，强度 1.7，用该策略重新采样并更新两轮 |
| 导出 | 一份可部署模型 | 使用同一网络加 ReturnDriver 完整评分，强度 1.7，自返弹规避强度 9 |
| 评估 | 每模式 48 对种子 | 游戏原生 Rollouts，经典和道具各换边测试，先到 5 分，每场最多 40 回合 |

每个阶段直接继承上一阶段的神经参数。固定使用道具 PPO 第一轮和守点第二轮的结果。无需预先下载模型、手动接力或选择候选。自返弹规避只参与部署评分。训练重新生成示范与纠偏样本，历史实验目录不参与运行。

`--quick` 将每组采样减到 2 场，每次模仿减到 1 轮，每模式评估 1 对种子。它保留全部 PPO 更新阶段。用 `--workers` 设置并行进程上限，默认 4。用 `--seed` 设置起始种子，默认 181000000。评估从起始种子加 500000 开始。不同平台或不同游戏版本可能出现比分差异。

## 导出与复测

将运行目录根部的 **driver.onnx** 导入游戏。该目录的 driver.pt 保存完整 PyTorch 状态，config.json 记录参数，summary.json 记录两个模式的胜负平与 ONNX 摘要。阶段目录含采样模型、二进制样本、任务和日志。中间模型的评分配置与最终导出可能不同。

已有 ONNX 可直接复测，默认对手为困难规则电脑。通过 `--opponent` 指定另一份 ONNX，仅影响评估。以下路径需换成实际文件：

```powershell
.\train.cmd --eval-only runs/example/driver.onnx --pairs 8
.\train.cmd --eval-only runs/example/driver.onnx --opponent models/opponent.onnx --pairs 8
```

`--pairs` 指每种模式的种子数。两个座位各打一场。逐批结果在 evaluation 目录。构建和导入失败时查看 build.log、import.log。每批的 .exit 保存 Godot 退出码。遇到已知 Windows 异常退出码 0xC000001D 或 0xC0000005 时，程序会核对场数、种子、座位、比分以及采样记录完整性，校验通过后告警并保留结果。其他异常或数据不完整时运行中止。

## 代码位置

- [train.py](train.py) 统一入口、训练顺序和评估。[curriculum.py](curriculum.py) 管理游戏副本、场景和采样。
- [learning.py](learning.py) 实现模仿和 PPO。[tactics.py](tactics.py) 定义共享网络。
- [bank_shots.py](bank_shots.py) 和 [self_return.py](self_return.py) 实现动作评分。[policy.py](policy.py) 定义记录格式、导出和 ONNX 检查。
- [godot/](godot/) 存放训练副本专用的场景和规则示范逻辑。
