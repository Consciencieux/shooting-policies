# Tank Trouble 神经网络车手

在 Tank Trouble 开局页把一个位置设为「电脑」，难度选「AI」，再点「导入 ONNX」选择 `driver.onnx`。训练出的候选在 `runs/<运行目录>/candidate/`，也可以从本地 `models/` 导入已保存的模型。

## 训练

准备 Tank Trouble 源码、.NET 11 SDK 和 Godot 4.7.2 .NET 编辑器。在仓库根目录运行 `./train.sh`，Windows 用 `train.cmd`。脚本优先通过 uv 按 `uv.lock` 准备 Python 3.12 和依赖。没有 uv 时，用本机 Python 3.12 创建虚拟环境并通过 pip 安装。

| 档位 | PPO 轮数 | 每个采样组 | 用途 |
| --- | ---: | ---: | --- |
| `quick` | 4 | 16 场 | 检查采样、模型更新和导出 |
| `standard` | 8 | 32 场 | 从训练好的同架构权重接力 |
| `scratch` | 16 | 64 场 | 从随机权重开始，重新采集示范和纠偏样本 |

```sh
./train.sh --preset scratch --run runs/first-clean
./train.sh --preset standard --init baselines/v0.1/driver.pt --run runs/relay
```

接力训练默认把 `--init` 旁边的同名 ONNX 加入对手池，与历史快照轮换，并作为逐轮选模的两车对手。可用 `--archive` 指定另一份固定对手。正式模型的路径由调用者提供。使用不同网络的权重时，加载失败并报告参数不匹配。已有同次运行的检查点，可用 `--resume runs/relay/iter-003/resume.pt` 在原运行目录继续。

不带训练参数时打开选择面板，方向键切换选项、回车开始，Esc 取消，也可在非交互终端输入「行号 选项号」。面板可选冒烟、从零重训，或快速测试现有车手。快速测试对阵游戏电脑，可用 `--eval-only`、`--players`、`--pairs` 调整，结果写到 `diagnostic/`。

脚本会寻找同级的 `Tank-Trouble`，也支持训练仓库在 `Documents/Research/`、游戏在 `Documents/Development/` 的布局。其他位置可传 `--game`、`--godot`，或设置 `GAME`、`GODOT`。

## 仓库结构

根目录只放启动脚本、依赖配置、文档，以及要给游戏用的训练场景。

```text
train.sh, train.cmd     准备运行环境并调用训练任务
godot/                  注入游戏临时副本的训练场景和 C# 规则
tankdriver/             训练器
  paths.py              仓库根、models 和 godot 的位置
  policy.py             网络、样本记录和 ONNX 导出
  experiment.py         档位预算、运行记录和模型来源
  arena.py              在游戏副本里跑对局并计分
  progress.py           终端进度
  panel.py              不带参数时的选择面板
  tactics.py            组合策略
  bank_shots.py         反弹弹几何
  self_return.py        自身回弹预测
  tasks/                可以直接运行的任务
    train.py            主训练、冒烟测试和旧模型评测
    curriculum.py       两阶段躲弹与道具课程
    benchmark.py        固定留出地图的正式复测
    guard_finetune.py   静止守点续训
    return_finetune.py  自身反弹弹续训
models/, runs/          模型和训练产物，Git 忽略
```

单独运行某个任务用 `uv run --locked python -m tankdriver.tasks.<任务>`，例如 `tankdriver.tasks.benchmark`。

### 专项训练

`--curriculum` 分两个阶段练躲弹、反蹲守和道具选择，两阶段各占档位的一半 PPO 轮数。`--resume-combat` 适用于已有对战阶段权重的接力。`guard_finetune.py` 从现有权重开始练静止守点，`return_finetune.py` 续训躲自己的反弹弹。两个续训脚本支持 `quick` 和 `standard`。

```sh
./train.sh --curriculum --preset scratch --run runs/guard-and-items
uv run --locked python -m tankdriver.tasks.guard_finetune --weights path/to/driver.pt --run runs/guard-tuning
uv run --locked python -m tankdriver.tasks.return_finetune --weights path/to/driver.pt --previous path/to/driver.onnx --run runs/return-tuning
```

代码内的奖励、网络和阶段任务由各训练方法定义。可以显式覆盖 `--matches`、`--iterations` 或专项轮数做实验。每轮的 `ppo.json` 保存实际使用的决策步数和优化器更新数。训练开始时，`metadata.json` 记录两个仓库的提交和工作区状态、环境版本、实际参数以及外部权重的 SHA-256。选模结果附到 `candidate/metadata.json`，同目录的 `driver.pt` 和 `driver.onnx` 对应同一候选。

## 正式复测

四条训练线的候选都使用同一个入口。复测在游戏源码的临时副本里构建并运行。

```sh
./train.sh --benchmark runs/first-clean/candidate/driver.onnx \
  --baseline baselines/v0.1/driver.onnx --run runs/first-clean-eval
```

每种对局场景固定 32 张留出地图，每张交换出生位，经典与道具分别打 64 场。对局用 90 秒回合，先到 5 分，最多 40 回合。另测直射、交叉来弹和自己的回弹，三组各 64 场，按来弹后 1 秒是否存活计分。报告写到 `heldout/summary.json`，包含种子、文件哈希、对手、胜平负、躲弹存活和每百回合自伤。

- 对冠军至少合计 68/128 胜，其中经典至少 32/64 胜。
- 守点和伏击在经典和道具的四组里分别至少 33/64 胜。
- 混合躲弹存活率至少持平，对同样的固定对手时，经典和道具的每百回合自伤分别不升高。

提供冠军时，任一门槛失败返回退出码 1。省略 `--baseline` 可测固定点位和躲弹，报告用于建立首版基线。报告的 `release_eligible` 同时要求训练和复测都有干净的 Git 来源，且候选来自 `standard` 或 `scratch`。训练和复测在本地生成产物。游戏仓库通过导入 ONNX 使用模型。

## 自定义 ONNX

使用单文件 CPU ONNX，建议采用本项目导出的 opset 17，最大 16 MiB。输入名 `board`，float32 形状为 `[1,699]`；输出名 `actions`，float32 形状为 `[1,18]`。批次维也可声明为动态。自定义 metadata 的 `contract` 设为 `tank-trouble.board699.actions18`，可选的 `name` 会显示在开局页。

| 输入区间（左闭右开） | 内容 |
| --- | --- |
| 0–40 | 自身速度、冷却、在场弹数、时间、持有道具，最近对手和道具的方位、可见性与路径，来弹、激光预览和移动空间 |
| 40–70 | 最多三辆对手车，每辆十项 |
| 70–190 | 最多二十颗场上炮弹，每颗六项 |
| 190–204 | 最多两件地面道具，每件七项 |
| 204–699 | 五层 9×11 迷宫，依次编码有效格和右、下、左、上出口 |

精确的顺序、方向、归一化与填充值由游戏 `src/policy/BoardObservation.cs` 定义。训练和正式游戏调用同一个编码器。游戏每四个物理帧取最大分数动作，油门和转向维持四帧，发射只在第一帧按下。动作编号为 `((油门 + 1) * 3 + 转向 + 1) * 2 + 发射`。油门依次为后退、松开、前进；转向依次为左、不转、右；发射取 0 或 1。拾取靠碰撞，散射和激光用同一个发射键，护盾和加速按游戏规则生效。
