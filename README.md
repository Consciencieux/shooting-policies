# Tank Trouble 神经网络车手

训练得到的车手写在 `models/<完成时间>/driver.onnx`。在 Tank Trouble 开局页把一个位置设为「电脑」，难度选「AI」，再点「导入 ONNX」选择该文件，即可与它对局。

## 训练

准备好 Tank Trouble 源码、.NET 11 SDK 和 Godot 4.7.2 .NET 编辑器。在本仓库运行对应平台的脚本即可开始训练。

```sh
./train.sh
```

```cmd
train.cmd
```

脚本优先使用 uv，按 `uv.lock` 准备 Python 3.12 和依赖，再构建游戏、导入资源并启动训练。没有安装 uv 时，脚本用本机 Python 3.12 创建虚拟环境，通过 pip 安装依赖。默认输出到 `runs/pilot/`。

不带训练参数时，脚本先打开选择面板。方向键换行和换选项，回车开始，Esc 取消。没有终端时改为输入「行号 选项号」。

面板可以选择训练或只评估、每组场数、PPO 轮数，以及留出评估时的电脑数量。训练采样仍是四组对局，不随评估人数改变。留出配对数仍是脚本传入的 `--pairs 48`。

运行目录里如果有尚未达到设定轮数的 `iter-*/resume.pt`，开始前会询问接着训练还是重新开始。写了 `--iterations`、`--matches`、`--players`、`--pairs` 或 `--pairs-per-job` 时也会先询问，但不再打开选择面板。`--resume`、`--eval-only`、`--init` 和 `--demo` 直接按命令运行。`--run`、`--game`、`--godot`、`--seed`、`--workers` 和 `--timeout` 仍会打开面板。

脚本会寻找同级的 `Tank-Trouble`，也支持训练仓库在 `Documents/Research/`、游戏在 `Documents/Development/` 的布局。其他位置可直接传 `--game` 和 `--godot`，也可以设置环境变量 `GAME` 和 `GODOT`。例如：

```cmd
train.cmd --game "D:\Games\Tank-Trouble" --godot "D:\Godot\Godot_mono_console.exe" --run runs/next
```

直接用 uv 启动同样的训练可执行 `uv run --locked python train.py --prepare-game --pairs 48`。这条命令不打开面板；要打开面板可加上 `--choose`。下列示例中的训练参数也可以传给两个脚本。

1. 四组各 64 场示范覆盖三种地图尺寸、道具开关、不同难度和人数。示范车手演示走迷宫、倒车避弹、驶向道具和开火。网络先用这些动作做监督学习。
2. 用网络开车，记录它实际开到的位置，让示范车手给这些局面标注动作，再训练一次。训练器保留这个模型作为第一个候选。
3. 每轮 PPO 用当前策略采样按键，对阵规则电脑和历史模型。每回合胜、负、平的奖励分别为 +1、−1、0。用 GAE 估计优势，以裁剪策略更新和价值损失训练网络。
4. 在独立的选模种子上打先到五分的比赛，以经典和道具两种模式中较低的胜率选择模型。最后在另一组留出种子上交换座位复测。可导入游戏的是当次写入 `models/` 的 `driver.onnx`，每轮候选保存在对应的 `iter-*/driver.onnx`。

训练时终端按阶段刷新进度，包括准备游戏、四组对局、模仿、策略更新、选模和留出评估。每一组对局的计数来自游戏写下的 `Output.progress`，内容是已完成场数和总场数。评估的完整统计仍写在对应目录的 `summary.json`。游戏侧还没有这行输出时，该组进度会在进程结束时一次跳满；带 `--prepare-game` 重新编译后，进度会随每一场前进。

中断后，在相同的运行目录恢复训练，例如 `./train.sh --run runs/pilot --resume runs/pilot/iter-003/resume.pt`。单独评估使用 `./train.sh --run runs/eval --eval-only models/2026-12-07_141324/driver.onnx`，把路径换成运行目录 `published` 文件里记录的那一次。Windows 将 `./train.sh` 换成 `train.cmd`。可增加 `--players 3` 或 `--players 4` 对阵多台困难电脑。双人评估交换两个出生位置。加 `--hide-items` 会在模型输入里遮去地面道具，场内仍按原规则生成和拾取道具。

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

训练器可在单机离线比赛，部署游戏只需要 ONNX 文件。以当前选中的权重开始新一轮 PPO，可用 `./train.sh --run runs/next --init runs/pilot/best.pt --seed 1103`。

留出评估结束后，选中的车手写入 `models/<完成时间>/driver.onnx`。目录名形如 `2026-12-07_141324`，同一秒内再次完成会加 `_2`。同目录的 `summary.json` 是这次留出评估的结果。运行目录里的 `published` 记录这次编号。写入时先放在临时目录，核对合约和输出形状后再换入。已有的发布目录不会被覆盖。Git 忽略 `models/`。开局页显示的名称就是这个时间编号。
