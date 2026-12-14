# 评估与发布

评估新车手时，先决定谁和谁比赛。让新旧车手直接交手，能看出它们相遇时谁赢得更多。想知道换上新车手后，对同一个对手的胜率变了多少，则需要让两个车手分别上场。

## 直接交手

用 `.\train.cmd list` 查找模型，把示例里的路径换成本机文件。第一条命令让新车手挑战困难电脑，第二条让它挑战旧车手。

```powershell
.\train.cmd eval runs/example/driver.onnx --pairs 8
.\train.cmd eval runs/example/driver.onnx --opponent models/baseline.onnx --pairs 8
```

`--pairs 8` 表示每种模式用 8 张地图。每张地图打两场，第二场交换出生位。经典、道具各 16 场，每条命令共打 32 场。

## 同图对照

```powershell
.\train.cmd compare runs/example/driver.onnx models/baseline.onnx --pairs 8 --json
```

这次新旧车手各打 32 场，共 64 场。两者都挑战困难电脑，使用相同的地图和出生位。若要改为共同挑战第三个车手，在命令末尾加 `--opponent models/opponent.onnx`。

结果文件 `summary.json` 按模式列出胜负平。胜率等于胜场除以总场数，平局也计入分母。`delta_pp` 取第一个模型的胜率减去第二个模型的胜率。例如在经典模式里，新车手赢了 12 场，旧车手赢了 10 场，各打 16 场，差值就是 +12.5 个百分点。

## 复测条件

[评估器](../runner.py) 调用游戏原生的 `training/Rollouts.tscn`。两辆车参赛，每回合限时 90 秒，先到 5 分获胜，一场最多打 40 回合。首张地图的种子等于 `--seed` 加 500000，随后逐张加 1。地图尺寸随种子变化。

正式复测要留出一组没参与训练和调参的种子。固定游戏提交、硬件、引擎、对手和比赛规则。不同平台即使用了相同种子，比分也可能不同。

逐批记录放在 `evaluation/`。做同图对照时，分别查看 `candidate/` 和 `baseline/`，按模式、种子和座位配对。检查对手文件的 SHA-256、场数和[异常退出记录](TRAINING.md)，再从原始比分重算胜率。

命令行只给出这批比赛的胜率和差值。要估计地图选择带来的不确定性，可按种子重采样，每次一起取出两名车手在该图两个座位上的结果。这样得到的区间只描述地图差异。要判断从零训练能否稳定复现，还需要用不同训练种子各训练一次。

## 车手行为对照

修改动作评分或训练场景后，在相同地图上对照旧车手。除胜率外，单独报告命中敌车的炮弹比例、五发在场且冷却结束的时间占比、禁用开火时面对相同来弹的一秒存活率，以及每百回合自伤次数。注明是否计入护盾和散射，区分自己的回弹和对手来弹。

逐场比分无法还原这些指标。需要跟踪弹道时，在隔离副本里补录，并核对重放比分。五发全未命中可能包含封路和预判射击，不能仅凭命中率判定射击无效。

## 正式发布条件

正式 Release 要让读者按正文提供的步骤，从两个指定的源码版本重新训练，得到与附件逐字节相同的 `driver.onnx`。发布者先在干净环境里照正文独立复训一次。原始导出、独立复训和待上传附件的 SHA-256 必须一致。只在实际验证过的环境范围内声明可复现。

若复训摘要不同，先保留两次运行的记录，排查代码、依赖、样本和导出过程。即使两次胜率相同，也不能判定模型相同。复训未完成、文件不一致或材料不全时，保留为草稿。不同种子的训练用于检验稳定性，另行报告。

发布前还要在游戏里导入准备上传的文件，按[模型合约](ONNX_CONTRACT.md)检查输入输出，并在经典和道具模式各完成比赛。把直接交手、同图对照和真人试玩分开写。没有测过的项目写明「未测」。常规比赛摘要不能证明守点、躲弹或自伤表现。

## 复训记录

1. 开始训练前，在训练仓库和游戏仓库分别运行 `git rev-parse HEAD` 和 `git status --porcelain=v1 --untracked-files=all`。记录完整提交号，确认读者能取得两个版本。若有影响结果的本地修改，先提交到可访问的版本，再从该版本重新训练。标签指向实际训练提交，不能用发布当天的分支名代替。
2. 保存[运行目录](TRAINING.md)的原始记录。`config.json` 里的 `trainer_commit`、`game_commit`、Python、PyTorch 和命令参数可供核对，但它不记录工作区差异，也没有列出全部超参数。按训练提交的 [runner.py](../runner.py)、[learning.py](../learning.py) 和[训练机制](MECHANISM.md)补齐阶段安排、学习率和导出设置，按各阶段 `ppo.json` 填写实际更新轮数。
3. 依照拟发布的命令重新检出两份源码，按记录恢复依赖，在新的输出目录从零训练。不得复用第一次的模型、样本或中间权重。保留两次运行的 `config.json`、`summary.json` 和阶段日志。检查异常退出和逐场成绩，记录重跑范围。
4. 按下例核对文件。将三个路径替换为本次原始训练、独立复训和待上传附件的实际路径。两份训练摘要中的 `sha256` 也应与文件一致。

```powershell
$ErrorActionPreference = 'Stop'
$files = 'runs/original/driver.onnx', 'runs/repeat/driver.onnx', 'release/driver.onnx'
$hashes = Get-FileHash -LiteralPath $files -Algorithm SHA256
$hashes | Format-List Path, Hash
if ($hashes.Count -ne 3 -or @($hashes.Hash | Sort-Object -Unique).Count -ne 1) {
    throw '模型文件不一致，停止发布。'
}
```

## Release 正文模板

把下面各项填进 GitHub Release 正文。读者应能直接复制命令，只需替换本机安装路径。正文写明实际数值，包括沿用的默认值。附件可以补充记录，不能代替正文。命令中的路径、可选参数和依赖安装方式按实际运行修改。

````markdown
## 本版模型

<版本号、主要变化、适用的游戏版本、ONNX 合约、已知限制>

## 源码和环境

- 训练仓库 <完整提交链接和 40 位提交号>，游戏仓库 <完整提交链接和 40 位提交号>。两份源码的工作区状态为 <实际状态>。
- <操作系统版本、架构、处理器、计算设备、线程数及影响结果的环境变量>
- <Godot .NET 完整版本、.NET SDK、Python、依赖管理工具及版本>
- <锁文件路径与 SHA-256、PyTorch、NumPy、ONNX、ONNX Runtime 的实际版本>

## 训练参数

- <初始化方式、基础种子、各阶段种子范围或偏移、并行进程数、单批超时>
- <常规、道具、散射对照和守点各阶段的顺序、每批场数、批数、模仿轮数>
- <各阶段优化器、学习率、批大小、PPO 轮数、KL 早停阈值或关闭、实际更新轮数>
- <最终权重选自哪一轮、射击评分、弹药占用代价、来弹预测时长和规避强度>
- <外部输入的下载链接与 SHA-256，无外部输入时写明>

## 独立复训

在空目录中运行。<说明环境安装步骤、Godot 路径及可选对手文件的准备方法>

```powershell
git clone https://github.com/Consciencieux/Tank-Trouble.git
git clone https://github.com/Consciencieux/shooting-policies.git
git -C Tank-Trouble checkout --detach <游戏提交>
git -C shooting-policies checkout --detach <训练提交>
Set-Location shooting-policies
$env:GODOT = '<Godot .NET 可执行文件路径>'
.\train.cmd train --game ../Tank-Trouble --godot "$env:GODOT" --seed <种子> --workers <并行数> --timeout <秒> --pairs <地图数> --run runs/repeat
Get-FileHash runs/repeat/driver.onnx -Algorithm SHA256 | Format-List
```

<写明是否启用 --target-kl 和 --opponent，启用时将实参补进上面的命令。>
附件 `driver.onnx` 为 <字节数> 字节，SHA-256 为 `<完整摘要>`。
原始导出 SHA-256 为 `<完整摘要>`，独立复训 SHA-256 为 `<完整摘要>`。<核对结果和适用环境>

## 评估与试玩

<复测命令、游戏提交、对手版本与摘要、留出种子范围、换位规则、每种模式的胜负平和胜率、异常及重跑结果>
<经典和道具模式的导入试玩结果、真人测试情况、尚未验证的项目>
````

## 版本和附件

版本号沿用 `vMAJOR.MINOR.PATCH`。合约或架构发生不兼容变化时考虑主版本，兼容的训练策略升级考虑次版本，小幅修正考虑补丁版本。

将最终 `driver.onnx` 单独上传。另附两次运行的配置、摘要、依赖版本清单和复测记录，公开前清除个人路径等无关信息。训练样本留在本地，模型权重不提交到 Git。当前命令行不自动打包或发布。
