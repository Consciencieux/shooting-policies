# 评估与发布

[返回首页](../README.md) · [训练指南](TRAINING.md) · [ONNX 合约](ONNX_CONTRACT.md)

## 选对评估方式

示例中的模型路径需要换成本地文件，可先用 `.\train.cmd list` 查找。

```powershell
.\train.cmd eval runs/example/driver.onnx --pairs 8
.\train.cmd eval runs/example/driver.onnx --opponent models/baseline.onnx --pairs 8
.\train.cmd compare runs/example/driver.onnx models/baseline.onnx --pairs 8 --json
```

| 问题 | 任务 | 每模式 8 张图的总场数 |
| --- | --- | ---: |
| A 能否打赢困难电脑 | `eval A` | 32 |
| A 和 B 谁在直接交手中获胜 | `eval A --opponent B` | 32 |
| A 和 B 谁对困难电脑表现更好 | `compare A B` | 64 |
| A 和 B 谁对共同对手 C 表现更好 | `compare A B --opponent C` | 64 |

[评估器](../runner.py) 使用游戏原生 `training/Rollouts.tscn`。经典和道具各自对同一组种子换边。每个模型总场数为 `4 × pairs`。首个评估种子为 `--seed + 500000`，此后逐一递增。两人对战，地图尺寸随种子变化，每回合 90 秒，先到 5 分，最多 40 回合。

## 复核结果

- `summary.json` 中的胜率为胜场数除以总场数，平局计入分母。`compare` 的 `delta_pp` 是待测模型减参照模型的胜率差，单位为百分点。两个模式分别报告。
- 逐批数据在 `evaluation/`。同图对照分别写入 `candidate/` 和 `baseline/`。按模式、种子和座位配对，核对对手摘要、实际场数及异常退出记录。详见[输出与排错](TRAINING.md)。
- 正式复测选用独立于训练和调参的地图。固定游戏提交、硬件、引擎、对手与规则。需要区间估计时按种子成组重采样，同一地图两个座位一起抽取。当前 CLI 只给出点估计。
- 直接交手、共同对手和真人体验分开报告。小样本、单次训练结果都不足以证明跨种子稳定。需要自伤和躲避专项数据时要单独记录，普通比赛摘要没有这些指标。

## 发布前准备

当前工具负责本地评估。是否晋级、版本号和发布操作由维护者决定。历史流程的固定点位、躲弹专项和自动打包不在当前 CLI 中，不能从普通胜率推断这些检查已通过。

1. 用完整训练产物核对[模型合约](ONNX_CONTRACT.md)，在游戏里实际导入，并在经典和道具模式下完成比赛。
2. 记录训练与游戏代码版本、环境、种子、对手、命令和结果。检查 `config.json` 中的提交号是否对应实际源码。若使用未提交的快照，另存源码清单与摘要。
3. 保留最终 `driver.onnx`、SHA-256、复测结果和已知限制。PowerShell 可执行 `Get-FileHash runs/example/driver.onnx -Algorithm SHA256`。模型文件作为发布附件，训练样本留在本地。
4. 沿用 `vMAJOR.MINOR.PATCH`。不兼容的合约或架构变更考虑主版本，兼容的训练策略升级考虑次版本，小幅修正考虑补丁版本。发布标签应指向实际训练源码对应的提交。
