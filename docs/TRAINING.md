# 训练流程与预设档位

## 预设档位

所有训练任务共用 `tankdriver/experiment.py` 中的三档预算：

| 档位 | PPO 轮数 | 每组场数 | 用途 |
| --- | ---: | ---: | --- |
| `quick` | 4 | 16 场 | 冒烟检查采样、更新与导出链路（不可用于发版） |
| `standard` | 8 | 32 场 | 同架构强权重接力训练（日常发版默认） |
| `scratch` | 16 | 64 场 | 从随机权重开始，重新采集示范并进入 PPO |

## 常用运行方式

```sh
# 1. 打开交互式选择面板（不带训练参数时触发）
./train.sh

# 2. 从零重训（scratch）
./train.sh --preset scratch --run runs/first-clean

# 3. 同架构接力训练（standard）
./train.sh --preset standard --init baselines/v0.1/driver.pt --run runs/relay

# 4. 断点恢复（沿用原目录 metadata.json 中的种子与环境）
./train.sh --resume runs/relay/iter-003/resume.pt
```

- 接力训练默认会把 `--init` 同目录的 `driver.onnx` 纳入对手池并与历史快照轮换，也可通过 `--archive` 显式指定固定对手。
- 若需单独运行专项训练，可通过模块方式调用：
  - 两阶段课程：`./train.sh --curriculum --preset scratch --run runs/guard-and-items`
  - 静止守点续训：`uv run --locked python -m tankdriver.tasks.guard_finetune --weights path/to/driver.pt --run runs/guard-tuning`
  - 自身反弹弹续训：`uv run --locked python -m tankdriver.tasks.return_finetune --weights path/to/driver.pt --previous path/to/driver.onnx --run runs/return-tuning`
- 快速对阵游戏电脑（结果写入 `diagnostic/`）：可通过 `--eval-only`、`--players`、`--pairs` 调整。

## 过程与溯源记录

- 训练启动时会在运行目录生成 `metadata.json`，记录训练仓库与游戏仓库的 Git 提交与工作区状态、Python/PyTorch/Godot/.NET 版本、实际参数与外部权重 SHA-256。
- 每轮 PPO 在对应目录写入 `ppo.json`（记录实际采样步数与优化器更新次数），最终选中的模型保存在 `runs/<运行目录>/candidate/`（包含 `driver.onnx`、`driver.pt` 与更新后的 `metadata.json`）。
