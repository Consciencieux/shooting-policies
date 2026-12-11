# 训练流程与预设档位

## 预设档位

所有训练任务共用 `tankdriver/experiment.py` 中的三档预算：

| 档位 | PPO 轮数 | 每轮场数 | 用途 |
| --- | ---: | ---: | --- |
| `quick` | 6 | 32 场 | 冒烟检查采样、更新与导出链路（不可用于发版） |
| `standard` | 12 | 48 场 | 同架构权重接力训练（需配合 `--init`） |
| `scratch` | 16 | 64 场 | 从随机权重开始全量重训 |

## 常用运行方式

```powershell
# 1. 打开交互式选择面板（不带任务参数时自动触发）
uv run --locked python -m tankdriver.tasks.train --choose

# 2. 5 分钟冒烟验证（quick）
uv run --locked python -m tankdriver.tasks.train --preset quick --run runs/smoke-v03

# 3. 从零重训（scratch，可指定 --archive 对标上一代）
uv run --locked python -m tankdriver.tasks.train --preset scratch --archive models/v0.2.0/driver.onnx --run runs/v0.3.0

# 4. 同架构接力训练（standard）
uv run --locked python -m tankdriver.tasks.train --preset standard --init models/v0.2.0/driver.pt --archive models/v0.2.0/driver.onnx --run runs/v0.3.1

# 5. 断点恢复
uv run --locked python -m tankdriver.tasks.train --resume runs/v0.3.0/candidate/work/iter-004/resume.pt
```

- 默认并发 `--workers` 会按本机 CPU 核心数自动探测（上限 `8`），也可显式传入 `--workers` 覆盖。
- 从零训练（`scratch` 或未指定 `--init`）会先跑示范与 DAgger 热身（`candidate/work/demonstrations`、`dagger`、`warm.onnx`），再进入 PPO；热身样本步数与 `--matches` 相同，热身阶段的对局只用于采集动作标签。
- 快速对阵困难人机诊断（结果写入 `diagnostic/`）：可通过 `--eval-only <driver.onnx>` 与 `--pairs` 调整。

## 过程与溯源记录

- 训练启动时在运行目录写入 `metadata.json`，记录训练与游戏仓库 Git 提交状态、环境版本及输入指纹。
- 每轮 PPO 在 `candidate/work/iter-xxx/ppo.json` 记录采样步数、更新次数与耗时；最终选出的候选模型保存在 `runs/<run>/candidate/`。
