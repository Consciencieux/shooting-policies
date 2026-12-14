# 贡献指南

从 `main` 建立短期分支。按[首页](README.md)准备环境，阅读[仓库约定](AGENTS.md)，再根据要改的行为选择入口。

## 代码位置

| 要改的行为 | 主要文件 |
| --- | --- |
| 启动脚本、菜单和命令参数 | [train.cmd](train.cmd)、[train.sh](train.sh)、[train.py](train.py) |
| 训练阶段的先后顺序、比赛调度和结果汇总 | [runner.py](runner.py) |
| 构建临时副本、安排采样场景、读取样本 | [curriculum.py](curriculum.py) |
| 游戏里的规则示范和对局记录 | [Coach.cs](godot/Coach.cs)、[CurriculumRollouts.cs](godot/CurriculumRollouts.cs) |
| 网络结构、模仿学习和 PPO | [tactics.py](tactics.py)、[learning.py](learning.py) |
| 射击机会、弹药占用和来弹规避评分 | [bank_shots.py](bank_shots.py)、[self_return.py](self_return.py) |
| 二进制样本格式、ONNX 导出与校验 | [policy.py](policy.py) |

## 验证改动

在仓库根目录用 PowerShell 检查 Python 语法、命令帮助和模型列表。最后一条命令把标准输出交给 JSON 解析器，能发现混入结果的进度文本。

```powershell
uv run --locked python -m py_compile train.py runner.py curriculum.py learning.py tactics.py bank_shots.py self_return.py policy.py
.\train.cmd --help
.\train.cmd list --json | ConvertFrom-Json
```

根据改动范围选择检查项目。

- 改菜单时，在终端选择任务、修改设置、返回上一级，再取消运行。确认取消后没有启动训练。
- 改采样或训练时，跑一次[快速检查](README.md)。从[运行目录](docs/TRAINING.md)核对游戏构建、资源导入、各阶段采样、模型导出和评估结果。
- 改推理时，给 PyTorch 和 ONNX 加载相同权重，逐条输入同一批真实观测。比较全部动作分数和最终选择。若选择不同，记录前两名的分数差，便于判断是否接近并列。
- 改评估时，做一次[同图对照](docs/RELEASE.md)，检查双方的地图、座位和对手是否一致，再用逐场结果核对汇总。
- 只改文档时，检查相对链接和命令参数。示例中的模型路径用本机文件替换后再运行。

## 提交与评审

```powershell
git diff --check
git status --short
```

提交说明写清解决的问题。PR 中写明做过哪些检查、还有哪些情况没测。若改动会影响车手表现，附上运行参数和结果摘要，并注明数据来自快速检查还是完整训练后的复测。
