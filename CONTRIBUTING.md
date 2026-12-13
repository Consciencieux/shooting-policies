# 贡献指南

[项目首页与环境准备](README.md) · [仓库约定](AGENTS.md)

## 从哪里改起

| 修改内容 | 入口 | 对应文档 |
| --- | --- | --- |
| 菜单、参数、脚本入口 | [train.py](train.py)、[train.cmd](train.cmd)、[train.sh](train.sh) | [训练指南](docs/TRAINING.md) |
| 训练顺序、预算、评估与结果 | [runner.py](runner.py) | [训练机制](docs/MECHANISM.md)、[评估与发布](docs/RELEASE.md) |
| 游戏副本、采样和示范 | [curriculum.py](curriculum.py)、[godot/](godot/) | [训练机制](docs/MECHANISM.md) |
| 模仿、PPO、神经网络 | [learning.py](learning.py)、[tactics.py](tactics.py) | [训练机制](docs/MECHANISM.md) |
| 训练与部署评分 | [bank_shots.py](bank_shots.py)、[self_return.py](self_return.py) | [训练机制](docs/MECHANISM.md) |
| 二进制样本与模型导出 | [policy.py](policy.py) | [ONNX 合约](docs/ONNX_CONTRACT.md) |

## 检查改动

在仓库根目录按修改范围选择检查。以下命令使用 PowerShell 与 uv。

```powershell
uv run --locked python -m py_compile train.py runner.py curriculum.py learning.py tactics.py bank_shots.py self_return.py policy.py
.\train.cmd --help
.\train.cmd list --json | ConvertFrom-Json
git diff --check
git status --short
```

- 改菜单时，在终端实际走一遍任务选择、修改设置、返回和取消。再用重定向检查标准输出是否适合脚本读取。
- 改训练或采样时，运行[快速检查](README.md)，核对游戏副本的构建、导入、采样、导出和评估日志。
- 改推理时，使用相同权重和真实观测比较 PyTorch 与 ONNX 的分数及最高分动作，记录近似并列导致的差异。
- 改评估时，核对[同图对照](docs/RELEASE.md)中双方种子、座位和对手，确认结果可由原始比赛记录重算。
- 只改文档时，核对相对链接、命令参数和示例路径。使用示例模型名的命令只检查语法，运行时换成本机已有模型。

## 提交与评审

从 `main` 建立短期分支。提交说明写清解决的问题，PR 说明验证范围和未测项。涉及训练效果的改动请区分快速检查和完整对照，附可复现的配置及结果摘要。
