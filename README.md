# Tank Trouble 神经网络车手

用于为 Tank Trouble 训练可导入游戏的 ONNX AI 车手模型（`driver.onnx`）。训练产出位于 `runs/<运行目录>/candidate/`，在游戏开局页将席位设为「电脑」、难度选「AI」并点击「导入 ONNX」即可使用。

## 快速开始

需要 Tank Trouble 源码、.NET 11 SDK 与 Godot 4.7.2 .NET 编辑器。在仓库根目录运行 `./train.sh`（Windows 用 `train.cmd`），脚本优先使用 `uv` 按 `uv.lock` 准备 Python 3.12 环境：

```sh
# 交互式选择面板
./train.sh

# 从零重训（scratch）
./train.sh --preset scratch --run runs/first-clean

# 基于已有同架构权重接力（standard）
./train.sh --preset standard --init baselines/v0.1/driver.pt --run runs/relay

# 正式复测
./train.sh --benchmark runs/first-clean/candidate/driver.onnx --run runs/first-clean-eval
```

脚本默认查找同级 `Tank-Trouble` 或 `Documents/Development/Tank-Trouble`，其他路径可通过 `--game`、`--godot` 或环境变量 `GAME`、`GODOT` 指定。

## 仓库结构

```text
train.sh, train.cmd     环境准备与统一入口
godot/                  注入游戏临时副本的训练场景与 C# 规则
tankdriver/             训练器核心与可运行任务（tasks/）
docs/                   训练流程、Release 规范与 ONNX 合约文档
AGENTS.md               仓库训练与发版硬性约定
CONTRIBUTING.md         开发规范与提交前检查
models/, runs/          本地模型与实验产物（Git 忽略）
```

## 详细文档

- [训练流程与预设档位](docs/TRAINING.md)：`quick` / `standard` / `scratch` 预算、接力与断点恢复、专项训练任务与元数据溯源。
- [验收门槛与 Release 流程](docs/RELEASE.md)：唯一复测协议、晋级门槛、版本号规则与本地校验打包发版。
- [ONNX 模型合约](docs/ONNX_CONTRACT.md)：`board[1,699]` 与 `actions[1,18]` 编码规范及自定义模型对接说明。
- [贡献指南](CONTRIBUTING.md)：开发环境、代码边界与 PR 提交流程。
