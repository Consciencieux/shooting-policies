# 贡献指南

## 开发环境

- Python 3.12（推荐通过 `uv` 配合根目录 `uv.lock` 管理依赖）
- .NET 11 SDK 与 Godot 4.7.2 .NET 编辑器
- Tank Trouble 游戏源码仓库

## 目录职责与修改边界

- `tankdriver/tasks/`：所有独立任务入口（`train.py`、`curriculum.py`、`guard_finetune.py`、`return_finetune.py`、`benchmark.py`、`release.py`）。新增或调整训练参数须复用 `tankdriver/experiment.py` 的预算与 `metadata.json` 记录机制。
- `tankdriver/policy.py` 与 `godot/`：涉及 `board` 观测或 `actions` 动作定义变更时，必须同步更新 [ONNX 模型合约](docs/ONNX_CONTRACT.md) 并核对游戏侧 `BoardObservation.cs`。
- `AGENTS.md` 与 `docs/`：硬性仓库约定与发版底线放在 `AGENTS.md`，具体操作说明放在 `docs/`，避免重复维护同一份规则。

## 提交前检查

1. **静态检查**：确保修改的 Python 文件通过 `python3 -m py_compile`，且游戏侧 `dotnet build` 无报错。
2. **冒烟验证**：改动训练、采样或评估逻辑后，至少跑通一轮 `./train.sh --preset quick --workers 2`。
3. **工作区整洁**：确保 `git status` 不包含 `runs/`、`models/`、`baselines/` 等大体积产物；正式训练必须在干净工作区下启动。

## 分支与合并

- 从 `main` 拉取功能分支提交改动，经 PR 审查后合入 `main`。
- 若本次合并后的代码用于训练发版模型，请遵循 [AGENTS.md](AGENTS.md) 与 [Release 流程](docs/RELEASE.md) 打 Tag 与发布。
