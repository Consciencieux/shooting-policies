# shooting-policies 仓库约定

本文件仅保留对代码改动、训练实验与发版行为具有约束力的规则；操作细节见各专项文档。

## 1. 训练流程约定

- 统一使用 `tankdriver` 预设档位（`quick`、`standard`、`scratch`）开展训练，训练开始前必须保持训练仓库与游戏仓库工作区干净（无未提交修改），以便 `metadata.json` 准确记录双仓库提交。
- `quick` 档（4 轮 × 16 场）仅用于冒烟验证；发版候选必须完整跑完 `standard`（8 轮 × 32 场）或 `scratch`（16 轮 × 64 场）预算，不得覆盖轮数或场数后用于发版。
- 详细参数、接力与专项训练流程见 [训练流程文档](docs/TRAINING.md)。

## 2. 版本号规则（SemVer）

Model Release 使用 `vMAJOR.MINOR.PATCH` 格式：

- `MAJOR`（主版本）：网络结构、输入输出合约（`tank-trouble.board699.actions18`）或游戏核心规则发生不兼容变更，需从零（`scratch`）重新训练。
- `MINOR`（次版本）：同架构下训练策略、奖励设计或课程配比有明显改动并产出更强一代模型。
- `PATCH`（修订版）：同架构、同训练策略下基于上一版权重继续接力（`standard`）或修复问题后打赢上一版的小幅迭代。

## 3. 验收与 Release 约定

- 所有候选模型均须通过 [正式复测与发版规范](docs/RELEASE.md) 定义的统一 `benchmark` 检查。首版（`v0.1.0`）仅验证固定点位过半并建立躲弹与自伤基线；后续版本必须打赢当前最新正式 Release 且不恶化安全指标。
- Git Release 标签必须精确指向候选 `metadata.json` 中记录的训练仓库提交，不可指向发版当天的无关新提交。
- 禁止将 `runs/`、`models/`、`baselines/` 等临时训练产物或大模型文件提交到 Git 仓库。

## 4. 开发与贡献入口

- 修改源码、运行本地检查与提交 PR 须遵循 [贡献指南](CONTRIBUTING.md)。
- ONNX 模型输入输出格式与游戏编码约定见 [ONNX 模型合约](docs/ONNX_CONTRACT.md)。
