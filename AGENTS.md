# shooting-policies 仓库约定

## 模型 Release

- 正式训练开跑前固定训练与游戏的 Git 提交、档位、种子、实际参数和起始权重。训练保存 `metadata.json`，记录实际完成的 PPO 轮数、每组场数、采样决策和优化更新。研究运行可覆盖预算，发版候选必须完成 `standard` 或 `scratch` 的预设预算。中断恢复时沿用原训练条件。
- 正式复测按 [README 的固定协议](README.md#正式复测)运行。仓库已有正式 Release 时，以最新 Release 的 `driver.onnx` 作为复测冠军；尚无正式 Release 的首版仅需通过固定点位门槛并记录躲弹与自伤基线。
- Release 标签必须指向候选 `metadata.json` 中的训练提交。发布前运行 `uv run --locked python -m tankdriver.tasks.release --tag <标签> --candidate <候选目录> --summary <summary.json>`，校验标签、实际预算、门禁和文件哈希后生成发布目录。
- 发布目录包含 `driver.onnx`、`driver.pt`、`metadata.json`、`summary.json` 以及自动生成的 `RELEASE_NOTES.md`。验收使用的 ONNX 与发布的 `driver.onnx` 必须为同一 SHA-256。模型通过 GitHub Release 分发，游戏通过导入 ONNX 使用。
