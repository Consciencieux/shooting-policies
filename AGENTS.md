# shooting-policies 仓库约定

## 模型 Release

- 正式训练开跑前固定训练与游戏的 Git 提交、档位、种子、实际参数和起始权重。训练保存 `metadata.json`，记录实际完成的 PPO 轮数、每组场数、采样决策和优化更新。研究运行可覆盖预算，发版候选必须完成 `standard` 或 `scratch` 的预设预算。中断恢复时沿用原训练条件。
- 正式复测按 [README 的固定协议](README.md#正式复测)运行。已有正式 Release 时，按现任冠军的 ONNX 哈希核对对手。冠军更新后，用同一候选重新复测。
- Release 标签指向候选 `metadata.json` 中的训练提交。发布前运行 `uv run --locked python -m tankdriver.tasks.release`，核对标签、实际预算、冠军和产物后生成发布包。
- 发布包包含 `driver.onnx`、`driver.pt`、`metadata.json` 和 `summary.json`。发布的 ONNX 与验收文件使用同一 SHA-256。模型通过 GitHub Release 分发，游戏通过导入 ONNX 使用。
- 将发布包上传到对应标签的 GitHub Release 草稿，从 `main` 手动运行 `Publish model Release`。首次发布时，草稿另附本次复测考官 `initial-baseline.onnx` 供校验，工作流在发布前移除此附件。
