# 验收门槛与 Release 流程

## 1. 正式复测（`benchmark`）

所有候选模型均使用同一入口进行独立留出地图复测：

```powershell
# 已有上一代正式 Release 时（传入 --baseline）
uv run --locked python -m tankdriver.tasks.train --benchmark runs/v0.3.0/candidate/driver.onnx `
  --baseline models/v0.2.0/driver.onnx --run runs/v0.3.0

# 无上一代基线时（仅测困难人机）
uv run --locked python -m tankdriver.tasks.train --benchmark runs/v0.3.0/candidate/driver.onnx --run runs/v0.3.0
```

- **固定测试条件**：每组场景固定 32 张独立留出地图（种子 `97,000,000` 起），交换双方出生位，经典与道具模式各打 64 场；单局 90 秒、先到 5 分（上限 40 回合）。
- 完整结果写入 `runs/<run>/heldout/summary.json`。

## 2. 晋级门槛

- **困难人机过关（必过）**：`hard-classic` 与 `hard-items` 合计胜率 `> 50%`（至少 `65/128` 胜），且经典与道具单项均不低于 `50%`（各至少 `32/64` 胜）。
- **打赢现任冠军（指定 `--baseline` 时必过）**：对阵上一代正式版，经典与道具合计至少 `68/128` 胜（`>= 53%`），且经典模式至少 `32/64` 胜（`>= 50%`）。

## 3. 版本号规则

采用 `vMAJOR.MINOR.PATCH`：

- `MAJOR`：网络结构、ONNX 合约或游戏规则发生不兼容变化，从零重训。
- `MINOR`：训练策略、奖励或架构明显调整并产出更强模型。
- `PATCH`：同架构接力微调打赢上一版的增量迭代。

## 4. 本地校验、打包与发布

1. 确认候选 `metadata.json` 记录的训练提交已存在且工作区干净，在该提交上打本地 Tag 并推送：
   ```powershell
   git tag v0.3.0 <training_commit>
   git push origin v0.3.0
   ```
2. 运行发布校验与打包命令：
   ```powershell
   uv run --locked python -m tankdriver.tasks.release `
     --tag v0.3.0 `
     --candidate runs/v0.3.0/candidate `
     --summary runs/v0.3.0/heldout/summary.json
   ```
3. 命令会校验 Tag、预设预算、门禁结果与文件 SHA-256，并在 `runs/release/<tag>/` 生成 `driver.onnx`、`driver.pt`、`metadata.json`、`summary.json` 与 `RELEASE_NOTES.md`，随后按提示执行 `gh release create` 发布。
