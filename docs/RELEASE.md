# 验收门槛与 Release 流程

## 1. 正式复测（`benchmark`）

所有训练线产出的候选模型均使用同一入口进行独立地图复测：

```sh
# 已有正式 Release 时（传入最新 Release 的 driver.onnx 作为 --baseline）
./train.sh --benchmark runs/relay/candidate/driver.onnx \
  --baseline baselines/v0.1/driver.onnx --run runs/relay-eval

# 尚无任何正式 Release 的首版（省略 --baseline）
./train.sh --benchmark runs/first-clean/candidate/driver.onnx --run runs/first-clean-eval
```

- **固定测试条件**：每组场景固定 32 张独立留出地图，每张交换双方出生位，经典与道具模式分别打 64 场；单局 90 秒、先到 5 分（上限 40 回合）。另测直射、交叉来弹与自身回弹三组躲弹（各 64 场，来弹后存活 1 秒即算通过）。
- 完整结果写入 `heldout/summary.json`。

## 2. 晋级门槛

- **固定点位过关（所有版本必过）**：`guard` 与 `ambush` 在经典和道具四组测试中分别至少 `33/64` 胜（过半）。
- **打赢现任冠军（`v0.2.0` 起必过）**：对阵当前最新 Release，经典与道具合计至少 `68/128` 胜（`>= 53%`），且经典模式至少 `32/64` 胜。
- **躲弹与自伤下限（`v0.2.0` 起必过）**：混合躲弹存活率不低于当前冠军；面对同一批固定对手时，经典与道具各自的每百回合自伤均不得升高。

## 3. 版本号规则

采用 `vMAJOR.MINOR.PATCH`：

- `MAJOR`：网络结构、ONNX 合约或游戏规则发生不兼容变化，从零重训。
- `MINOR`：训练策略、奖励或配比明显调整并产出更强模型。
- `PATCH`：同架构接力微调打赢上一版的增量迭代。

## 4. 本地校验、打包与发布

1. 确认候选 `metadata.json` 中记录的训练提交已存在且无脏工作区，在该提交上打本地 Tag 并推送：
   ```sh
   git tag v0.1.0 <metadata.json 记录的 training commit>
   git push origin v0.1.0
   ```
2. 运行发布校验与打包命令：
   ```sh
   uv run --locked python -m tankdriver.tasks.release \
     --tag v0.1.0 \
     --candidate runs/first-clean/candidate \
     --summary runs/first-clean-eval/heldout/summary.json
   ```
3. 命令会校验 Tag 指向、预设预算完成度、门禁结果与文件 SHA-256，并在 `runs/release/<tag>/` 生成 `driver.onnx`、`driver.pt`、`metadata.json`、`summary.json` 以及 `RELEASE_NOTES.md`。
4. 按脚本输出的 `gh release create` 命令（或在 GitHub 网页端）创建正式 Release，上传上述 4 个文件并使用 `RELEASE_NOTES.md` 作为发布说明。
