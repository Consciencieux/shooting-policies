# Tank Trouble 车手训练

从零训练一个能在经典和道具模式里驾驶的离线车手。训练器在 Godot 游戏副本中采样，最终导出一个可直接导入游戏的 ONNX 文件。

## 第一次运行

准备 Python 3.12、Godot 4.7.2 .NET、.NET SDK 11 和配套的 Tank-Trouble 源码。建议安装 uv，启动脚本会按 `uv.lock` 准备依赖。没有 uv 时，脚本使用本地虚拟环境和 `requirements.txt`。

在仓库根目录运行 `.\train.cmd` 打开中文菜单。macOS 和 Linux 使用 `./train.sh`。第一次建议选择「快速检查」。检查通过后再选「从零训练」。也可以分别运行以下命令。

```powershell
.\train.cmd train --quick -j 2
.\train.cmd train
```

训练结束后，将本次运行目录根部的 **`driver.onnx`** 导入游戏。需要指定游戏路径或查看训练进度时，见[训练指南](docs/TRAINING.md)。

## 文档导航

| 我想做什么 | 从这里开始 |
| --- | --- |
| 设置环境、使用菜单、调整参数、查找日志 | [训练指南](docs/TRAINING.md) |
| 理解示范、纠偏、PPO 和部署评分 | [训练机制](docs/MECHANISM.md) |
| 开发兼容模型、核对观测与动作编号 | [ONNX 合约](docs/ONNX_CONTRACT.md) |
| 直接交手、同图对照、整理发布材料 | [评估与发布](docs/RELEASE.md) |
| 找到源码、运行检查、提交修改 | [贡献指南](CONTRIBUTING.md) |
| 了解仓库边界和文档维护约定 | [仓库约定](AGENTS.md) |
