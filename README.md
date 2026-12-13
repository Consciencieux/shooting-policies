# Tank Trouble 车手训练

用这个仓库可以训练一个离线车手，导入 Tank Trouble 后，在开局页把它分配给 AI 座位。经典模式和道具模式共用一个模型。训练器会在游戏副本里生成示范和对局数据，无需下载已有模型。

## 第一次训练

准备好 [Tank Trouble 游戏源码](https://github.com/Consciencieux/Tank-Trouble)、Godot 4.7.2 的 .NET 版、.NET SDK 11 和 Python 3.12。建议安装 uv，启动脚本会按 `uv.lock` 安装依赖。没有 uv 时，脚本在本地虚拟环境里使用 `requirements.txt`。

在训练仓库根目录打开终端。Windows 运行 `.\train.cmd`，macOS 和 Linux 运行 `./train.sh`。在菜单里选「快速检查」，等终端显示经典和道具两组比分。找不到游戏或引擎时，按[训练指南](docs/TRAINING.md)指定路径。

检查通过后，再次打开菜单，选「从零训练」。完整训练会重新初始化车手。也可以直接在 PowerShell 运行这两条命令。

```powershell
.\train.cmd train --quick -j 2
.\train.cmd train
```

终端会打印每次运行的输出目录。完整训练结束后，在输出目录的最外层找到 `driver.onnx`。子目录里的同名文件供训练时采样使用，可能还没有加入完整的动作评分。

回到游戏开局页，把一个位置设为「电脑」，难度选「AI」。点击「导入 ONNX」，选择刚才找到的 `driver.onnx`，再点「开始对局」。

## 使用和开发

- [训练指南](docs/TRAINING.md)介绍菜单、命令参数、运行记录和常见错误。
- [评估与发布](docs/RELEASE.md)介绍直接交手和同图对照，附有[正式发布条件](docs/RELEASE.md#正式发布条件)和 [Release 正文模板](docs/RELEASE.md#release-正文模板)。
- [训练机制](docs/MECHANISM.md)解释车手怎样学习规则示范、利用回合结果调整策略，以及导出时如何评分。
- [ONNX 模型合约](docs/ONNX_CONTRACT.md)列出游戏传入的 699 个数值和 18 个动作的编码。
- 修改代码前，可按[贡献指南](CONTRIBUTING.md)定位文件和检查方法，并查阅[仓库约定](AGENTS.md)。
