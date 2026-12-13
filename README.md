<p align="center">
  <img src="site/logo.png" width="80" height="80" alt="asoul_vision 的猫形标志">
</p>

<h1 align="center">asoul_vision</h1>

<p align="center">在本机识别画面中的贝拉、嘉然、乃琳、心宜和思诺，以及她们穿的衣服。</p>

<p align="center">
  <a href="https://github.com/urlyy/asoul_vision/releases/latest"><strong>查看已发布版本</strong></a>
  &nbsp;·&nbsp;
  <a href="https://urlyy.github.io/asoul_vision/#gallery">服装图鉴</a>
  &nbsp;·&nbsp;
  <a href="https://www.modelscope.cn/models/urlyydesu/asoul_vision">魔搭模型仓库</a>
</p>

<p align="center">
  <img src="site/media/scene-1-annotated.webp" width="100%" alt="五人同屏时显示成员名和衣款的效果">
</p>

## Windows App

| 安装包 | 适合谁 | 模型放在哪里 |
| --- | --- | --- |
| **Full** | 希望随应用一起安装模型的用户 | 六个运行文件随安装包提供 |
| **Lite** | 希望单独管理模型的用户 | 按[魔搭下载说明](docs/modelscope.md)把匹配版本的文件放进安装目录下的 `models/` |

两个版本使用相同的检测器、分类器和复核策略。任选一个安装即可。Full 已含全部识别模型。两个版本首次开启识别时都需要联网安装 Python 推理依赖。安装包和权重以发布页实际提供的版本为准。

App 启动后自动识别主显示器上的画面。你可以在设置窗口切换显示器，也可以选择自动(速度优先)、GPU（CUDA）或 CPU。

「自动(速度优先)」会根据实测速度为每个模型选择 CPU 或 GPU。状态栏显示当前分配，例如「识别中 · 检测模型(CPU) · 分类模型(GPU)」。同一阶段的模型分别使用两种设备时显示 部分CPU/部分GPU。CUDA 不可用时使用 CPU。

最小化窗口后，App 会继续识别。点击「停止识别」暂停采集，关闭窗口退出。

- 支持截图排除的录屏工具默认看不到识别框。需要录制标签时，取消「截图时隐藏识别框和标签」。
- 更新时程序校验签名，Full 和 Lite 分别更新。安装或启动失败可在「打开日志目录」查看记录，路径是 `%LOCALAPPDATA%\io.github.urlyy.asoul-vision\logs`。

1,251 张完整测试截图共标注了 1,744 人。本地模型认对了其中 1,719 人，要求位置、成员和衣款都正确。另有 22 次错报。[评测口径](docs/evaluation.md)与[运行开销](docs/inference.md)分开记录。

## 从源码运行

在仓库根目录用 Python 3.12 和 [uv](https://docs.astral.sh/uv/) 运行。命令行、标注和静态站点使用跨平台入口。Windows 桌面叠加层需要 Tauri。Linux 和 macOS 的推理可用性取决于 ONNX Runtime 对系统、架构和 Python 版本的支持。

```sh
uv run asoul --help
uv run asoul models list
uv run asoul models download
uv run asoul doctor
uv run asoul predict desktop/probe.webp
uv run asoul video sample.mp4 --start 120 --seconds 5
```

下载命令会先检查本地权重。新环境可从魔搭下载已发布的对应版本，也可以从本地同版本 Full 的 `runtime/models/` 复制六个文件。屏幕识别可在 Windows 运行 `uv run asoul screen --frames 10`。默认 CPU。使用 CUDA 可另设 `UV_PROJECT_ENVIRONMENT=.venv-gpu` 并执行 `uv run --no-default-groups --group gpu asoul predict desktop/probe.webp`。

## 标注、训练和图鉴

```sh
uv run asoul models download --sam
uv run --group annotation asoul annotate
uv run asoul dataset sync --dry-run
uv run asoul dataset sync
uv run asoul dataset check
uv run asoul site --refresh
```

1. [标注台](docs/annotation.md)支持导入图片或目录，AI 检测、分类和 SAM 分割，手动改框、修蒙版与改标签，整图审核、查看已通过画廊、退回和永久删除。可直接在标注台同步。
2. [本地数据集](docs/dataset.md)按原图合并，通过的视图全部入库。需要对整座画廊拟合时，用 `asoul dataset compose` 搭配独立校准库。[训练说明](docs/training.md)包含环境、候选训练、对比和回滚。
3. 衣款名只有一份可编辑来源 [catalog/outfits.json](catalog/outfits.json)。也可在标注台「服装目录」中修改。改名时保留 ID，已有类别无需重训。源码推理和标注台在重启后读取新名字。站点和桌面包需要重新构建。
4. `uv run asoul site` 无需数据集。`--refresh` 额外更新公开统计并补齐缺失的代表图。运行 `uv run python -m http.server 4173 --bind 127.0.0.1 --directory dist/site` 后打开[本地图鉴](http://127.0.0.1:4173/)。

## 开发导航

先看[项目约定](docs/spec.md)和 [AGENTS.md](AGENTS.md)。桌面本地构建、安装包和更新发布见[发布说明](docs/release.md)。

仓库内置两个开发技能。用 [bili-download-cli](.agents/skills/bili-download-cli/SKILL.md) 下载 B 站录播，用 [sloptrim-zh](.agents/skills/sloptrim-zh/SKILL.md) 润色中文文档。

自有源码采用 [AGPL-3.0-only](LICENSE)，Copyright © 2026 asoul_vision contributors。第三方[模型](docs/models.md)、素材、[标注](docs/dataset.md)和[字体](site/fonts/OFL.txt)分别遵循各自许可。

## 数据集

数据集暂不公开。仓库保留[目录结构和标注入门说明](dataset/README.md)。
