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

## 识别与图鉴

1.0 版支持 5 位成员的 147 款服装。识别在本机完成。遇到海报、背景物品或其他成员时，程序会尝试过滤这些画面。没有把握的结果默认不显示。

[服装图鉴](https://urlyy.github.io/asoul_vision/#gallery)已收录 1,599 场录播。点选衣款可按时间倒序浏览相关录播，点击标题或时间会在新标签页打开 B 站并跳到对应分 P 和时间点。时间取自识别截图，可能晚于换装时刻。

在 662 张完整截图的 963 个标注人物中，模型认对了 950 人，漏检 10 人，将 3 人判为未知，另有 7 个多报的框。这组结果只衡量整帧检测和衣款识别。详见[评测口径](docs/evaluation.md)和[实时识别流程](docs/inference.md)。

## Windows App

**已安装 1.0.0 的用户请手动更新。** 本次更新沿用版本号，应用内不会提示同版本更新。先备份自定义衣款名，退出应用后重新安装。Lite 用户还需要替换下方链接中的六个运行文件。

| 安装包 | 适合谁 | 模型放在哪里 |
| --- | --- | --- |
| [**Full**](https://github.com/urlyy/asoul_vision/releases/download/v1.0.0/asoul_vision_1.0.0_full_x64-setup.exe) | 初次使用，想一次装好模型 | 六个运行文件随安装包提供 |
| [**Lite**](https://github.com/urlyy/asoul_vision/releases/download/v1.0.0/asoul_vision_1.0.0_lite_x64-setup.exe) | 想单独管理模型 | 按[下载说明](docs/modelscope.md)将[魔搭 v1.0.0 模型](https://www.modelscope.cn/models/urlyydesu/asoul_vision/tree/master/v1.0.0)放进安装目录下的 `models/` |

两个版本任选一个即可。三路衣款模型使用 INT8 权重量化，六个运行文件共约 613 MB。两个版本首次开启识别时都需要联网安装 Python 推理依赖。

App 启动后自动识别主显示器上的画面。你可以在设置窗口切换显示器，也可以选择自动(速度优先)、GPU（CUDA）或 CPU。

「自动(速度优先)」优先使用 CUDA，启动时只加载一套模型。人物检测持续偏慢且系统内存充足时，应用会在后台比较 CPU 和 GPU 的检测速度。衣款分类只在 GPU 推理失败时按需加载对应的 CPU 模型。CUDA 不可用时使用 CPU。状态栏会显示检测和分类各自使用的设备。

闲置的 CPU 检测副本会在 30 秒后释放。系统内存紧张时，应用会提前释放备用副本。剩余内存过低时会暂停采集，等内存恢复后继续识别。

最小化窗口后，App 会继续识别。点击「停止识别」会释放整个识别进程，下次开启时需要重新加载模型。关闭窗口退出应用。

- 支持截图排除的录屏工具默认看不到识别框。需要录制标签时，取消「截图时隐藏识别框和标签」。
- 更新时程序校验签名，Full 和 Lite 分别更新。安装或启动失败可在「打开日志目录」查看记录，路径是 `%LOCALAPPDATA%\io.github.urlyy.asoul-vision\logs`。

### 自定义识别框里的衣款名

Windows 的 Full 和 Lite 版都支持修改衣款名。退出应用，在 `asoul_vision.exe` 所在的安装目录里打开 `runtime\catalog\outfits.json`，例如 `asoul_vision\runtime\catalog\outfits.json`。

找到对应成员的衣款，只改 `name` 的值，例如把 `"name": "婚纱-黑"` 改成 `"name": "黑色婚纱"`。保留衣款 ID 和 `member`，同一成员的衣款名不能重复。用 UTF-8 保存后重新启动应用，识别框就会显示新名称。更新应用可能覆盖本地修改，建议先备份。

## macOS App

支持 Apple Silicon Mac（macOS 14 及以上）。应用内置 Python、推理依赖和模型，首次启动也可离线使用。也可以[从源码构建](docs/release.md#macos-本地构建)。

1. 下载 [Mac Full 1.0.0](https://github.com/urlyy/asoul_vision/releases/download/v1.0.0/asoul_vision_1.0.0_full_macos_arm64.zip)。解压后将 `asoul_vision.app` 拖到「应用程序」，双击打开。
2. Mac 版使用临时签名，未经 Apple 公证。若系统提示无法验证开发者，确认下载来源可信且文件未被改动后，打开「系统设置 → 隐私与安全性」，向下滚动，点「仍要打开」，再点「打开」。若提示文件已损坏或含恶意软件，请停止安装。详见 [Apple 的打开说明](https://support.apple.com/zh-cn/102445)。
3. 点「开启识别」，按提示允许录制屏幕，选择「退出并重新打开」。授权后默认识别主显示器，可在窗口中切换显示器或停止识别。

如果重新构建后「系统设置 → 隐私与安全性 → 屏幕与系统音频录制」里的开关已打开，应用仍提示未授权，可能是系统保留了旧版的签名。请退出应用，[清除旧版录屏授权](docs/release.md#macos-录屏授权)后再打开新版。

| 推理设备 | 工作方式 |
| --- | --- |
| 自动(速度优先)（默认） | 逐个模型比较 CPU 和 Apple GPU 的实测耗时，持续更快时切换。Core ML 启动失败时使用 CPU。 |
| GPU（Core ML） | 检测和分类都交给 Core ML，部分算子仍由 CPU 执行。首次加载和编译需要一些时间。若失败，可点「用CPU继续」。 |
| CPU | 全部模型都使用 CPU。 |

状态栏分别显示检测和分类所用的设备。同一阶段有模型在 CPU 上运行、也有模型在 GPU 上运行时，会显示「部分CPU/部分GPU」。

程序使用 ScreenCaptureKit 采集画面，识别时排除自身窗口。其他录屏工具仍可能录到识别框。可在「高级」里打开日志目录。

## 从源码运行

在仓库根目录用 Python 3.12 和 [uv](https://docs.astral.sh/uv/) 运行。命令行、标注和静态站点使用跨平台入口。Windows 和 macOS 的桌面应用使用 Tauri。

```sh
uv run asoul --help
uv run asoul models list
uv run asoul models download
uv run asoul doctor
uv run asoul predict desktop/probe.webp
uv run asoul video sample.mp4 --start 120 --seconds 5
```

下载命令会先检查本地权重。新环境可从魔搭下载已发布的对应版本，也可以从本地同版本 Full 的 `runtime/models/` 复制六个文件。Windows 和 macOS 可运行 `uv run asoul screen --frames 10` 识别主显示器。macOS 需单独授予终端录屏权限。

命令行默认使用 CPU。在 Mac 上，`ZV_DEVICE=gpu uv run asoul predict desktop/probe.webp` 使用 Core ML 检测和分类。自动测速仅用于桌面应用。`ZV_CPU=1` 会强制使用 CPU。

有 NVIDIA 显卡的 Windows 或 Linux 用户可另设 `UV_PROJECT_ENVIRONMENT=.venv-gpu` 并执行 `uv run --no-default-groups --group gpu asoul predict desktop/probe.webp`。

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
