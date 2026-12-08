<p align="center">
  <img src="site/logo.png" width="80" height="80" alt="asoul_vision 的猫形标志">
</p>

<h1 align="center">asoul_vision</h1>

<p align="center">识别直播画面里的贝拉、嘉然、乃琳、心宜和思诺，以及她们穿的衣服。</p>

<p align="center">
  <a href="https://github.com/urlyy/asoul_vision/releases/latest"><strong>下载 App 与数据集</strong></a>
  &nbsp;·&nbsp;
  <a href="https://urlyy.github.io/asoul_vision/">浏览服装图鉴</a>
</p>

<p align="center">
  <img src="site/media/scene-1-annotated.webp" width="100%" alt="直播识别示例。五位成员分别用应援色描边，框内左上角显示成员名和衣名。">
</p>

## 桌面 App

0.0.2 的默认衣款模型覆盖 147 款，训练加入了实拍和半身裁剪。固定整帧评测中，人物检测后正确报出衣名 1,611/1,748 次（92.2%）。评测范围和逐款结果见 [模型评测](docs/evaluation.md)。

| 系统 | 支持状态 |
| --- | --- |
| Windows | ✓ 已支持 |
| Linux、macOS | 待适配 |

1. 下载并运行安装包。
2. 打开 App，选择要识别的显示器，勾选「开启识别」。
3. 成员名和衣名会显示在人物框内。最小化设置窗口可以继续识别，关闭窗口则退出。

设置窗口可以选择自动、GPU（CUDA）或 CPU，并显示初始化进度和实际推理设备型号。自动模式优先使用 CUDA，试跑失败后使用 CPU。识别框可以随屏幕截图一起保存。

<details>
<summary>首次启动、GPU 和更新</summary>

第一次开启识别时，App 会显示准备环境、下载依赖、安装依赖和加载模型等状态。依赖从清华 PyPI 镜像获取，失败后依次尝试中科大镜像和 PyPI，安装到 `runtime/environments/`。自动模式下，GPU 环境准备或 CUDA 试跑失败时会尝试 CPU。下载失败时可以重新开启识别重试。

App 启动时自动检查更新。发现新版本后，标题栏会显示新版本号，设置窗口会出现「更新」按钮。点击后，App 显示下载进度，校验完成后更新原来的安装目录。

安装或识别失败时，可以点击 App 的「打开日志目录」，也可以在文件资源管理器地址栏输入 `%LOCALAPPDATA%\io.github.urlyy.asoul-vision\logs`。安装阶段记录在 `setup.log`，App 启动和更新记录在 `app.log`，依赖安装和识别记录在 `recognition.log`。

</details>

## 数据集

在仓库根目录双击 `edit-outfit-names.cmd` 可按成员、衣名或衣款 ID 搜索和改名。「保存到本地」会更新本地图鉴清单、重建 `dist/site`，并同步仓库内已构建的 App。图鉴刷新后生效，App 重启后读取新名称。下次发布时，安装包和图鉴构建读取更新后的衣名。保存操作仅在本地生效。

在线图鉴按成员和服装展示去重后的服装卡。需要原图和标注时，从同一版 Release 下载所有 `dataset-*.zip`，把各包内 `dataset/` 文件夹里的内容解压到仓库的 `dataset/` 目录。可用 Release 中的 `SHA256SUMS.txt` 校验下载包。解压后的目录结构见 [数据下载说明](dataset/README.md)。

## 单图、屏幕和录播推理

开发环境使用 Python 3.12 和 uv。从对应版本的 Release 下载 `wardrobe.npz` 和 `outfits.onnx`，放入 `models/`，然后在仓库根目录运行以下命令。

```powershell
uv sync --locked
uv run --locked python -m src fetch
uv run --locked python -m src predict site/media/scene-1.webp
uv run --locked python -m src screen --frames 30
uv run --locked python -m src video "D:/Videos/recording.mp4" --start 120 --seconds 10
```

`predict` 返回通过成员验证的人物框、成员 ID、服装 ID 和衣名。服装匹配不足时衣名为 `null`，`outfit_status` 为 `unknown`，桌面显示「衣服未知」。屏幕命令逐帧返回 JSON。

<details>
<summary>视频流、自定义模型和 CUDA 参数</summary>

Windows 的 CUDA 环境可用 `uv run --locked --no-default-groups --group gpu` 启动同一组命令。

`video` 逐帧输出同样的字段，附带视频时间戳与画面尺寸。也可直接传入 HTTP(S)、RTSP 或 RTMP 视频流地址。文件输入支持按秒定位，`--seconds` 可限制处理时长。`--frame-only` 可以关闭连续帧的衣名保持，用于对照评测。

用 `--snapshot 路径` 可以为 `predict`、`video` 或 `screen` 指定模型文件。视频文件与网络流共用人物跟踪和服装核验。带有局部核验的模型会在成员确认后，只为指定的易混服装补查衣料和饰边。

</details>

## 训练与评测

按上面的数据集说明准备数据后，运行以下命令。

```powershell
uv run --locked python -m src train
uv run --locked python -m src evaluate
uv run --locked python tools/test_pipeline.py
uv run --locked python -m src train --production --snapshot .private/wardrobe-palette.npz
```

前三条命令复现保留独立测试场次的配色检索评测，第四条用全量确认样本建配色衣库。桌面默认快照还包含神经服装模型和局部核验。补图时更新数据清单，未改动的图和人框复用编码缓存。评测口径和成绩见 [评测说明](docs/evaluation.md)。

## 项目目录

| 路径 | 内容 |
| --- | --- |
| `src/` | 推理、配色衣库训练和评测 |
| `desktop/` | Windows App、设置窗口和屏幕叠加层 |
| `site/` | GitHub Pages 图鉴 |
| `dataset/` | 数据下载说明。原图、标注及衣款目录由 Release 分卷提供 |
| `tools/` | 图鉴生成、数据打包和桌面构建 |

项目源码采用 [MIT 许可](LICENSE)。标注和素材的使用条件见 [数据卡](docs/dataset.md)。模型版本和 SHA-256 见 [模型清单](models/sources.json)。
