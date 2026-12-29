# 开发导航与运行约定

## 从哪儿开始

| 要做的事 | 首先读这里 | 最小验证 |
| --- | --- | --- |
| 修改已有衣款名 | [服装目录](../catalog/outfits.json) 与 [catalog.py](../src/asoul_vision/catalog.py) | `asoul site`，重新启动识别进程 |
| 处理误认、漏检或拒识 | [Pipeline](../src/asoul_vision/pipeline.py)、[复核策略](../src/asoul_vision/cascade.py)、[未知衣款判断](../src/asoul_vision/open_set.py) | `asoul predict 图片 --include-rejected`，再看[评测](evaluation.md) |
| 处理视频闪跳、遮挡后串人 | [实时调度](../src/asoul_vision/live.py)、[跟踪](../src/asoul_vision/tracking.py)、[衣款记忆](../src/asoul_vision/temporal.py) | 用同一视频对比 `asoul video` 和 `--frame-only` |
| 导入、审核、删除、同步 | [标注入口](../src/asoul_vision/annotation/__init__.py)、[数据同步](../src/asoul_vision/dataset/sync.py) | `asoul dataset sync --dry-run`、`asoul dataset check` |
| 训练或切换模型 | [阶段定义](../src/asoul_vision/training/workflow.py)、[训练指南](training.md) | `asoul train --help`，在新目录 `--dry-run` |
| 改桌面设置、跨进程协议 | [界面](../desktop/ui/app.js)、[Rust 主程序](../desktop/src/main.rs)、[启动脚本](../tools/desktop_bootstrap.py) | 本地构建，核实 `recognition.log` 的设备和首帧 |
| 改图鉴或发布 | [建站](../tools/build_site.py)、[打包](../tools/bundle.py)、[发布](release.md) | 在无数据集环境建站，执行离线发布检查 |

## 数据如何流动

- `uv run asoul` 和 `python -m asoul_vision` 共用 [CLI](../src/asoul_vision/cli/__init__.py)。命令行按需加载训练、标注和建站模块。桌面包只包含识别所需的模块。App 通过标准输入向 `worker` 发送命令。`worker` 把单行 JSON 写到标准输出，把诊断信息写到标准错误。
- `catalog/outfits.json` 的键为稳定的 `zv-xxxx`，值只含 `member` 和 `name`。同一成员下名字唯一。请在标注台登记新款。不要复用已有 ID，也不要改动它所属的成员。权重与标注引用 ID。网站构建时合并 `site/stats.json` 的计数，按 ID 寻找缩略图和路由。构建输出中的目录快照不应手改。
- `models/manifest.json` 描述唯一正式模型组合，清单只记文件名、大小和 SHA-256。多模型须成套验证。`review-policy.json` 绑定三个分类器。`ZV_HOME` 可以指向另一个含 `models/` 子目录的运行根目录，不改变其他进程。
- 单图、标注预识别和桌面均使用相同的 `Pipeline`。检测框和参考框都使用原图的像素坐标，裁图时不含右边界和下边界。相邻时刻的显示结果还受轨迹与时序策略影响。[推理说明](inference.md)列出了证据如何合并。
- 画廊以本地 SQLite 中已通过记录为准，训练只读最近一次同步的快照。所有图片从标注台统一导入。只标了部分人物的画面可以训练衣款。训练检测器时，不能把未标注的人物当成背景。系统按可见的人物前景隔离近重复画面。同一 BV 可以含不同场景，不参与类别判别。
- `dataset/` 只提交[目录说明](../dataset/README.md)和空目录占位文件。实际样本、审核库、`.private/`、`runs/`、`pretrained/` 只在本地使用。CI 不需要训练素材。已发布站点可用的素材只有建站工具明确列出的公开文件。

## 本地预览图鉴

在仓库根目录运行以下命令。每次启动时会自动执行一次 `--refresh`，重新建站并启动本地预览服务。

```sh
uv run asoul site --serve
```

保持终端运行，打开[本地图鉴](http://127.0.0.1:4173/)。预览结束后，在终端按 `Ctrl+C` 停止服务。

普通建站只读取服装目录和站点公开文件。执行 `uv run asoul site --refresh` 时，建站工具优先只读查询本地审核库，按原图摘要去重统计图片数，按已通过的人物区域统计各款数量。没有审核库时使用训练快照。缺失的缩略图从快照补齐，已有缩略图保留。

[录播表](../site/recordings.json) 仅供网站使用。每场一行，包含 BV 号、投稿时间、标题、UP 主和衣款时间点。`outfits` 按衣款 ID 记录 `[分 P, 秒数]`，同款同场保留最早的有效位置。建站只读这张表生成录播分页。修改衣款名无需改表，刷新图片统计也不会覆盖录播表。截图、视频和审核记录保留在本机。

## 常用检查

```sh
uv run --locked --group annotation python -m unittest discover -s tests -v
node --test tests/overlay.test.mjs tests/bili-quality.test.mjs
uv run asoul doctor
uv run asoul site
uv run python tools/release_inputs.py --local
```

没有可用桌面时设置 `QT_QPA_PLATFORM=offscreen`。普通环境跳过 PyTorch 专项测试，另按[训练环境](training.md)运行。验收新模型时，先在同一批图上比较错报和拒识，检查未匹配框、裁切画面和陌生图，再启动桌面应用试用。修改站点用字后可运行 `uv run tools/site_fonts.py` 更新霞鹜文楷子集。
