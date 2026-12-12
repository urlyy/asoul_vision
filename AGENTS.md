# 仓库协作说明

- 仓库收录的内容必须对最终用户或其他开发者有明确用途。对开发者有复现、维护或扩展价值的文档和工具可以提交，并应写清使用入口。
- 桌面更新先做本地构建和试用。用户明确要求发布后，再推送、打标签或发布 GitHub Release。
- 本地版本号同步更新 `pyproject.toml`、`uv.lock`、`desktop/Cargo.toml`、`desktop/Cargo.lock` 和 `desktop/tauri.conf.json`。
- 版本提交只包含本次功能、运行所需权重与对应文档。临时训练脚本、评测产物和构建缓存保留在本地。提交前检查暂存清单。
- 每次推送前检查远端分支与待推送提交的差异。只推送用户实际需要的功能、资源、使用文档和维护所需的测试。内部实验脚本、日志、评测中间产物、个人笔记和仅供本地查阅的文档留在本地。发现这类文件已进入待推送提交时，先整理提交再推送。
- 推送前逐项核对模型和数据文件。训练权重、教师模型、候选权重、缓存、原图、裁剪和实验划分默认留在本地。只纳入默认程序确实依赖的权重。数据集和审核库只留本机。魔搭只分发正式运行资源和清单，GitHub Release 只分发 Full、Lite 安装包及其签名、更新清单和校验文件。
- 服装模型训练和评测以画面中实际可见的服装细节为准。同一成员穿同一衣款、可见细节相近时，按同类样本处理。录播场次和 BV 号仅用于溯源。按画面内容识别并隔离近重复样本，评测优先检查裁切、遮挡、尺度和易混款。增强图在内存生成。
- 本地桌面包通过 `.venv/Scripts/python tools/bundle.py` 准备运行目录，再从 `desktop/` 执行 `npx --yes --package=@tauri-apps/cli@2.13.0 -- tauri build --no-bundle`。默认直接构建到 `desktop/target/release/`，可执行文件与同目录的 `runtime/` 配套使用。普通构建无需另建试用目录、递增版本号或发布。
- 检查新版模型确实由默认入口加载。区分整帧检测加衣款分类评测与桌面完整流程的实测成绩。

## 维护入口

- 先读 [开发导航](docs/spec.md)。从根目录运行 `uv run asoul --help`。标注台用 `uv run --group annotation asoul annotate`，日常检查见 [训练](docs/training.md) 与 [发布](docs/release.md)。
- 服装名只改 `catalog/outfits.json` 或在标注台编辑，禁止在 UI、训练或网站另建名称表。模型和清单按 ID 对齐。
- `dataset/` 独立本地管理。训练前核对 `asoul dataset sync --dry-run` 和 `asoul dataset check`。所有通过的标注都同步，独立校准可用 `asoul dataset compose`。
- 录播素材保存在仓库外，不纳入安装包或公开页面。下载前如有 `.private/AGENTS.local.md`，请先查看本机设置。
