# Windows 构建与发布

日常开发时无需改版本号，也无需在远端创建发布文件。构建需要 Windows x64、Python 3.12、uv、带 MSVC x64 与可再发行文件的 Visual Studio C++ 工具、Rust 和 Node.js。Tauri CLI 使用项目固定版本。

## 本地运行

```powershell
uv sync --locked
.venv/Scripts/python tools/bundle.py
Push-Location desktop
npx --yes --package=@tauri-apps/cli@2.13.0 -- tauri build --no-bundle
Pop-Location
```

运行 `desktop/target/release/asoul_vision.exe` 并保留同目录的 `runtime/`。查看 `recognition.log`，确认程序从该目录加载了五份 ONNX，使用了预期设备，并完成了首帧识别。切换到 CPU 再试一次。重建前关闭用到这份运行目录的 App 和评测进程，避免 Windows 文件占用。

## 安装包

```powershell
uv run python tools/release_inputs.py --local
uv run python tools/release_inputs.py --build both
```

`--local` 仅检查五处版本、衣款表、模型和发布文件名。`--build lite` 可在只有模型清单的源码目录单独执行。`--build full` 要求完整权重。`both` 先做 Lite 再做 Full，结果分别保存到 `dist/release/v版本号/`。Tauri 自身的输出目录会复用同一文件名。本地未签名 Full 使用 zlib 缩短打包时间，正式签名包保留 LZMA 压缩，文件大小会有差异。

| 版本 | 模型目录 | 更新文件 |
| --- | --- | --- |
| Full | `runtime/models/` 内置五个 ONNX、复核策略及清单 | `latest.json` |
| Lite | 安装目录的 `models/`，与 `runtime/` 同级。清单随 App 提供 | `latest-lite.json` |

两个版本使用相同的应用 ID，安装时选择其一。Lite 启动先核对随包清单，缺失或摘要不符时显示下载与本地目录入口。更新 Lite 后，如果新清单里的权重变了，就要替换对应文件。Full 无需另行下载模型。两版首次启动均需联网准备 CPU 或 GPU 依赖。

NSIS 固实压缩先收集输入，程序与运行文件的大小会在打包前后输出。日志中的剩余空间还要容纳安装器、卸载器和其他开销。当前构建在不足 32 MiB 时预警，达到 2 GiB 时停止。细节见 [NSIS 数据块实现](https://github.com/kichik/nsis/blob/master/Source/mmap.cpp#L494-L502) 和 [GitHub 单附件限制](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)。训练依赖、标注组件、SAM、素材和已安装的推理环境不应进入任一安装包。

## 经授权正式发布

1. 确认本地应用、两种安装包和模型回归结果。同步 `pyproject.toml`、`uv.lock`、`desktop/Cargo.toml`、`desktop/Cargo.lock`、`desktop/tauri.conf.json` 中的版本。检查 `models/manifest.json` 和共享服装目录。
2. 按[魔搭分发流程](modelscope.md)预览、核对分发授权，再上传当前版本的六份模型文件和清单。用干净目录从公开版本下载并校验。不能覆盖已发布版本的内容。
3. 依照 [协作说明](../AGENTS.md)核对远端差异、待发布源码和标签。仅在用户明确授权后提交、推送和建立同名版本标签。
4. 在 GitHub Actions 手动运行 [Windows release](../.github/workflows/release.yml)，输入已有标签，例如 `v0.0.1`。工作流从标签构建，从魔搭读取匹配权重，使用仓库密钥 `TAURI_SIGNING_PRIVATE_KEY` 和 `TAURI_SIGNING_PRIVATE_KEY_PASSWORD` 生成两个签名。自动更新使用 `tauri.conf.json` 中对应的公钥。
5. GitHub 草稿只允许两个安装包、两个 `.sig`、两份更新 JSON 和 `SHA256SUMS.txt`。脚本核对上传结果后才发布。多余资产、缺失签名、模型不匹配或已公开的同名版本会中止流程。推送分支或标签本身不会对外发布。
