# 桌面应用构建与发布

## macOS 本地构建

使用 Apple Silicon Mac、macOS 14 或更新版本、Xcode 命令行工具、uv、Rust（rustup）和 Node.js。在仓库根目录执行以下命令。若已备好六个模型文件，下载命令只做校验。

```sh
uv run --locked asoul models download
uv run --locked python tools/bundle.py
cd desktop
npx --yes --package=@tauri-apps/cli@2.13.0 -- tauri build --bundles app
app=target/release/bundle/macos/asoul_vision.app
codesign --verify --deep --strict "$app"
open "$app"
```

该版本仅做本地签名，包含完整权重和独立的 Python 3.12 环境。Apple GPU 与 CPU 共用同一套 ONNX Runtime 依赖。要保留应用，请在清理 `desktop/target/` 之前将整个 `.app` 复制到其他位置。重建后 macOS 可能再次要求授权。

在 `desktop/` 下可用应用内的解释器检查模型，无需录屏权限。

```sh
runtime=target/release/bundle/macos/asoul_vision.app/Contents/Resources/runtime
for device in cpu gpu; do
  ZV_DEVICE="$device" "$runtime/bin/python3.12" -I -B -m asoul_vision predict "$runtime/probe.webp"
done
```

启动应用后按系统提示授权。在 `~/Library/Logs/io.github.urlyy.asoul-vision/recognition.log` 中检查首帧记录，再把 `probe.webp` 放大显示，核对识别框位置，切换三种推理设备，停止后重新开启识别。

日志中的 `[Core ML]` 行记录模型文件、输入尺寸和 Core ML 接管的图节点数。检测器按实际输入尺寸编译，首次使用另一种分辨率时可能需要等待。CPU 批量分类，Core ML 逐人分类后按原顺序合并结果。

桌面自动模式先用 Core ML 试跑随包样图，再在识别过程中用同一份输入逐个模型比较设备。备用设备连续三次快 20% 以上且每次节省超过 1 毫秒才会切换。可播放有画面变化的视频，核对日志中的模型切换记录和状态栏显示。若启动试跑失败，自动模式改用 CPU，指定 GPU 时会提示错误。

### macOS 录屏授权

默认本地构建使用临时签名。macOS 会按[签名要求](https://developer.apple.com/documentation/technotes/tn3127-inside-code-signing-requirements)识别应用。重新构建后，系统设置里同名应用的开关可能仍然开启，但只对旧版有效。若有 Apple Development 签名身份，日常开发可固定使用同一个身份和应用标识。

若重建后遇到此问题，先完全退出应用。在「系统设置 → 隐私与安全性 → 屏幕与系统音频录制」中选中 `asoul_vision` 并点减号移除旧条目，或在终端执行以下命令。它只重置该应用的录屏授权。

```sh
tccutil reset ScreenCapture io.github.urlyy.asoul-vision
```

打开要使用的那份 `.app`，点「开启识别」，按系统提示允许录屏并重新打开应用。在 `recognition.log` 中核对本次启动时间之后的「首帧识别成功」记录。正常启动或构建时无需重置权限。

## Windows 本地构建

日常开发时无需改版本号，也无需在远端创建发布文件。构建需要 Windows x64、Python 3.12、uv、带 MSVC x64 与可再发行文件的 Visual Studio C++ 工具、Rust 和 Node.js。Tauri CLI 使用项目固定版本。

```powershell
uv sync --locked
.venv/Scripts/python tools/bundle.py
Push-Location desktop
npx --yes --package=@tauri-apps/cli@2.13.0 -- tauri build --no-bundle
Pop-Location
```

运行 `desktop/target/release/asoul_vision.exe` 并保留同目录的 `runtime/`。查看 `recognition.log`，确认程序从该目录加载了五份 ONNX，使用了预期设备，并完成了首帧识别。切换到 CPU 再试一次。重建前关闭用到这份运行目录的 App 和评测进程，避免 Windows 文件占用。

## Windows 安装包

```powershell
uv run python tools/release_inputs.py --local
uv run python tools/release_inputs.py --build both
```

`--local` 离线核对五处版本、六个运行文件和复核策略，用 CPU 逐个加载分类器，检查成员与衣款 ID、类别顺序、主模型的未知衣款与局部成员复核分支以及输出维度。通过后列出预期发布文件名。验收候选目录时用 `uv run python tools/release_inputs.py --local --models 候选目录`，不会修改现用模型。

`--build lite` 可在只有模型清单的源码目录单独执行。`--build full` 要求完整权重。`both` 先做 Lite 再做 Full，结果分别保存到 `dist/release/v版本号/`。Tauri 自身的输出目录会复用同一文件名。本地未签名 Full 使用 zlib 缩短打包时间，正式签名包保留 LZMA 压缩，文件大小会有差异。

| 版本 | 模型目录 | 更新文件 |
| --- | --- | --- |
| Full | `runtime/models/` 内置五个 ONNX、复核策略及清单 | `latest.json` |
| Lite | 安装目录的 `models/`，与 `runtime/` 同级。清单随 App 提供 | `latest-lite.json` |

两个版本使用相同的应用 ID，安装时选择其一。Lite 启动先核对随包清单，缺失或摘要不符时显示下载与本地目录入口。更新 Lite 后，如果新清单里的权重变了，就要替换对应文件。Full 无需另行下载模型。两版首次启动均需联网准备 CPU 或 GPU 依赖。

NSIS 固实压缩先收集输入，程序与运行文件的大小会在打包前后输出。日志中的剩余空间还要容纳安装器、卸载器和其他开销。当前构建在不足 32 MiB 时预警，达到 2 GiB 时停止。细节见 [NSIS 数据块实现](https://github.com/kichik/nsis/blob/master/Source/mmap.cpp#L494-L502) 和 [GitHub 单附件限制](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)。训练依赖、标注组件、SAM、素材和已安装的推理环境不应进入任一安装包。

## 标签构建与正式发布

1. 确认本地应用、两种安装包和模型回归结果。同步 `pyproject.toml`、`uv.lock`、`desktop/Cargo.toml`、`desktop/Cargo.lock`、`desktop/tauri.conf.json` 中的版本。检查 `models/manifest.json` 和共享服装目录。
2. 按[魔搭分发流程](modelscope.md)预览、核对分发授权，再上传当前版本的六份模型文件和清单。用干净目录从公开版本下载并校验。不能覆盖已发布版本的内容。
3. 依照 [协作说明](../AGENTS.md)核对远端差异、待发布源码和标签。仅在用户明确授权后提交、推送和建立同名版本标签。
4. 推送形如 `v2.0.0` 的标签会触发 [Desktop release](../.github/workflows/release.yml)。工作流先确定标签对应的提交，两个平台从该提交构建，各自下载并校验魔搭文件。标签触发的测试包保留 7 天，只有手动发布任务才会公开 Release。
5. 获得发布授权后，在 Actions 中从 `main` 运行 Desktop release，填写标签，选择下表中的平台并勾选 `publish`。不勾选时只构建并保存测试包。Windows 签名使用仓库密钥 `TAURI_SIGNING_PRIVATE_KEY` 和 `TAURI_SIGNING_PRIVATE_KEY_PASSWORD`。缺少私钥时可以构建未签名测试包，无法发布 Windows 版。

| `platform` | 启用发布后的行为 |
| --- | --- |
| `both`（默认） | 两个平台并行构建。Windows 验证通过即发布，macOS 就绪后追加。 |
| `windows` | 只构建和发布 Windows Full、Lite。 |
| `macos` | 只构建 Mac Full，向同一标签已公开的 Windows 版本补发。 |

Windows 首发共七个附件，包括两个安装包、两个对应的 `.sig`、两份更新 JSON 和 `SHA256SUMS.txt`。发布前检查草稿、附件名称、大小及摘要。Windows 发布成功后，macOS 排队或失败不会撤回已发布的版本。请单独查看 `publish-windows` 的结果。

Mac 补发先核对标签提交、正式 Release 和六份 Windows 文件的摘要，再追加经过签名验证的 Apple Silicon ZIP，更新 `SHA256SUMS.txt`。同名 ZIP 摘要不一致时停止。若上传 ZIP 后更新校验文件失败，可重跑原任务中的 `attach-macos`，复用原 ZIP。补发保留 Windows 安装包、签名和两份更新清单，也不切换最新版。Mac 使用临时签名，未经 Apple 公证。请在真实 Mac 上检查下载、首次启动和录屏授权。
