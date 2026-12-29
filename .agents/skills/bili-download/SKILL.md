---
name: bili-download
description: 用 B 站 BV 号或视频链接查询分 P，按需扫码登录，并下载当前可用的最高画质视频、纯音频或字幕到用户指定的目录。
---

# B 站下载

CLI 入口是本技能目录下的 `scripts/cli.mjs`。从用户当前目录调用时，使用脚本绝对路径。链接中提取完整 BV 号，保留用户指定的分 P、字幕、登录要求和保存位置。

## 初次使用

1. 运行 `node --version` 检查 Node.js 22 或更新版本。如果缺失或版本过低，告知用户需要 Node.js 和随附的 npm，询问是否下载和安装。[Node.js 官方下载](https://nodejs.org/en/download)
2. 按任务检查依赖，例如 `node <脚本路径> doctor --for video --for login`。可重复使用 `--for`，可选 `list`、`video`、`audio`、`subtitle` 和 `login`。仅在需要扫码时检查 `login`。已指定 FFmpeg 路径时同时传入 `--ffmpeg "<可执行文件的绝对路径>"`。即使退出码为 1，也要读取 JSON 中的 `dependencies` 和 `runtime`。
3. 安装前告诉用户缺少哪项、用途、下载来源和安装位置，等用户同意后再执行。缺 npm 包时先用 `npm --version` 确认 npm 可用。npm 将依赖装到 `doctor` 返回的 `runtime` 目录。把命令里的占位符替换为实际路径，每次只传入缺少的包。下载视频或纯音频需要 FFmpeg，优先使用已安装的版本或用户指定的可执行文件。获准下载后，可使用官方页面提供的对应平台构建，并通过 `--ffmpeg` 使用解压后的绝对路径。[B 站接口库](https://www.npmjs.com/package/@renmu/bili-api) · [二维码库](https://www.npmjs.com/package/qrcode) · [FFmpeg 下载](https://ffmpeg.org/download.html)

```text
npm --prefix "<runtime 绝对路径>" install --ignore-scripts --save-exact "@renmu/bili-api@2.15.2" "qrcode@1.5.4"
```

默认运行目录位于 Windows 的 `%LOCALAPPDATA%/bili-download-cli/runtime`，或 macOS / Linux 的 `${XDG_STATE_HOME:-$HOME/.local/state}/bili-download-cli/runtime`。安装完成后按原任务重跑检查，成功后继续。用户拒绝时，仍可执行现有依赖支持且符合原请求的操作。

## 登录和选择

- 用户要求用自己的账号时先查 `status`。用户明确要求扫码、会话失效或账号不符时，需要新登录。若用户尚未同意扫码登录，先询问。用户未指定账号且访客权限足够时，可以直接下载。
- 启动 `login` 时保留可轮询的命令会话，尽快取得 stderr 中的 PNG 路径。在登录命令仍在运行时把图片展示给用户，或提供可打开的本地 PNG 链接。请用户用哔哩哔哩 App 扫码并在手机上确认。接着轮询同一进程，等命令退出成功后用 `status` 核实。登录命令最多等待约三分钟，结束时删除 PNG。二维码过期时告诉用户，可在用户准备好后重新生成。会话由 CLI 保存，避免读取、展示或索取 Cookie。
- 用 `list BV号 [--part 分P]` 查询。多 P 且用户未选时，列出分 P 供选择；用户已指定的选项直接采用。用 `selected.choices` 确认当前会话实际可用的画质、音频和字幕，并检查 `mediaError`、`subtitleError` 和 `subtitleStatus`。登录后重新查询对应分 P。同种语言有多条字幕时，使用字幕 ID。

## 下载和交付

```text
node <脚本路径> download <BV号> --part 2 --mode video --out-dir "<目标目录>"
node <脚本路径> download <BV号> --part 2 --mode audio --out-dir "<目标目录>"
node <脚本路径> download <BV号> --part 2 --mode subtitle --subtitle <字幕ID> --out-dir "<目标目录>"
```

单 P 可省略 `--part`。视频或音频可附加 `--subtitle <字幕ID>`，字幕单独保存为 SRT。视频输出不含弹幕。

每个分 P 选择当前会话实际可下载的最高画质档，同档选最高码率，不设分辨率上限。录播抽帧、分段下载等脚本也要复用 [tracks](scripts/bili.mjs) 返回的 `video`，不能另设画质上限。下载失败只重试同一流的备用地址，不自动降档。用 `list` 的视频选项和 `download` 的结果核对 `quality`、`width`、`height`、`frameRate` 和 `bandwidth`。如果片源或账号只提供较低画质，按实际档位说明。

将用户给定的目录解析为相对于其原工作目录的绝对路径，并用 `--out-dir` 传入，含空格或中文的路径按一个参数传递。CLI 会在这个目录下创建单次任务子目录。用户未给路径时，可使用其工作目录下的 `downloads`。

等进程退出后检查退出码和输出。成功时核对 JSON 的 `files` 路径都在指定目录内并存在，再向用户给出文件链接、实际分 P 和画质。失败时汇报 stderr 的具体原因和受影响的分 P，说明这次是否生成文件。需要用户操作时给出对应动作，例如重新扫码或提供 FFmpeg 路径。临时下载或封装失败时，CLI 会清理本次未完成的任务文件。

扫码、视频信息与播放流查询沿用 biliLive-tools 采用的 `@renmu/bili-api`。[参考实现](https://github.com/renmu123/biliLive-tools/blob/98f9004aa79bca900c861ed2f8bd57c555431047/packages/shared/src/task/bili.ts)
