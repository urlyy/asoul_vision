# B 站下载技能

在 Codex 中用 `$bili-download-cli` 查询 B 站视频的分 P，下载当前账号可用的最高画质视频、纯音频或字幕。视频不含弹幕。

## 在 Codex 中使用

在项目聊天里发送类似下面的请求，替换链接和保存目录。

> 用 `$bili-download-cli` 把 https://www.bilibili.com/video/BV1Zs411o7Ee/ 的第 2 P 下载到 `E:\视频\bili`。用我的 B 站账号扫码登录，选择当前账号可用的最高画质。

只知道 BV 号也可以直接提供。多 P 视频未指定分 P 时，Codex 会先列出分 P 供你选择。只想查看可下载的内容时，可以直接让它列出视频、音频和字幕选项。

首次使用时，Codex 会检查 Node.js 22 或更新版本及本次操作所需的依赖。缺少依赖时，它会说明要下载什么、从哪里下载、装到哪里，并等你同意后再安装。视频和纯音频需要 FFmpeg，扫码需要二维码库。

需要登录时，用哔哩哔哩 App 扫描 Codex 发来的二维码，再在手机上确认。二维码过期时，可以让 Codex 重新生成。

## 下载到哪里

技能会在你指定的目录下为每次下载创建一个独立子目录。视频保存为 `video.mp4`，字幕保存为单独的 `subtitle.srt`。没有指定目录时，默认保存到当前工作目录下的 `downloads/`。

成功后，Codex 会给出实际文件路径。下载失败时，它会说明受影响的分 P 和具体原因。CLI 会清理该次失败下载留下的临时文件。

## 直接运行 CLI

在本 README 所在目录打开终端。先运行第一条命令。如果 `doctor` 返回 `ready: false`，补齐依赖后再执行后续命令。

```powershell
node scripts/cli.mjs doctor --for video --for login
node scripts/cli.mjs login
node scripts/cli.mjs status
node scripts/cli.mjs list BV1Zs411o7Ee --part 2
node scripts/cli.mjs download BV1Zs411o7Ee --part 2 --mode video --out-dir "E:\视频\B 站"
```

`doctor` 返回缺少的项目和 npm 依赖的安装目录。依赖安装命令、纯音频和字幕用法见 [SKILL.md](./SKILL.md)。想清除本地登录会话时，运行 `node scripts/cli.mjs logout`。
