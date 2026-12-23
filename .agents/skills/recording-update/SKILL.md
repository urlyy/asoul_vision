---
name: recording-update
description: 更新枝江服装图鉴的五人B站录播。按成员查最新缺口，处理录播、打开首中末截图审核页，按用户确认结果合并site/recordings.json并更新字体。适用于“扫新录播”“录播入库”“审核完合并”等请求。
---

# 五人录播更新

从仓库根目录执行。先看 docs/spec.md 的录播格式和本机 .private/AGENTS.local.md（如有）。按请求选择阶段，用户只要求查询时停在 scan，只要求准备工具时不要启动整批处理。遇到已有批次，优先复用该批次，尤其是用户说“我确认好了”时。

## 命令入口

使用项目 Python、Node.js 22+、FFmpeg、ffprobe 和 uv。依赖检查及登录按相邻的 [bili-download](../bili-download/SKILL.md) 操作。录播和审核文件放在仓库外，每批使用一个独立目录。以下是 PowerShell 示例，替换工作目录为本机录播根目录下的实际批次。

~~~powershell
$cli = '.agents/skills/recording-update/scripts/cli.py'
$batch = 'F:/视频for打标/recording-update/20261223'
$py = '.venv/Scripts/python.exe'
& $py -X utf8 $cli --work $batch scan
& $py -X utf8 $cli --work $batch process --downloads 3 --workers 3
& $py -X utf8 $cli --work $batch review
& $py -X utf8 $cli --work $batch merge
& $py -X utf8 $cli --work $batch merge --apply
~~~

## 扫描与判断

- 扫描及下载前先读取 [标题排除词表](exclude_title.json)。只按包含【】的完整标签逐字匹配，不按“游戏”“突击”等裸词过滤。先定位每人最新已收录BV，再过滤新增录播。命中项留在 batch.json 的 excluded，不下载、不识别、不审核、不合并。修改词表后对已有批次执行 & $py -X utf8 $cli --work $batch filter 重新划分 jobs 和 excluded，再重开审核页。保留原始文件和审核记录。

- scan 读取五个官方直播回放系列，按成员从最新向前找到首个已收录BV立即停止，不补历史缺口。默认每人最多两页，每页30条。找不到边界时检查系列归属和登录状态，必要时用 scan --pages 3 等小范围扩大，最多五页，不做全量扫描。报告 batch.json 的 anchors 和新增数。
- 比对同名提示 same_title、标题中的直播日期、场次、成员和已有记录，留意同场异号、联播、测试直播和短片。不同成员视角或仅同日不能直接认定重复。不确定的列出BV、标题和理由请用户判断。用户明确排除时只移除本批 batch.json 中相应 jobs，保留排除前副本，不删除网站原记录。
- process 默认使用3个独立 Node 下载进程和3个独立 Python 识别进程。下载按投稿取任务，选中分P全部就绪后交给识别队列，下载进程立即取下一条。调度进程和 FFmpeg 解码子进程另计。用 --downloads 和 --workers 分别控制并行数，默认均为3。当前环境支持 CUDA 时优先使用。若项目环境只有 CPU，可在 process 后加 --gpu-lib 指向本机已验证的桌面 GPU 环境 Lib/site-packages。用 --workers 1 降低资源占用。不要同时启动两个 process 处理同一批次。
- 复用下载技能的登录状态，下载不高于720P的纯视频流。多P优先无弹幕版，全为弹幕则保留。分P信息在 parts/<BV>.json。拼接选中分P后跳过开头10分钟、末尾5分钟，新批次每5秒识别一次。旧批次未记录 interval_seconds 时沿用10秒，不重跑。按每场每款保留首次、中位、末次，不足三次保留全部。已处理的临时视频会清理；中断后重跑 process 复用完成结果和逐帧断点。
- 检查 results/<BV>.log 和未完成项。时长不足、源视频截断或分P标题不能区分内容时，核对具体视频后告诉用户，不能虚构时间点或把失败当作没有命中。若要改变分P选择，另开批次，不混用旧断点。

## 人工审核与入库

review 打开仅本机可访问的网页。服务运行时提供终端显示的地址。请用户逐条确认、改款或删除，首图有误时点“移除首张”，后面的截图会成为网站位置。审核以 review-decisions.json 为准。可重新打开继续，不代替用户做批量确认。未识别到衣款的录播单独列出。

用户要求入库后先执行 merge 预检，检查未完成项、零命中、删除项和新增数。确认范围明确后执行 merge --apply。只写已确认且网站尚未收录的BV，同场改成同款的记录取最早有效位置。投稿日期用北京时间，保留原分P号和分P内秒数。备份在批次目录，更新字体后重建 .private/recording-preview。若只需重新生成字体和本地预览，运行以下命令。

~~~powershell
& $py -X utf8 $cli fonts
~~~

复核录播清单与衣款页数据一致，报告合并数量和例外项。不要把工作目录、审核截图、字体源缓存加入版本库。未经用户明确要求不发布。
