# asoul_vision 人物与服装数据集 v0.1.0

将每个数据 ZIP 内 `dataset/` 文件夹里的内容解压到仓库的 `dataset/` 目录。每个分卷都是独立 ZIP。数据入口为 `dataset/annotations.jsonl`，UTF-8 编码，每行一张原图。样本来自五位成员的直播录播、人工整理的设定图和已确认单人裁图。录播的 `source` 为 B 站 BV 号，可通过 https://www.bilibili.com/video/ 加 BV 号定位来源。

| 字段 | 含义 |
| --- | --- |
| id, image, width, height | 原文件 SHA-256、相对路径和标注坐标系宽高。读取有 EXIF 方向的录播图时先校正方向 |
| source, group, split | 来源标识、互斥划分组、train / val / test |
| original_name | 标注时的原始文件名。图鉴优先显示录播 BV 号，其他图片显示原始文件名 |
| annotation_scope | `outfit_cards` 表示这张原图只列出公开数据集中保留的人物服装卡 |
| people[].member, outfit_id | 成员英文键和跨版本服装 ID，默认衣名见 outfits.json |
| people[].box, roi | 原图上的人物框与建议服装区域，均为左上包含、右下不包含的像素坐标 [x1,y1,x2,y2] |
| people[].mask, mask_kind | 与人物框同尺寸的灰度 PNG，贴回人物框左上角即可还原。rectangle 是整个人框，silhouette 含轮廓信息 |
| people[].clothing_mask, angle | 可选的局部服装蒙版，以及原标注所记角度 |

首批数据以 7,983 张经确认的录播人物卡片与 439 个设定图视图为输入。人工跳过的误检区域不计入标注。原图仍有人物待审时，只导出其中已通过的人物裁图，kind 为 approved_crop，origin_id 保留原图哈希。检测器评测使用 kind 为 frame 的完整录播图。设定图标记为 sheet。

首批数据按同一衣款组合比较整图和人物缩略图，折叠近重复画面。补充数据沿用已有录播划分。无法追溯录播的早期单人裁图与设定图归入训练。当前数量见 [summary.json](summary.json)。网页逐款展示样本数与划分组数。单一来源的衣款缺少跨来源评测依据。novel.json 中的衣款用于整款留出测评。

图鉴与数据分卷使用同一份 `annotations.jsonl`。去重单位是单个人的服装卡。同一成员同一衣款的候选按人框比例、蒙版轮廓、感知指纹和前景颜色比较。跨录播只比较含人物轮廓蒙版的卡，并使用更严格的门槛。每张候选直接和保留卡比较，保留遮挡、侧脸、手势和可见服装细节有明显变化的画面。

原图有保留卡时随数据包提供。同屏其他卡的去重结果独立。检测器完整人框评测跳过标记为 `outfit_cards` 的记录，历史评测使用当时冻结的清单。在仓库根目录运行 `uv run --locked python tools/deduplicate.py` 可生成候选报告，报告记录原图哈希、图中人物序号、对应保留卡和各项距离。

人工标签、蒙版和划分清单按 CC BY 4.0 提供，署名 asoul_vision 数据集贡献者。录播画面与角色设定图的权利归各自权利人，数据标注许可仅覆盖贡献者制作的标注。相关成员为贝拉、嘉然、乃琳、心宜、思诺。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

