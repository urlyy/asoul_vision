# 本地数据集

数据集暂不公开。克隆仓库后，以下目录只有空的 `.gitkeep` 文件。标注台和同步命令会在本机生成实际数据。

| 目录 | 存放内容 |
| --- | --- |
| `review/frames/` | 标注原图，由标注台统一导入和管理 |
| `images/` | 同步后的训练原图 |
| `masks/` | 通过审核的人物蒙版 |
| `splits/` | 样本选择和划分记录 |

## 从自己的图片开始

在仓库根目录运行 `uv run --group annotation asoul annotate`。按[标注指南](../docs/annotation.md)导入图片、标注人物和衣款，审核通过后再运行以下命令。

```sh
uv run asoul dataset sync --dry-run
uv run asoul dataset sync
uv run asoul dataset check
```

第一条命令预览变更，第二条更新训练快照，第三条检查图片、蒙版和标注是否一致。

审核库、标注清单、训练划分和缓存都留在本机。请勿用 `git add -f` 提交这些文件。文件格式与备份方法见[数据集维护说明](../docs/dataset.md)。
