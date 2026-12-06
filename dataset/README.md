# 数据集

从 [最新 Release](https://github.com/urlyy/asoul_vision/releases/latest) 下载所有 `dataset-*.zip`，打开后把包内 `dataset/` 文件夹里的内容解压到仓库的 `dataset/` 目录。解压后的结构应与下面一致：

```text
asoul_vision/
├── src/
├── models/
├── docs/
│   └── dataset.md          数据卡：来源、标注口径与许可
└── dataset/
    ├── images/             原图，文件名为内容的 SHA-256
    ├── masks/              灰度蒙版 PNG，贴回人物框左上角可还原
    ├── annotations.jsonl   数据入口，每行一张原图
    ├── outfits.json        服装目录与默认衣名
    ├── novel.json          整款留出测评使用的衣款
    ├── summary.json        当前样本数量与划分
    └── README.md
```