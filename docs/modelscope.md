# 魔搭模型下载与发布

Full 版已内置模型。

## Lite 用户

1. 在 Lite 版中点击「打开 models 文件夹」。
2. 下载[魔搭 v1.0.0 目录](https://www.modelscope.cn/models/urlyydesu/asoul_vision/tree/master/v1.0.0)里的**所有文件**（约 613 MB），全部复制到刚打开的 `models` 文件夹。
3. 重新开启识别。Lite 会用安装包内置的清单校验模型。

复制后的安装目录如下。

```text
安装目录/
├── asoul_vision.exe
├── runtime/
└── models/
    ├── LICENSE
    ├── manifest.json
    ├── person-yolo26n.onnx
    ├── person-yolo26s.onnx
    ├── member-outfit-dinov3.onnx
    ├── member-outfit-review.onnx
    ├── member-outfit-visibility.onnx
    └── review-policy.json
```

已安装 uv 的用户也可以用 [ModelScope Hub CLI](https://pypi.org/project/modelscope-hub/0.7.3/) 下载。以下以 1.0.0 为例，其他版本请替换命令中的版本目录。

```sh
uvx --default-index https://pypi.org/simple --from modelscope-hub==0.7.3 ms-hub download urlyydesu/asoul_vision v1.0.0/person-yolo26n.onnx v1.0.0/person-yolo26s.onnx v1.0.0/member-outfit-dinov3.onnx v1.0.0/member-outfit-review.onnx v1.0.0/member-outfit-visibility.onnx v1.0.0/review-policy.json v1.0.0/manifest.json v1.0.0/LICENSE --revision master --local-dir download
```

命令会保留子目录。将 `download/v1.0.0/` 内的所有文件复制到安装目录的 `models/` 即可。

## 源码环境与 CI

在项目根目录使用 Python 3.12 和 uv。工具通过 `uvx` 调用固定版本的 `ms-hub`，无需在项目环境中安装魔搭 SDK。

```sh
python tools/modelscope_models.py --download --model-dir models
```

默认仓库为 `urlyydesu/asoul_vision`。公开仓库支持匿名下载。访问受限仓库或上传时，`ms-hub` 可复用当前系统用户的魔搭登录状态。工具不接收访问令牌。CI 可通过 `--repo owner/name` 指定模型仓库。

工具会自动核对项目版本，从对应的 `v版本号/` 目录获取六个文件。它会对照源码中的 [models/manifest.json](../models/manifest.json) 核验各文件的字节数和 SHA-256，再检查复核策略与分类器是否匹配。全部通过后，工具才会将六个文件移入目标目录。目标目录中不会留下下载缓存或远端清单。省略 `--model-dir` 时，工具默认将文件放入项目的 `models/`。

## 维护者发布

先在本机准备好六个模型文件及匹配的清单，离线预览路径、哈希值和用户下载命令。

```sh
python tools/modelscope_models.py
```

请核对分发许可、仓库名、目标版本和可见范围。获得发布授权后，用有写权限的账号登录魔搭，再执行上传命令。

```sh
python tools/modelscope_models.py --upload
```

工具创建临时目录，只复制六个已校验的文件和同份 `manifest.json`，再次核验后调用 `ms-hub upload`。模型仓库的 `master` 分支按版本分目录保存，各版本的下载链接形如 `https://www.modelscope.cn/models/urlyydesu/asoul_vision/tree/master/v1.0.0`。请勿在同一版本目录内换用其他权重，以免已发布的安装包校验失败。
