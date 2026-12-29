# 当前模型

2.0.0 模型覆盖 157 款服装，主分类器还可以保留成员身份并将衣款标为未知。两份检测器沿用原权重。详见[整帧评测](evaluation.md)。

[魔搭 v2.0.0](https://www.modelscope.cn/models/urlyydesu/asoul_vision/tree/master/v2.0.0) 提供五个 ONNX 模型、复核策略和清单。Lite 用户请按[下载说明](modelscope.md)选择与安装包匹配的目录。

三份分类模型适用 [DINOv3 许可](DINOv3-LICENSE.md)，两份检测模型和项目代码适用 [AGPL-3.0](../LICENSE)。桌面版在 `runtime/` 中附带两份许可。

[运行清单](../models/manifest.json)记录了下列六个文件的 SHA-256 和字节数。切换模型时，使用 [训练与验收](training.md) 中的 `promote` 命令整体更换。`uv run asoul models verify` 会核对各文件和三路分类模型与策略之间的对应关系。

三路衣款模型将 DINOv3 的投影矩阵按每组 32 个权重做 INT8 量化。量化只作用于骨干网络。自行集成时请使用 ONNX Runtime 1.26.0，推理环境需支持 `com.microsoft::MatMulNBits` 的 8 位权重。Mac 和 Windows 使用同一套文件，Core ML 未接管的算子由 CPU 执行。

| 文件 | 用处 |
| --- | --- |
| `person-yolo26n.onnx` | 人物主检测，长边 640；补检时复用同一权重以 960 运行 |
| `person-yolo26s.onnx` | 复查弱候选，补充漏检 |
| `member-outfit-dinov3.onnx` | ViT-B/16 联合识别成员和衣款 |
| `member-outfit-review.onnx` | ViT-L/16 复核低置信度或疑似陌生人物的结果 |
| `member-outfit-visibility.onnx` | 根据局部可见细节复核拒识的人物 |
| `review-policy.json` | 决策阈值、陌生样本系数、易混对与分类权重校验值 |

检测器源自 [Ultralytics YOLO26](https://huggingface.co/Ultralytics/YOLO26)。衣款模型使用 Meta DINOv3 [ViT-B/16](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) 和 [ViT-L/16](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)。模型用成员和衣款 ID 表示类别。程序显示的衣款名取自[统一目录](../catalog/outfits.json)。新增类别需要重新训练。具体分支调用顺序见[推理说明](inference.md)。

## 主分类器接口

2.0.0 主分类器对同一批 N 个人物框输出三组浮点数。它们共享一次骨干推理，顺序与输入框一致。少量需要复核的目标会把三个新视图合成一批，再调用一次主分类器。

| 输出 | 形状 | 内容 |
| --- | --- | --- |
| 联合分类分数 | N × 157 | 按元数据 `pairs` 中的顺序对应成员与衣款 |
| `open_evidence` | N × 177 | 成员、非目标、前景、衣款结构、配色及局部成员复核分数 |
| `unit_pool` | N × 1536 | 归一化特征，用于衣款相似度计算和录播审核分组 |

元数据 `open_set` 包含成员顺序、阈值和各款分数统计，`palettes` 存放训练样本颜色直方图。请通过 [Pipeline](../src/asoul_vision/pipeline.py) 合并复核结果和[未知衣款判断](../src/asoul_vision/open_set.py)。仅取联合分类最高分会跳过非目标、可见度和新款检查。

按模型元数据读取 `open_evidence`。下表使用从零开始、右端不含的切片。较早的模型只包含前 152、159 或 162 列。

| 切片 | 对应元数据 | 含义 |
| --- | --- | --- |
| `0:152` | `open_set` | 按 `members` 排序的五个成员分数、非目标分数、可见度、最近衣款中心相似度和 12 × 12 前景掩码 |
| `152:159` | `joint_members` | 第二组成员分数、衣款细节可读性和局部改色分数 |
| `159:162` | `dual_style` | 配色变化、款式组得分及与该组中心的相似度。后两项按主分类器的首选款式组校准 |
| `162:177` | `portrait_check` | 原图、上半身和头部三个成员判别分支，各五列，按 `open_set.members` 排序 |

每个分支只读取对应裁切方式的五列。镜像复核使用原有的成员、非目标和可见度分数。输入仍为 192 × 192 RGB 图像。复核条件见[推理说明](inference.md)，离线对照见[评测记录](evaluation.md)。

v1.1.0 主分类器使用单路输出，复核模型沿用校准后的 ViT-L/16，未启用额外的成对修正。

兼容 v1.0.0 时要检查模型元数据。主分类器元数据中的 `outfit_adapter=ridge-v1` 表示存在第二路输出。每个框包含与类别一一对应的分数修正量和最后一列接收分数。1.0 版的修正量均为零，仅用接收分数过滤非目标。移植推理代码时要保留两路输出和原框顺序。只使用第一路会绕过这项过滤。

标注台可选用 [SAM 2.1 Hiera Tiny ONNX](https://huggingface.co/cstr/sam2.1-hiera-tiny-ONNX) 的编码器和解码器，下载到 `models/sam/`。这两个文件只用于标注。桌面安装包和正式模型目录均不包含它们。分发前分别核对各上游模型许可与署名要求。
