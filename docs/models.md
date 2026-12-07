# 模型与发布快照

| 组件 | 上游与许可 |
| --- | --- |
| 动漫人物检测，YOLOv8 nano | [DeepGHS anime_person_detection](https://huggingface.co/deepghs/anime_person_detection)，模型卡标记 MIT |
| 成员特征，CCIP CaFormer-24 | [DeepGHS CCIP ONNX](https://huggingface.co/deepghs/ccip_onnx)，模型卡标记 OpenRAIL，使用受上游条款约束 |
| 服装特征，DINOv2-S/14 | [Meta DINOv2](https://github.com/facebookresearch/dinov2) 和 [Xenova ONNX 转换](https://huggingface.co/Xenova/dinov2-small)，Apache-2.0 |

具体下载地址包含固定提交，文件校验值见 [sources.json](../models/sources.json)。三个预训练网络冻结。检测使用 640 长边，当前帧人框经运动和低分辨率外观关联维持短时轨迹。显著外观变化重新验证成员。

成员先由 CCIP 岭回归提出候选，再与该成员的跨场次代表向量做余弦核验。通过第一层后才提取 DINO 特征。最终身份门槛同时考虑 CCIP 最近三条参考的平均相似度和 DINO 对同一成员的岭回归分数。阈值用逐成员留出的验证结果估计。

服装从冻结的自监督 DINO 特征建立两组 96 维原型，一组经类内方差正则化和 PCA，另一组经同款跨场次正样本及同成员难负样本的三元组训练。两组余弦分按 80:20 融合。校准同时使用整款留出的服装和临时从衣库移除的已登记款，依据第一候选分数与前两名分差确定接受门槛。

桌面 0.0.2 从 `wardrobe.npz` 加载成员核验权重，默认使用随安装包提供的 `models/outfits.onnx` 为通过成员核验的人框识别衣款。模型覆盖 147 款，输入为 160×160 RGB 人框，按模型自带置信门槛决定是否报出衣名。自定义快照可继续使用其自带的衣款识别器。训练与测试结果见 [模型评测](evaluation.md)。

更新桌面模型时，在仓库根目录更新 `models/wardrobe.npz`，再冻结推理服务并重新编译安装包。CLI 也从同一路径读取默认快照。评测快照只纳入训练划分中的已登记款，配色衣库的训练命令复用未改动图像与人框的编码缓存。
