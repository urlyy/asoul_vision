# 图片、录播和实时识别

图片、标注台和实时 App 共用 [Pipeline](../src/asoul_vision/pipeline.py)。默认从 `models/` 读取两个检测模型、三个分类模型和 `review-policy.json`，从 [服装目录](../catalog/outfits.json) 读取衣名。模型以成员和衣款 ID 为准，同名衣款可以属于不同成员。更名后重启识别进程即可读取新名称。新增目录项需要训练相应的类别后才能被识别。

## 处理单张图片

在项目环境运行以下 Python 代码。输入是按 RGB 排列的原图像素，框使用原图坐标 `(左, 上, 右, 下)`，右边和下边不计入裁图。

```python
from pathlib import Path

from asoul_vision.data import rgb
from asoul_vision.pipeline import Pipeline

pipeline = Pipeline()
image = rgb(Path("desktop/probe.webp"))
people = pipeline.predict(image, include_rejected=True)
for person in people:
    print(person["box"], person["member"], person["outfit_id"], person["outfit"])
```

默认的 `predict(image)` 只返回确认的成员和衣款。加上 `include_rejected=True` 可以查看检出但未确认的人物框，标签为空，`outfit_status` 为 `unknown`。已有人工框时可直接调用 `pipeline.classify(image, boxes)`，结果顺序与输入框一致。标注台可另外用 SAM 生成像素蒙版，识别本身只需要人物框。

1. YOLO26n 将图片长边缩放到 640 像素。如果检出的人物框分数都达到 0.50，单图检测就直接返回结果。出现弱框或未检出人物时，程序会按需调用 YOLO26s 和共享主检权重的 960 像素分支，交叉确认检测结果。
2. 联合分类器每批最多处理 4 个人物框，直接比较成员与衣款组合。置信度等于最高分加上前两名的加权分差。`outfit_score` 是胜出类别的原始分数，不能当作概率，也不能跨模型比较。
3. 主分类器置信度低或疑似检出陌生人物时，程序会调用复核分类器。复核仍未通过时，局部模型再检查可见细节。遇到已知易混的组合，即使几次判断一致，程序也可能不返回标签。[复核逻辑](../src/asoul_vision/cascade.py) 按各模型的门槛判断。
4. v1.1.0 的主分类器只输出衣款分数。加载带有 `outfit_adapter=ridge-v1` 的旧模型时，程序还会在复核结束后检查第二路输出中的非目标判定分数。负分会将结果设为未知，并停止向跟踪器提供该框的衣款候选。关闭复核时仍会检查这个分数。

## 选择模型组合

桌面版 Full 和 Lite 都使用五个模型。下面的示例适用于 Python 单图识别。修改 `count` 后重新创建 `pipe` 即可切换组合，同一实例可以处理多张图片。

```python
from pathlib import Path

from asoul_vision.cascade import ReviewedDetector
from asoul_vision.data import rgb
from asoul_vision.pipeline import Pipeline

count = 5  # 可选 2、3、5
if count not in (2, 3, 5):
    raise ValueError("模型数应为 2、3 或 5")
pipe = Pipeline(cascade=count == 5)
if count == 3:
    pipe.detector = ReviewedDetector(pipe.detector)

print(pipe.predict(rgb(Path("desktop/probe.webp"))))
```

| 模型数 | 启用的模型 | 权重合计 | 取舍 |
| --- | --- | ---: | --- |
| 5（默认） | 两个检测器、主分类器、复核分类器和局部模型 | 约 611 MB | 优先减少误认，证据不足时保留未知结果 |
| 3 | YOLO26n、YOLO26s 和主分类器 | 约 152 MB | 保留人物补检，跳过衣款复核 |
| 2 | YOLO26n 和主分类器 | 约 114 MB | 权重最小，容易漏掉弱检测框 |

权重大小按[模型清单](models.md)中的文件计算。切换组合只影响该 Python 实例，桌面版仍需完整的模型文件。

以下为 v1.0.0 的模型组合对照。新模型结果见[整帧评测](evaluation.md)。在同一批 1,251 张截图的 1,744 个标注人物中，两模型漏检 34 人，三模型和五模型各漏检 17 人。匹配到标注后，三模型认错 2 人、拒识 0 人，五模型认错 0 人、拒识 3 人。两者另有 19 和 17 个未匹配到标注的框显示了标签。这项对照不包含视频跟踪。

如需单独评估局部模型的作用，可在 [OutfitReviewer.review](../src/asoul_vision/cascade.py) 中跳过 `self.specialist.check(...)`，保留陌生样本判断和易混衣款规则。这样可以对比四模型的输出，初始化时仍会加载局部权重。

## 视频与屏幕

`asoul_vision.video.stream_predictions(path, start=120, duration=10)` 按秒定位本地录播，逐帧返回时间、尺寸和人物列表。本地文件同步分类。HTTP(S)、RTSP、RTMP 直连视频流和桌面采集使用异步分类，同时最多运行一个分类任务。网页链接需先解析或下载。直播流不支持按文件时间定位。

[Live](../src/asoul_vision/live.py) 每次更新画面时都会检测和跟踪人物，通常每隔 0.45 秒对同一人重新分类。多人画面中，额外的候选框要连续两次匹配才会被采纳。弱框只能短暂延续已确认的轨迹。检测到切镜时，程序会重置跟踪。每次最多处理 12 个候选框，最多显示 10 人。设置 `temporal=False` 会关闭弱框延续、连续帧补检和衣款记忆，仍保留轨迹与分类调度。如需独立评测每一帧，可逐帧调用 `Pipeline.predict`。

## 性能与限制

在 Windows 自动模式下，CUDA 负责首次推理。检测模型连续三次耗时超过 16.7 毫秒且系统可用提交额度至少为 4 GiB 时，程序才会在后台尝试 CPU 检测。分类模型只在推理失败时按需加载备用模型。闲置的 CPU 检测副本在 30 秒后释放，剩余提交额度低于 3 GiB 时提前释放。低于 768 MiB 时暂停屏幕采集，恢复到 1,536 MiB 后继续。

在 Windows 测试机（Ryzen 7 9700X、RTX 5060 Ti 16 GB、32 GiB 内存）上，用桌面推理环境按 30 帧/秒输入相同的 300 帧录播。帧耗时只计 `Live.update` 主线程。进程提交量包含推理运行库和视频解码缓冲。测试没有启动屏幕采集和叠加窗口。

| 衣款权重 | 峰值提交量 | 结束时物理工作集 | 主线程平均耗时 | 主线程 P95 |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 4,932 MiB | 1,510 MiB | 10.66 ms | 15.92 ms |
| INT8 | 3,511 MiB | 1,472 MiB | 11.07 ms | 20.42 ms |

量化主要减少系统提交额度的占用。此次单段回放的主线程耗时略有增加。

主线程耗时不含后台分类完成前的等待。画面拥挤、运动模糊、只露出少量衣料时，可能出现漏检、误判或延迟。手工指定整图作为人物框会跳过检测筛选，陌生人物的误报风险会升高。整帧评测、视频标注帧回放与实际屏幕识别需分开报告。
