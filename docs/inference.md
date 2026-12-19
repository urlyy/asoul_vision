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
3. 主分类器置信度低或疑似检出陌生人物时，程序会调用复核分类器。复核仍未通过时，局部模型再检查可见细节。遇到已知易混的组合，即使几次判断一致，程序也可能不返回标签。[复核逻辑](../src/asoul_vision/cascade.py) 按各模型的门槛判断。做对照实验时，可用 `Pipeline(cascade=False)` 只加载主检测器和主分类器。

4. 主分类器还会为每个框输出一个非目标判定分数。1.0 版在复核结束后检查这个分数。负分会将结果设为未知，并停止向跟踪器提供该框的衣款候选。这个判断也适用于关闭复核的单模型对照。

## 视频与屏幕

`asoul_vision.video.stream_predictions(path, start=120, duration=10)` 按秒定位本地录播，逐帧返回时间、尺寸和人物列表。本地文件同步分类。HTTP(S)、RTSP、RTMP 直连视频流和桌面采集使用异步分类，同时最多运行一个分类任务。网页链接需先解析或下载。直播流不支持按文件时间定位。

[Live](../src/asoul_vision/live.py) 每次更新画面时都会检测和跟踪人物，通常每隔 0.45 秒对同一人重新分类。多人画面中，额外的候选框要连续两次匹配才会被采纳。弱框只能短暂延续已确认的轨迹。检测到切镜时，程序会重置跟踪。每次最多处理 12 个候选框，最多显示 10 人。设置 `temporal=False` 会关闭弱框延续、连续帧补检和衣款记忆，仍保留轨迹与分类调度。如需独立评测每一帧，可逐帧调用 `Pipeline.predict`。

## 性能与限制

下表记录了重构前的测试结果。测试机运行 Windows，配有 Ryzen 7 9700X、RTX 5060 Ti 16 GB 和 32 GiB 内存。CUDA 和 CPU 两种模式使用同一组生产权重，各回放一次相同的 9 段录播（1080p，30 帧/秒）。统计范围仅限识别进程，包含模型加载时的采样峰值，未计入视频解码、桌面采集与界面绘制。

| 设备 | 每秒处理的新视频帧 | 新帧主线程 P95 | 工作集峰值 | 专用显存峰值 |
| --- | ---: | ---: | ---: | ---: |
| CUDA | 29.6 | 19.9 ms | 1.61 GiB | 2.78 GiB |
| CPU | 29.3 | 38.8 ms | 2.23 GiB | 0 GiB |

主线程耗时不含后台分类完成前的等待。画面拥挤、运动模糊、只露出少量衣料时，可能出现漏检、误判或延迟。手工指定整图作为人物框会跳过检测筛选，陌生人物的误报风险会升高。整帧评测、视频标注帧回放与实际屏幕识别需分开报告。
