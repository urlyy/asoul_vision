# 桌面模型训练与验收

`asoul train` 在新目录训练候选，`asoul compare` 比较新旧模型，`asoul promote` 在明确指定备份和 `--apply` 后才切换。默认推理使用两份 YOLO26 检测器、三份 DINOv3 衣款分类器和一份复核策略。以下命令都在仓库根目录运行。

## 2.0 训练范围

先对 8,143 张审核图重新划分，再向训练集补入 9 张。最终数据集有 8,152 张图片、11,674 个人物标注，覆盖 157 款服装。训练、验证和测试分别有 6,585、785 和 782 张图片。训练划分中预留 127 张回归图，实际拟合使用 6,458 张图片、9,263 个人物标注。验证有 779 张整帧和 6 张局部标注，测试有 772 张整帧和 10 张局部标注。两份检测器沿用原权重。后续新增画面继续按冻结划分增量分配。

### 候选与桌面模型的区别

| 阶段 | 目录示例 | 可验证的能力 |
| --- | --- | --- |
| 衣款训练和复核校准 | `$run/models` | 目录内衣款和复核规则 |
| INT8 量化 | `$run/int8/models` | 量化前后的精度、大小与速度 |
| 基础未知衣款分支 | `$run/open-set/models` | 152 列证据，含成员、可见度和非目标判断 |
| 当前桌面模型 | `models` | 177 列证据，另有联合成员判断、分款校准、结构与配色、局部成员复核 |

下文的训练命令可生成前三种候选。仓库未提供从头复现最后一行全部分支的命令。运行现有桌面模型只需要[与清单匹配的六个文件](models.md)。准备切换时，先对候选做[桌面接口预检](#手动切换和回滚)，再用同一个目录完成评测和切换。

## v1.1.0 训练范围

审核库同步后有 7,590 张图片、10,517 个人物标注，覆盖 148 款服装。按冻结划分和审核选择，衣款训练使用 4,921 张图片中的 6,752 个人物标注，验证使用 1,223 张标注齐全的整帧。两份 YOLO26 检测器沿用原权重。

思诺「怪盗-紫」有 24 张视频帧和 4 张设定图，全部用于训练。检查这批图片可以确认模型能否识别新款。评估新款的泛化能力还需要另行审核与训练样本无近重复的画面。

## 1.0 版训练范围

这一版保留原有的两份 YOLO26 权重。衣款训练使用 5,897 张图片中的 8,087 个人物标注，共 147 款。B/16 主分类和 L/16 复核各训练 16 轮，从第 3 轮开始微调最后 4 个块，再按检测器实际裁出的画面校准。局部可见性模型训练 7 轮。验证时同时检查完整画面、遮挡和只露出上身的裁剪。

额外拒识分支使用上述目标标注和 4,267 个非目标样本，结合主分类器的中间层纹理与最终特征。15,221 个增强视图在内存生成。单独加入近景正样本，减少把局部衣服误判为海报的情况。常规训练命令生成的候选未必包含这一分支。接入时请检查[模型输入输出约定](models.md)，分别比较目标召回和非目标误报。

1.0 版的主分类置信度低于 6 时转交大模型复核。即使分数超过门槛，陌生样本判断也能触发复核。门槛保存在复核模型元数据中，随权重一起校准。复核门槛与最终是否显示衣款的门槛用途不同。

## 建立独立训练环境

以下 PowerShell 示例需要 Python 3.12、uv 及支持 CUDA 12.8 的 NVIDIA 环境。安装在独立目录，保持桌面推理环境不变。

~~~powershell
uv venv --python 3.12 .venv-train
$py = ".venv-train/Scripts/python.exe"
$asoul = ".venv-train/Scripts/asoul.exe"
uv pip install --python $py torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python $py -r tools/requirements-training.txt
uv pip install --python $py --no-deps -e .
& $asoul train --help
~~~

只用 CPU 时把 PyTorch 安装源末尾的 `cu128` 换成 `cpu`，训练命令加 `--device cpu`。依赖清单使用 CPU 版 ONNX Runtime，PyTorch 仍可用 CUDA 训练。需要测 GPU 推理速度时，使用已安装本项目及 CUDA 版 ONNX Runtime 的独立推理环境运行评测命令。不要把多个 ONNX Runtime 发行包叠装在同一环境中。

## 准备输入

训练前按[本地数据集](../dataset/README.md)预检、同步和校验。新增图片自动划分。比较新旧模型时使用相同的冻结评测集，并单列旧模型训练时见过的样本。

- `dataset/annotations.jsonl` 引用已审核原图、人物框、衣款 ID 和蒙版。`dataset/training-partition.json` 冻结当前划分。`dataset/splits/selection.json` 保存审核选择及专项留出，续训检测器还需要 `dataset/splits/context.json`。可选的 `dataset/splits/regressions.json` 描述历史回归场景，原图需另备。
- `models/` 中的 `person-yolo26n.onnx` 和 `person-yolo26s.onnx` 是已有检测器。可以用 `--detectors` 指向其他目录。若要续训，需要另外准备对应的未融合 PyTorch 检查点。
- 在 Meta 模型页获取 [DINOv3 ViT-B/16](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) 与 [ViT-L/16](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) 的 `config.json` 和 `model.safetensors`，各放一个目录。
- 可选的陌生人物清单是 JSON 数组，每项形如 `{"split":"train","image":"negatives/001.jpg"}`。路径相对工作目录。只对已核实不属于目标成员的训练图片使用这项监督。未匹配的检测框可能包含漏标人物，不能直接作陌生样本。验收用的外部图需单独留出。

### 画廊样本的使用范围

训练衣款主干、适配检测框、训练成对比较和可见性模型时，脚本会读取训练集里所有未被审核清单排除的人物。其中包括设定图 `sheet` 和只标注了部分人物的画面 `annotation_scope=outfit_cards`。

整帧检测和正式评测只用标注齐全的场景。训练检测器时还可以使用 `context.json` 中逐人复核过的训练帧。近重复画面应按可见内容隔离，录播编号仅供溯源。脚本在内存里生成旋转、裁剪、遮挡及换背景视图。

若验证集或测试集含部分标注的图片，`asoul compare` 在 `val_cards` 或 `test_cards` 中单独报告人工框上的衣款分类结果。这些分数不包含人物检测，也不计入整帧指标。

### 用整个画廊拟合，另配独立校准集

若需要把旧验证、测试和专项留出的卡片也纳入衣款训练，另外准备一份已经逐人审核的真实整帧数据集。先在两个源目录分别完成 `asoul dataset sync`，再用 `compose` 生成新目录。源目录与原有划分均保持不变。

~~~powershell
& $asoul dataset compose --dataset dataset --validation data/independent-camera --output runs/full-gallery
& $asoul dataset check --dataset runs/full-gallery
~~~

在下文训练命令中将 `--dataset` 的值改为 `runs/full-gallery`。新目录的训练侧包含原画廊全部已审核人物，另一个库的完整帧用于选轮次和校准。校准库不能含设定图、仅标部分人物的画面或训练侧没有的衣款。合并会检查图像摘要和同款人物前景的近重复，发现重叠时先在校准库换用其他画面，再同步并重试。相同录播编号本身不会导致拒绝。

输出目录必须尚不存在，且在两个源目录之外。原图和蒙版优先使用硬链接，跨卷时复制，请将这些文件视为只读。调整标注应在源库完成，然后重新同步、组合。生成的新目录只有 `train` 和 `val`，没有独立测试集。不要用新校准集或已纳入拟合的旧测试帧报告泛化成绩，最终验收需另留未参与训练与校准的真实画面。

## 训练候选

示例沿用已有检测器，训练主分类器、复核分类器和局部模型，完成复核策略校准。把输入路径换为本地实际目录，先查看各阶段的命令，确认后再开始训练。

~~~powershell
$run = "runs/outfit-candidate"
$fit = @("--dataset", "dataset", "--output", $run,
         "--base-backbone", "pretrained/dinov3-vitb16",
         "--large-backbone", "pretrained/dinov3-vitl16",
         "--detectors", "models")
& $asoul train @fit --dry-run
& $asoul train @fit
~~~

只补充训练侧样本、类别、验证和测试划分以及专项留出集合均未变时，可以在新目录的训练命令中加 `--initial-outfits 之前的训练目录 --epochs 3`。程序对照原目录的 `held-out.json` 与 `run.json`，检查验证和测试图片的 ID、所属划分、`exclude_from_fit` 清单与两份检查点的摘要。缺少记录、旧凭证未涵盖专项留出或重新划分后应从预训练骨干重新训练。程序分别读取 `B/best.pt` 和 `L/best.pt`，核对类别顺序和骨干权重，以较小学习率从第一轮继续训练分类头和最后四个块。新增样本仍需隔离近重复。切勿把这份续训权重用于证明旧衣款从未见过。

如果要从已选中的 n、s 双头检查点续训并使用外部负样本，在运行前把下列参数加入 `$fit`。复用命令时应选择新的输出目录。

~~~powershell
$fit += @("--initial-n", "checkpoints/n/best.pt", "--initial-s", "checkpoints/s/best.pt",
          "--external", "negatives/people.json", "negatives/characters.json")
~~~

首次建立人物检测器时，可单独运行下面的命令。省略 `--initial` 会下载对应的 [Ultralytics YOLO26](https://github.com/ultralytics/assets/releases/tag/v8.4.0) 初始权重并核验摘要。显式提供的检查点应来自可信来源。近景重复次数可按需调整。

~~~powershell
foreach ($size in "n","s") {
  $d = "runs/detector-$size"
  & $py -m asoul_vision.training.person.train --size $size --dataset dataset --output "$d/base"
  & $py -m asoul_vision.training.person.train --size $size --dataset dataset --initial "$d/base/best.pt" --context-manifest dataset/splits/context.json --epochs 8 --lr .00020 --output "$d/context"
}
& $py -m asoul_vision.training.person.train --size n --dataset dataset --initial runs/detector-n/context/best.pt --context-manifest dataset/splits/context.json --closeup-repeats 4 --epochs 8 --lr .00018 --output runs/detector-n/closeup
New-Item -ItemType Directory -Path runs/detectors
Copy-Item runs/detector-n/closeup/person-yolo26n.onnx runs/detectors/
Copy-Item runs/detector-s/context/person-yolo26s.onnx runs/detectors/
~~~

将 `--detectors` 指向 `runs/detectors`。检查补检效果见[检测器专项评测](#检测器专项评测)。

### 每阶段做什么

| 阶段 | 输入和结果 |
| --- | --- |
| `base`、`large` | 从 B、L 预训练权重各训练 16 轮，默认批量 28、12。前两轮只训练分类头等新参数，从第三轮起微调末四个 Transformer 块。 |
| `person-n`、`person-s` | 只有同时指定两份检查点才执行。各续训 8 轮，n 对可用轮廓额外采样 4 次近景。输出保留双头检查点与单头推理图。 |
| `base-readout`、`large-readout`、导出和初校 | 用 n 的实际检测框适配分类头。若有续训则用续训后的 n。以完整验证帧选门槛，主模型错报预算 1.8%，L 为 1.2%，空背景另计 2%。 |
| `visibility`、导出和初校 | 以适配后的 B 为初始权重训练 7 轮。额外训练局部、半身和遮挡视图，初校错报预算 1.2%。 |
| `proposals`、`features`、`comparison`、`review-export` | 保留 n 的高分框，用 s 确认弱框。读取本次 B/L 校准值。仅对需转交的候选比较 L 前五名，成对训练用同成员难负样本。普通成对与加入监督对比损失的分支按验证 F1 选择，同分优先普通分支。两者均未改善时沿用校准后的 L。此阶段不含完整的 960 补检与可见性复核。 |
| `policy` | 按将要交付的 n/s 运行完整检测。用训练人框和负样本拟合陌生判别器，对重排后的 L 和可见性模型做最终校准。输出 `$run/models/` 和 `$run/models.review.json`。 |
| `continued-policy` | 仅续训检测器时执行。另用新 n/s 完成同样的最终校准，输出 `$run/continued/models/`。两套候选都需独立验收。 |

最终校准使用完整验证帧、22% 和 32% 的上身视图、半身视图和空背景块。还可以加入训练集中的陌生人物图片和这些图上的检测框。每个复核分支分别搜索最高分与前两名分差的阈值组合。所选组合须拒绝所有已知陌生负样本，并满足空背景和错报预算。随后再计算易混对及可见性复核条件。这些约束只适用于单个分支和已提供的样本，仍要用新的陌生人物图片单独测试整条流程的误报情况。

每个阶段独立启动 Python 进程。`--through features` 等参数可停在指定阶段，`--resume` 按 `run.json` 核对命令、输入清单、训练与验证原图和蒙版、权重及已记录的产物摘要后跳过完成项。中断发生在某阶段内部时，从该阶段重新开始，保留原产物的阶段可能要求换新目录。原图、蒙版、清单或模型改变后另开一轮。不要跨数据版本复用比较特征。

复现时请核对 `run.json` 中的样本数量与来源、`pairs/report.json` 中的分支选择、`models.review.json` 中的校准记录和 `models/manifest.json` 中的权重摘要。

## 导出 INT8 衣款模型

魔搭分发的衣款模型已经量化，无需再次转换。训练和校准完成后，用含完整清单的 FP32 模型目录作为输入，输出到新目录。工具会保留检测器、分类头、拒识规则和阈值，更新复核配置中的摘要和整套清单。转换工具和桌面推理都使用 ONNX Runtime 1.26.0。

~~~powershell
& $py tools/quantize_outfits.py --source "$run/models" --output "$run/int8/models"
~~~

先用相同的验证集和测试集对比原版，分别统计衣款错认、漏认和非目标误报。在同一段录播上比较峰值提交量、物理内存工作集和主线程帧耗时。量化后的权重体积不能直接代表进程节省的内存。

### 训练成员与可见度分支

在量化后的单输出主分类器上拟合基础分支。输出到新目录，保留量化前后的模型以便对照。

```powershell
$candidate = "$run/open-set/models"
& $py -m asoul_vision.training.outfit.open_set --models "$run/int8/models" --output $candidate
```

如已有人工核实的非目标框，可在上述命令末尾加 `--guests runs/guests.json`。文件为本地 JSON 对象，键是训练图片的 SHA-256，值是人工核实的非目标框数组，坐标为 `[左, 上, 右, 下]`。不要把未标注人物自动当成陌生人。没有人工负例时只有背景块参与非目标监督。正式验收应保留未用于拟合的陌生角色和物品。

成员和可见度分支共用主分类器的全局、前景及分区特征。只在训练集上拟合权重、衣款中心与颜色参照。遮挡、模糊、只见脸的模拟画面在内存中生成。判别门槛使用验证集校准。验收未知款时应在训练前整款留出，已被骨干网络学习的类别不能作为真实新款报告。

### 本地默认模型的局部成员复核

当前桌面模型采用[结构和配色分支](evaluation.md)和局部成员复核。重新训练时须使用与待部署模型相同的编码器和特征归一化参数。更换编码器后需要重新拟合，不能沿用旧的局部判别权重。

局部成员复核只使用训练划分中允许拟合的人物框。每个框缩放为 192 × 192 RGB 图，按行、列取原图、上半身 `[:125, 12:180]` 和头部 `[:72, 24:168]`。两个局部用双线性插值还原到 192 × 192。分别提取三组 `unit_pool`，按 `open_set.members` 顺序生成五列独热目标。分别对特征和目标去均值，用正则系数 1 的岭回归求三个权重矩阵。偏置为目标均值减去特征均值与权重的乘积。三组权重和偏置按原图、上半身、头部顺序拼接，在主模型内用一次 `Gemm` 输出 15 列分数，见[模型接口](models.md)。

留出款实验须独立使用 140 类编码器和对应训练数据拟合上述分支，不能使用 157 类模型的特征或复核分类器。评估时逐人对照新旧结果，分别检查误认旧款、拒识、漏检、成员错误及非目标误报。

## 评测和对照

下列命令都读取 `$candidate`。上例是基础分支实验。如要评测完整桌面候选，先将 `$candidate` 改为该候选的模型目录。换候选时使用新的报告文件名。默认只跑验证集。选定方案后用 `--split test` 验收，未匹配但报出衣款的预测同样计错。`--camera` 另列模拟近景和半身，`--primary-only` 可测只用 n 与 B 的情况。`--external` 在评测时接受独立留出的图片路径数组，分别测整帧误报和绕过检测的整图人框误报。

~~~powershell
& $asoul evaluate --dataset dataset --models $candidate --camera --output "$run/validation.json"
& $asoul compare --baseline models --candidate $candidate --camera --output "$run/compare-val.json"
& $asoul compare --baseline models --candidate $candidate --split test --external negatives/held-out-paths.json --output "$run/compare-test.json"
& $asoul benchmark --models $candidate --provider cpu --warmup 3 --frames 32 --output "$run/latency-cpu.json"
~~~

`compare` 在独立进程加载两套完整模型，输出两边的原始计数和候选减基线的差值。`benchmark` 对相同规则抽取的验证图计时，报告预热后的平均、P50 和 P95。时间包含 `Pipeline.predict` 的检测、裁剪、复核与分类，排除模型加载、磁盘读图、桌面采集和显示。使用 `--provider cuda` 时要求真正加载 CUDA，`auto` 则记录实际可用的推理后端。所有评测输出路径均需是新文件。

视频回放可用如下清单。帧号从 0 开始，框坐标采用视频原始像素，人物需要完整标注。

~~~json
[{"path":"clips/demo.mp4","anchors":[{"frame":120,"people":[{"member":"bella","outfit_id":"zv-0018","box":[80,20,190,315]}]}]}]
~~~

~~~powershell
& $asoul compare --baseline models --candidate $candidate --clips clips.json --stride 2 --lag --output "$run/replay.json"
~~~

回放使用实际 `Live.update` 跟踪和衣款确认逻辑。每隔指定帧数更新一次，所有标注帧都会解码且只在标注时刻计分。`--lag` 模拟结果晚一个采样帧返回。去掉该参数测同步流程。它不包含桌面叠加显示，完整桌面体验仍需单独试用。

### 检测器专项评测

只检查人物框时，用下面的命令对比单个检测器和桌面单帧补检。两次都传 `--extra-scenes`，可在半身之外检查顶部 22% 和 32% 的裁切。输出中的 `full` 分别统计多人画面、小人物、未匹配框和重复框。小人物指至少三人同屏且人物高度不超过画面一半。

~~~powershell
$det = @("--dataset", "dataset", "--split", "val", "--model", "models/person-yolo26n.onnx", "--extra-scenes")
& $py -m asoul_vision.training.person.evaluate @det --output runs/primary.json --predictions runs/primary-boxes.json
& $py -m asoul_vision.training.person.evaluate @det --secondary models/person-yolo26s.onnx --output runs/reviewed.json --predictions runs/reviewed-boxes.json
& $py -m asoul_vision.training.person.compare --dataset dataset --split val --baseline runs/primary-boxes.json --candidate runs/reviewed-boxes.json --output runs/detection-diff.json
~~~

同目录的 `select` 按验证集得分选择候选检测器，`benchmark` 单测检测耗时与显存，`probe` 检查自备回归帧。运行 `python -m asoul_vision.training.person.benchmark --help` 查看参数，其他工具替换末尾模块名即可。

## 手动切换和回滚

先用已完成评测的完整模型目录进行[离线预检](release.md#windows-安装包)。基础 152 列候选会在这里提示缺少局部成员复核。此时请保留原桌面模型。单独使用 `promote` 只核对文件和清单，无法判断候选是否具备全部识别能力。

~~~powershell
& $py tools/release_inputs.py --local --models $candidate
if ($LASTEXITCODE -ne 0) { throw "桌面模型预检失败" }
~~~

退出桌面程序后，可只替换已构建的本地 Full 版。下面的操作会保留仓库 `models/` 目录中的原始模型。重新构建桌面包时会重新使用仓库中的模型。

~~~powershell
& $asoul promote --candidate $candidate --models desktop/target/release/runtime/models --apply --backup runs/before-desktop-test/models
~~~

要更换仓库的默认模型，先关闭使用这些文件的程序。第一条命令只列出差异。第二条先备份再替换，出错时会尝试恢复原文件。最后一条仅在需要回滚时单独运行。备份目录必须是尚不存在的新目录。

~~~powershell
& $asoul promote --candidate $candidate --models models
& $asoul promote --candidate $candidate --models models --apply --backup runs/backup/models
~~~

~~~powershell
& $asoul promote --candidate runs/backup/models --models models --apply --backup runs/undo-backup/models
~~~

切换只更新指定模型目录。已构建桌面包仍使用自身的 `runtime/models/`，重新构建后再检查摘要。维护测试可在训练环境中运行。

~~~powershell
& $py -m unittest tests.test_training_workflow tests.test_pair_training tests.test_visibility tests.test_outfit_calibration tests.test_crowd_detection
~~~
