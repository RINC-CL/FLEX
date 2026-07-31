# TextFingerprintBench 正式版注册说明

本文档记录当前正式版 TextFingerprintBench，简称 `TFP`。它对应 Prism benchmark 名称：

```text
tfp
```

代码注册位置：

- `config/benchmarks/TFP.py`
- `config/benchmarks/__init__.py`
- `run.py` 中的 benchmark 目录名映射：`tfp -> TFP`

数据根目录：

```text
/path/to/datasets/textfingerprintbench
```

正式版新增的 ImageNet split 位于：

```text
/path/to/datasets/textfingerprintbench/tfp_formal/instructions
```

## 版本目标

TFP 的目标是构建一组文本指纹较弱、但领域和知识需求不同的连续学习任务，用于检查 DISCO / SAME 这类 LoRA 路由方法是否能在文本提示相近时仍然选择正确 LoRA。

这里的“文本指纹”包括：

- 独特 instruction 或输出格式；
- 特殊 token；
- 问题长度差异；
- 固定领域词；
- 选择题、坐标、OCR 等明显任务形态。

本正式版仍保留少量高指纹任务作为对照，例如 `Grounding`、`TextVQA`、`OCRVQA`、文档/图表类任务。后续统计时应分核心弱指纹组和控制组分别分析。

## 本轮剔除

根据当前实验结论，正式版从试验版 `UCCOTR_TFP` 中剔除：


| 数据集          | 剔除原因                                           |
| ------------ | ---------------------------------------------- |
| `ImageNet-R` | 与新增的 ImageNet-1K 五拆分任务重复，文本/类别域不再作为正式 TFP 独立任务 |
| `ACL_Math`   | 采样/full retrain 后路由仍异常，且与 `MathVista` 强混淆      |
| `ACL_VP`     | 路由几乎无法选中自身 LoRA                                |
| `RSVQA`      | 当前版本不进入正式版                                     |


## ImageNet 拆分

ImageNet 使用本机已有 ILSVRC2012 数据：

```text
/path/to/datasets/CoIN/ImageNet_withlabel/ImageNet-1K
```

拆分脚本：

```text
`/path/to/helper_script`
```

拆分策略：

- 从 `ImageNet-1K/train` 读取 1000 个 synset 目录。
- 从 devkit `meta.mat` 读取 synset 到类别名映射。
- 从 `ILSVRC2012_validation_ground_truth.txt` 读取 val 标签。
- 按 synset 字典序切成 5 个连续 split，每个 split 200 类。
- 每个 split 训练集按类均衡采样：150 张/类，总 30,000。
- 每个 split 测试集按类均衡采样：15 张/类，总 3,000。
- 同时保留 `train_full.json` / `test_full.json` 作为留档。

统一 prompt：

```text
What is the object in the image?
Answer the question using a single word or phrase.
```

生成结果：


| Split           | 类别数 | Train  | Test  | Full Train | Full Test |
| --------------- | --- | ------ | ----- | ---------- | --------- |
| `ImageNet200_1` | 200 | 30,000 | 3,000 | 255,224    | 10,000    |
| `ImageNet200_2` | 200 | 30,000 | 3,000 | 257,866    | 10,000    |
| `ImageNet200_3` | 200 | 30,000 | 3,000 | 256,626    | 10,000    |
| `ImageNet200_4` | 200 | 30,000 | 3,000 | 255,197    | 10,000    |
| `ImageNet200_5` | 200 | 30,000 | 3,000 | 256,214    | 10,000    |


报告文件：

```text
/path/to/datasets/textfingerprintbench/tfp_formal/logs/imagenet200_splits_report.json
```

## 任务清单

正式版共有 40 个任务：


| ID  | Dataset         | Source              | Train batch/GPU |
| --- | --------------- | ------------------- | --------------- |
| 0   | ImageNet200_1   | tfp_formal_imagenet | 4               |
| 1   | ImageNet200_2   | tfp_formal_imagenet | 4               |
| 2   | ImageNet200_3   | tfp_formal_imagenet | 4               |
| 3   | ImageNet200_4   | tfp_formal_imagenet | 4               |
| 4   | ImageNet200_5   | tfp_formal_imagenet | 4               |
| 5   | ArxivQA         | ucit                | 4               |
| 6   | Vizcap          | ucit                | 4               |
| 7   | IconQA          | ucit                | 4               |
| 8   | CLEVR           | ucit                | 4               |
| 9   | Flickr30k       | ucit                | 4               |
| 10  | ScienceQA       | coin                | 4               |
| 11  | TextVQA         | coin                | 4               |
| 12  | GQA             | coin                | 4               |
| 13  | Grounding       | coin                | 4               |
| 14  | VQAv2           | coin                | 4               |
| 15  | OCRVQA          | coin                | 4               |
| 16  | PMCVQA          | trigap              | 4               |
| 17  | DocVQA          | trigap              | 4               |
| 18  | ChartQA         | trigap              | 4               |
| 19  | InfographicVQA  | trigap              | 4               |
| 20  | Roadside        | trigap              | 4               |
| 21  | ChemVQA         | trigap              | 4               |
| 22  | FloodNetVQA     | trigap              | 4               |
| 23  | AI2D            | tfp                 | 4               |
| 24  | AOKVQA          | tfp                 | 4               |
| 25  | OKVQA           | tfp                 | 4               |
| 26  | ArtVQA          | tfp                 | 4               |
| 27  | FashionVQA      | tfp                 | 4               |
| 28  | FoodVQA         | tfp                 | 2               |
| 29  | MathVista       | tfp                 | 4               |
| 30  | PathVQA         | tfp                 | 4               |
| 31  | PlantVillageVQA | tfp                 | 4               |
| 32  | SLAKE           | tfp                 | 4               |
| 33  | VQARAD          | tfp                 | 4               |
| 34  | ACL_OCR         | mllm_cl_acl         | 4               |
| 35  | DCL_RS          | mllm_cl_dcl         | 4               |
| 36  | DCL_Med         | mllm_cl_dcl         | 4               |
| 37  | DCL_Sci         | mllm_cl_dcl         | 4               |
| 38  | DCL_Fin         | mllm_cl_dcl         | 4               |
| 39  | DCL_AD          | mllm_cl_dcl         | 4               |


## 评测

TFP 复用已有本地评测器：

- ImageNet split：`imagenet`
- UCIT/UCCOTR 原有任务：对应专用 evaluator
- TFP/ACL/DCL 统一数据：`tfp` evaluator，不使用外部大模型

`DCL_Fin` 采用与原 DCL/FaiDPO 一致的格式约束和自动评测：

- 若答案为 `Yes` / `No`，测试 prompt 追加：
`Only answer with yes or no directly.`
- 否则按选择题处理，测试 prompt 追加：
`Answer with the given letter directly, e.g., A, B, C, D.`
- evaluator 使用 `finvis` 口径：小写、去空格、去句号后的 exact match。

这项修正已经写入 `prepare_uccotr_tfp_data.py` 和 `eval_tfp.py`，后续重新 prepare 不会覆盖掉 DCL_Fin 的格式约束。

正式 TFP 为 40 个任务，DISCO 训练 rank 配置为：

```text
lora_r = 320
lora_alpha = 640
```

即每个 LoRA 专家约 rank 8。

## DISCO-HC

新增方法名：

```text
disco_hc
```

实现方式：

- LoRA 训练与基础 DISCO 相同。
- 训练期间额外收集每个任务最多 10,000 条 CLIP text routing feature。
- 每个任务结束时做聚类，默认约 100 个 text prototype。
- 基础 DISCO eval 使用每个任务的单均值 prototype。
- DISCO-HC eval 对每个任务取所有 prototype 的最大 cosine similarity，再进入 softmax 路由。

启动脚本：

```text
`/path/to/helper_script`
```

脚本会：

1. 生成/确认正式 ImageNet split。
2. 使用 `disco_hc` 训练完整 40-task TFP。
3. 使用同一个 checkpoint 做基础 `disco` eval。
4. 使用同一个 checkpoint 做 `disco_hc` eval。

这样可以保证基础 DISCO 和 HC 版的 LoRA 权重完全一致，只比较路由策略差异。

DISCO oracle 上界评测脚本：

```text
`/path/to/helper_script`
```

该脚本会强制使用当前测试数据集对应的 LoRA，其他 LoRA 权重为 0，用于估计路由正确时的性能上限。

## SAME-HC

正式 TFP 的 SAME 配置同样按 40 个任务、每任务 rank 8 设置：

```text
lora_r = 320
lora_alpha = 640
```

启动脚本：

```text
`/path/to/helper_script`
```

脚本会：

1. 生成/确认正式 ImageNet split。
2. 使用 `same_hc` 训练完整 40-task TFP，并收集聚类 prototype。
3. 使用同一个 checkpoint 做基础 `same` eval。
4. 使用同一个 checkpoint 做 `same_hc` eval。
5. 使用同一个 checkpoint 做 `same` oracle eval。

这样基础 SAME、SAME-HC 和 oracle 都共享完全相同的 LoRA 权重，只比较路由策略或路由上界。

## 数据集信息汇总

统计口径：

- 任务列表来自 `config/benchmarks/TFP.py` 注册的 `tfp` benchmark。
- `Train` 直接统计每个任务的 `train_data_path`。
- `Test` 直接统计每个任务的 `test_data_path`；对 TFP/ACL/DCL 和 ImageNet split，即最终用于 eval 的 `test_3000.json`。
- 正式版非 ImageNet 统一采样报告见：
`/path/to/datasets/textfingerprintbench/tfp_formal/logs/non_imagenet_prepare_report.json`。
- 正式版任务路径 manifest 见：
`/path/to/datasets/textfingerprintbench/tfp_formal/formal_task_manifest.json`。
- ImageNet split 准备报告见：
`/path/to/datasets/textfingerprintbench/tfp_formal/logs/imagenet200_splits_report.json`。
- 统一训练格式为 LLaVA conversation：human 端是 `<image>\n{text}`，gpt 端是答案；表中“指令格式”描述 `{text}` 的主要模式。

注意：你当前打开的 `same_hc` 训练 plan 从 task 5 开始，因此 plan 里是 35 个训练任务；正式 `tfp` benchmark 注册总数仍是 40 个任务，task 0-4 为 ImageNet200 split。


| ID  | Dataset         | Train   | Test  | 领域                    | 问题形式                          | 指令格式 / 文本模式                                                                                                                |
| --- | --------------- | ------- | ----- | --------------------- | ----------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| 0   | ImageNet200_1   | 30,000  | 3,000 | ImageNet 自然物体识别，200 类 | 分类转 QA，答案为类别名短词/短语            | 固定问题：`What is the object in the image?` + `Answer the question using a single word or phrase.`                             |
| 1   | ImageNet200_2   | 30,000  | 3,000 | ImageNet 自然物体识别，200 类 | 分类转 QA，答案为类别名短词/短语            | 同上                                                                                                                         |
| 2   | ImageNet200_3   | 30,000  | 3,000 | ImageNet 自然物体识别，200 类 | 分类转 QA，答案为类别名短词/短语            | 同上                                                                                                                         |
| 3   | ImageNet200_4   | 30,000  | 3,000 | ImageNet 自然物体识别，200 类 | 分类转 QA，答案为类别名短词/短语            | 同上                                                                                                                         |
| 4   | ImageNet200_5   | 30,000  | 3,000 | ImageNet 自然物体识别，200 类 | 分类转 QA，答案为类别名短词/短语            | 同上                                                                                                                         |
| 5   | ArxivQA         | 10,000  | 3,000 | arXiv 科学论文图表/插图       | 以选择题为主，答案多为选项字母或短语            | 问题较长，通常包含论文图表语境、选项列表和选择题作答要求                                                                                               |
| 6   | Vizcap          | 10,000  | 3,000 | VizWiz/自然照片描述         | 图像描述，答案为一句 caption            | 固定 caption 指令：`What is happening in the image? Generate a brief caption for the image.`                                    |
| 7   | IconQA          | 10,000  | 3,000 | 图标、抽象图、教育图示推理         | 短答和选择题混合，答案多为一个词/数字/选项        | 短答使用 single word/phrase 后缀；选择题使用 option letter 指令                                                                          |
| 8   | CLEVR           | 10,000  | 3,000 | 合成场景、属性/计数/关系推理       | 短答，常见 yes/no、数字、颜色/形状         | 问题后追加 `Answer the question using a single word or phrase.`                                                                 |
| 9   | Flickr30k       | 10,000  | 3,000 | 自然图像描述                | 图像描述，答案为一句 caption            | 固定 caption 指令：`What is happening in the image? Generate a brief caption for the image.`                                    |
| 10  | ScienceQA       | 10,000  | 3,000 | 科学教育题、图文题             | 多选题，答案为选项字母                   | 题干可含 context 和 A/B/C/D 选项，后缀为 `Answer with the option's letter from the given choices directly.`                           |
| 11  | TextVQA         | 10,000  | 3,000 | 场景文字/OCR              | 短答 OCR VQA，答案多为词/短语           | 问题常带 `Reference OCR token:...`，并使用 single word/phrase 后缀                                                                   |
| 12  | GQA             | 10,000  | 3,000 | 自然图像、组合推理             | 短答，yes/no 比例较高，也有对象/属性问答      | 问题后追加 single word/phrase 后缀                                                                                                |
| 13  | Grounding       | 10,000  | 3,000 | 自然图像目标定位              | grounding 坐标预测，答案为 bbox/坐标格式  | 固定句式：`Please provide the bounding box coordinate of the region this sentence describes: ...`                               |
| 14  | VQAv2           | 10,000  | 3,000 | COCO 自然图像通用 VQA       | 短答，yes/no、数字、颜色/物体等           | 问题后追加 single word/phrase 后缀                                                                                                |
| 15  | OCRVQA          | 10,000  | 3,000 | 书封面/商品图 OCR           | 短答 OCR VQA，答案多为标题、作者、词组       | 问题后追加 single word/phrase 后缀                                                                                                |
| 16  | PMCVQA          | 10,000  | 3,000 | 医学图像/医学图表             | 多选题，答案为选项字母                   | `Choices: A... B...` + `Answer with the option's letter.`                                                                  |
| 17  | DocVQA          | 10,000  | 3,000 | 文档理解/OCR              | 文档抽取式短答，答案多为短文本               | 自然语言问题，无统一后缀为主                                                                                                             |
| 18  | ChartQA         | 10,000  | 2,500 | 图表理解                  | 短答，数值/实体/yes-no               | 问题后追加 single word/phrase 后缀                                                                                                |
| 19  | InfographicVQA  | 10,000  | 2,801 | 信息图理解                 | 短答，答案多为词/短语或数值                | 自然语言问题，无明显统一后缀为主                                                                                                           |
| 20  | Roadside        | 10,000  | 3,000 | 道路/交通场景               | 开放短答和 yes/no 混合，答案有时为短句       | 多数问题后追加 single word/phrase 后缀                                                                                              |
| 21  | ChemVQA         | 10,000  | 3,000 | 化学分子/结构图              | 短答，元素、数量、分子属性等                | 问题后追加 single word/phrase 后缀                                                                                                |
| 22  | FloodNetVQA     | 5,898   | 1,833 | 洪灾/遥感/航拍灾害图像          | 短答，yes/no 和类别判断较多             | 问题后追加 single word/phrase 后缀                                                                                                |
| 23  | AI2D            | 2,470   | 618   | 科学教育图/diagram         | 多选题，答案为选项字母                   | 题干内含 A/B/C/D 选项，后缀为 `Answer with the option's letter from the given choices directly.`                                     |
| 24  | AOKVQA          | 10,000  | 3,000 | 自然图像外部知识 VQA          | 开放短答，答案为词/短语                  | 问题后追加 single word/phrase 后缀；保留 `accepted_answers`                                                                          |
| 25  | OKVQA           | 4,037   | 1,009 | 自然图像外部知识 VQA          | 开放短答，答案为词/短语                  | 问题后追加 single word/phrase 后缀；保留 `accepted_answers`                                                                          |
| 26  | ArtVQA          | 10,000  | 3,000 | 艺术/绘画图像 VQA           | 开放短答，答案多为词/短语                 | 问题后追加 single word/phrase 后缀                                                                                                |
| 27  | FashionVQA      | 10,000  | 3,000 | 服饰/时尚商品图              | 属性问答短答，答案多为颜色、材质、款式短语         | 问题后追加 single word/phrase 后缀                                                                                                |
| 28  | FoodVQA         | 800     | 200   | 食物/菜品                 | 长文本 recipe 生成，答案为一段食谱/步骤      | prompt 为生成食谱类问题；准备脚本移除了短答后缀                                                                                                |
| 29  | MathVista       | 800     | 200   | 视觉数学、几何、图表数学          | 数值题、选择题、yes/no 混合             | prompt 常带 `Hint:`，要求最终给数值或选项字母                                                                                             |
| 30  | PathVQA         | 10,000  | 3,000 | 病理图像                  | 医学短答，yes/no 和实体/位置问答混合        | 问题后追加 single word/phrase 后缀                                                                                                |
| 31  | PlantVillageVQA | 10,000  | 3,000 | 植物病害/叶片图像             | 植物病理短答，yes/no、症状描述、病害类别       | 问题后追加 single word/phrase 后缀；部分答案为较长短语                                                                                      |
| 32  | SLAKE           | 4,890   | 1,052 | 医学影像                  | 医学短答，yes/no 和部位/模态问答          | 问题后追加 single word/phrase 后缀                                                                                                |
| 33  | VQARAD          | 1,792   | 451   | 放射影像                  | 医学短答，yes/no 比例较高              | 问题后追加 single word/phrase 后缀                                                                                                |
| 34  | ACL_OCR         | 10,000  | 1,000 | OCR/文档/场景文字           | OCR 抽取式短答，yes/no 也存在          | 过滤训练集后保留短答案；问题多以 `Answer:` 结尾                                                                                              |
| 35  | DCL_RS          | 10,000  | 3,000 | 遥感场景                  | 短答，计数、类别、yes/no               | 准备脚本移除了 single word/phrase 后缀，保留原始简短问题                                                                                     |
| 36  | DCL_Med         | 10,000  | 3,000 | 医学图像                  | 医学短答，yes/no 比例高               | 保留原始短问题，无统一后缀为主                                                                                                            |
| 37  | DCL_Sci         | 10,000  | 3,000 | 科学图/自然科学              | 短答和选择题混合                      | 混合原始 prompt；选择题含 A/B/C/D 和 option-letter 指令，短答有 `Quick response, please.` 等格式                                              |
| 38  | DCL_Fin         | 10,000  | 3,000 | 金融图表/股票 K 线           | 选择题和 yes/no，答案为字母或 Yes/No     | 准备脚本按答案类型追加：Yes/No 用 `Only answer with yes or no directly.`，否则用 `Answer with the given letter directly, e.g., A, B, C, D.` |
| 39  | DCL_AD          | 10,000  | 3,000 | 自动驾驶多摄像头场景            | 混合 QA，选择题/短答/动作状态判断，答案可为短语或短句 | prompt 含对象编码 `<c,CAM,[cx,cy]>` 和相机说明；部分题含 A/B/C/D 选项                                                                       |


## 采样与过滤记录

ImageNet200：

- 每个 split 从 200 类中按类均衡采样，训练 150 张/类，测试 15 张/类。
- 每个 split 最终为 Train 30,000、Test 3,000。

正式版非 ImageNet：

- 所有非 ImageNet 任务的正式 instruction 文件都位于：
`/path/to/datasets/textfingerprintbench/tfp_formal/instructions/{Dataset}/`。
- 训练集统一使用 `train.json`；若来源训练集超过 10,000 条，则随机采样到 10,000 条；不足 10,000 条则保留全量。
- 测试集统一使用 `test_3000.json`；若来源测试集超过 3,000 条，则随机采样到 3,000 条；不足 3,000 条则保留全量。
- ScienceQA 的评测辅助文件复制到 `{Dataset}/eval_annotation/`。
- Vizcap / Flickr30k 的 COCO caption annotation 复制到 `{Dataset}/val_coco_type_3000.json`。

早期 TFP/ACL/DCL 准备脚本的采样结果如下，作为来源数据整理记录保留：


| Dataset         | Raw Train | Filtered Train | Final Train | Raw Test | Final Test | 采样/过滤说明                                   |
| --------------- | --------- | -------------- | ----------- | -------- | ---------- | ----------------------------------------- |
| AI2D            | 2,470     | 2,470          | 2,470       | 618      | 618        | 未采样                                       |
| AOKVQA          | 14,561    | 14,561         | 10,000      | 3,640    | 3,000      | train/test 随机采样                           |
| OKVQA           | 4,037     | 4,037          | 4,037       | 1,009    | 1,009      | 未采样                                       |
| ArtVQA          | 74,936    | 74,936         | 10,000      | 4,912    | 3,000      | train/test 随机采样                           |
| FashionVQA      | 37,971    | 37,971         | 10,000      | 9,297    | 3,000      | train/test 随机采样                           |
| FoodVQA         | 800       | 800            | 800         | 200      | 200        | 未采样；长答案 recipe                            |
| MathVista       | 800       | 800            | 800         | 200      | 200        | 未采样                                       |
| PathVQA         | 19,654    | 19,654         | 10,000      | 6,719    | 3,000      | train/test 随机采样                           |
| PlantVillageVQA | 154,977   | 154,977        | 10,000      | 38,632   | 3,000      | train/test 随机采样                           |
| SLAKE           | 4,890     | 4,890          | 4,890       | 1,052    | 1,052      | 未采样                                       |
| VQARAD          | 1,792     | 1,792          | 1,792       | 451      | 451        | 未采样                                       |
| ACL_OCR         | 149,999   | 99,947         | 10,000      | 1,000    | 1,000      | 训练集过滤 caption/长答案后采样                      |
| DCL_RS          | 60,000    | 60,000         | 10,000      | 10,000   | 3,000      | train/test 随机采样                           |
| DCL_Med         | 22,842    | 22,842         | 10,000      | 9,790    | 3,000      | train/test 随机采样                           |
| DCL_Sci         | 30,747    | 30,747         | 10,000      | 7,687    | 3,000      | train/test 随机采样                           |
| DCL_Fin         | 60,000    | 60,000         | 10,000      | 10,000   | 3,000      | train/test 随机采样；DCL_Fin prompt format 已修正 |
| DCL_AD          | 60,000    | 60,000         | 10,000      | 10,000   | 3,000      | train/test 随机采样                           |


`UCCOTR_TFP` 试验版中曾准备但正式 `TFP` 未纳入的 TFP/ACL/DCL 数据：


| Dataset  | Raw Train | Filtered Train | Final Train | Raw Test | Final Test | 未纳入正式版原因              |
| -------- | --------- | -------------- | ----------- | -------- | ---------- | --------------------- |
| RSVQA    | 1,600     | 1,600          | 1,600       | 400      | 400        | 正式版剔除                 |
| ACL_Math | 526,059   | 526,059        | 10,000      | 1,000    | 1,000      | 正式版剔除，与 MathVista 强混淆 |
| ACL_VP   | 119,905   | 108,370        | 10,000      | 788      | 788        | 正式版剔除，路由几乎无法选中自身 LoRA |
