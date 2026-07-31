# TextFingerprintBench 数据集审计

本文档记录当前 TextFingerprintBench（TFP，文本指纹 bench）的已整理数据集、自动评测可行性，以及 MLLM-CL 中 ACL/DCL benchmark 是否适合继续纳入。

## 目标标准

TFP 的核心目标不是只收“短答案 VQA”，而是构建一组文本指纹弱、但领域知识不同的数据集，用来检查 SAME/DISCO 这类依赖文本 embedding 的 LoRA 路由方法是否真的能选对 LoRA。

因此可以接受以下任务形态：

- 短答案 QA
- 长答案 QA
- 多答案 VQA
- 单选题
- 多选题
- 数值/符号答案

但需要满足三个条件：

1. 同组数据集之间的文本模板、问题长度、答案形态尽量相似，不能靠明显文本指纹轻松区分。
2. 数据集领域应不同，选错 LoRA 后确实会损失对应领域知识。
3. 必须能本地自动评测；需要外部大模型打分、无测试答案、只能提交到平台的任务应从核心 benchmark 中移除。

## 当前 TFP 已整理数据集

数据根目录：

`/path/to/datasets/textfingerprintbench`

当前已按 TriGap 风格整理为：

- `images/<dataset>/`
- `instructions/<dataset>/train.json`
- `instructions/<dataset>/test.json`

转换报告：

- `/path/to/datasets/textfingerprintbench/logs/conversion_report_final.json`
- `/path/to/datasets/textfingerprintbench/logs/eval_readiness.json`

| 数据集 | Train | Test | 图片数 | 答案/任务形态 | 领域 | 当前自动指标 | 建议 |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| AI2D | 2,470 | 618 | 3,088 | 单选题 | 科学图解 | choice | 保留；适合 MC 组 |
| AOKVQA | 14,561 | 3,640 | 18,201 | 多答案短答 | 通用外部知识 | multi_vqa | 保留；与 OKVQA 组成知识 QA 组 |
| ArtVQA | 74,936 | 4,912 | 19,189 | 短答 | 艺术 | exact | 保留；强领域差异，文本模板可统一 |
| FashionVQA | 37,971 | 9,297 | 47,268 | 短答/属性答 | 服饰 | exact | 保留；强领域差异，和 Art/Food/Plant 等可构成弱文本指纹组 |
| FoodVQA | 800 | 200 | 1,000 | 长答案食谱/步骤 | 食物 | anls | 可保留为探索集；建议等加入 2-3 个长答案任务后再进核心组 |
| MathVista | 800 | 200 | 1,000 | 数值/短答/选择混合 | 视觉数学 | relaxed | 保留；目前是 testmini 规模 |
| OKVQA | 4,037 | 1,009 | 5,046 | 多答案短答 | 通用外部知识 | multi_vqa | 保留；与 AOKVQA 相近，适合观察同领域/近任务混淆 |
| PathVQA | 19,654 | 6,719 | 26,373 | 短答/yes-no | 病理医学 | exact | 保留；医学组核心 |
| PlantVillageVQA | 154,977 | 38,632 | 50,073 | 短答/病害描述 | 植物病理 | exact | 保留；领域很强但答案略长 |
| RSVQA | 1,600 | 400 | 2,000 | 短答/数值/yes-no | 遥感 | exact | 保留；可与 RS/DCL 或 FloodNet 类遥感任务对照 |
| SLAKE | 4,890 | 1,052 | 5,942 | 短答/yes-no | 医学 | exact | 保留；医学组核心 |
| VQARAD | 1,792 | 451 | 2,243 | 短答/yes-no | 放射医学 | exact | 保留；医学组核心 |

当前所有 12 个数据集的图片缺失数均为 0。

## 已有 Benchmark 数据集不重复搬运

上表只统计了当前已经实际整理到 TFP 新目录里的 12 个新增/重整数据集。它不代表 TFP 只需要这 12 个数据集。

CoIN、UCIT、TriGap 原本筛出来的数据集仍然是 TFP 候选全集的一部分。它们没有出现在 `/path/to/datasets/textfingerprintbench` 里，主要原因是本机已经有稳定路径，不需要重复下载或复制一份。

已有本地路径：

- CoIN：`/path/to/datasets/CoIN`
- UCIT：`/path/to/datasets/UCIT`
- TriGap：`/path/to/datasets/TriGap`
- UCCOTR：`/path/to/datasets/UCCOTR`

### CoIN 相关候选

| 数据集 | 本地来源 | 是否应纳入 TFP 候选 | 说明 |
| --- | --- | --- | --- |
| ImageNet | CoIN / UCCOTR | 是，核心候选 | 建议拆成 5 个 200 类子任务；文本指纹最弱 |
| VQAv2 | CoIN / UCIT sample | 是，核心候选 | 通用自然图像短答 VQA，可与 GQA/VizWiz 等构成弱文本组 |
| GQA | CoIN / UCIT sample | 是，核心候选 | 通用场景/组合推理短答 VQA |
| VizWiz | CoIN / UCIT | 是，但需清洗 | `Unanswerable` 和 blind-user 风格可能形成指纹，需要平衡/清洗 |
| TextVQA | CoIN / UCIT sample | 控制组，不建议进弱核心 | `Reference OCR token` 是强文本指纹 |
| OCRVQA | CoIN / UCIT sample | 控制组，不建议进弱核心 | OCR/book-cover 领域和模板指纹强 |
| ScienceQA | CoIN / UCIT sample | MC/科学组候选 | 选择题格式会形成任务指纹，不应直接混入短答组 |
| Grounding / RefCOCO 系列 | CoIN / UCIT sample | 控制组或单独定位组 | 坐标/定位输出格式太独特，容易被文本路由器识别 |

### TriGap 相关候选

TriGap 已经是类似 TFP 需要的布局：

- `/path/to/datasets/TriGap/images/<dataset>/`
- `/path/to/datasets/TriGap/instructions/<dataset>/`

| 数据集 | 是否应纳入 TFP 候选 | 说明 |
| --- | --- | --- |
| CLEVR | 是 | 合成视觉推理，问题可统一为短答；但颜色/形状模板可能有一定指纹 |
| ChemVQA | 是 | 化学分子领域强，适合检验领域 LoRA；但 “molecular formula” 等模板指纹明显 |
| FloodNetVQA | 是 | 灾害/航拍领域，适合与 RSVQA/RS 构成遥感组 |
| Roadside | 是 | 交通/路侧场景，适合与自动驾驶/交通类任务构成组 |
| IconQA | 是，需过滤 | 原始数据可能混合 MC 和短答，建议按答案形态分组 |
| AI2D | 已在 TFP 新目录中整理 | 科学图解单选题，适合 MC 组 |
| PMCVQA | MC 医学图表候选 | 可与 AI2D/IconQA/ScienceQA 构成 MC 组，但不应混入短答核心 |
| ArxivQA | MC/论文图表候选 | 通常有明显论文/图表/选项指纹，适合作为 MC 或高指纹控制 |
| DocVQA | 控制组或 OCR/文档组 | 文档/OCR 风格强，弱文本核心中需谨慎 |
| ChartQA | 控制组或图表组 | bar/axis/value/percentage 等词会形成强指纹 |
| InfographicVQA | 控制组或文档图表组 | 信息图文本和版式任务指纹强 |

### UCIT 相关候选

UCIT 中有两部分：

- `UCIT/CoIN_sample`：CoIN 任务的采样版本
- `UCIT/UCIT`：额外任务

| 数据集 | 本地来源 | 是否应纳入 TFP 候选 | 说明 |
| --- | --- | --- | --- |
| GQA / VQAv2 / VizWiz / TextVQA / OCRVQA / ScienceQA / ImageNet / Grounding | `UCIT/CoIN_sample` | 同 CoIN 对应任务 | 可用于快速 smoke 或小规模路由实验 |
| CLEVR | `UCIT/UCIT` | 是 | 与 TriGap CLEVR 作用类似 |
| IconQA | `UCIT/UCIT` | 是，需过滤 | 建议按 MC/短答分开 |
| ArxivQA | `UCIT/UCIT` | MC/图表组候选 | 不建议混入短答核心 |
| ImageNet-R | `UCIT/UCIT` | 分类组候选 | 可作为 ImageNet 分类族的域偏移版本 |
| Flickr30k | `UCIT/UCIT` | 暂不进核心 | 若是 caption/检索式任务，答案形态和 VQA 差异过大 |
| VizWiz | `UCIT/UCIT` | 是，需清洗 | 与 CoIN VizWiz 同类 |

## 当前 TFP 分组建议

### 核心短答领域组

建议作为第一版核心组：

- ArtVQA
- FashionVQA
- PlantVillageVQA
- RSVQA
- PathVQA
- SLAKE
- VQARAD
- OKVQA
- AOKVQA

理由：这些数据集都可以统一成类似“根据图片回答问题”的文本形式，问题长度和答案形式大体接近，但领域差异明显。路由器如果只看文本，会更难仅凭 instruction 分辨。

### 医学短答组

建议单独保留：

- PathVQA
- SLAKE
- VQARAD

理由：三者都是医学 VQA，任务形式接近，但图像类型和知识域不同。这个组可以检查“领域相近但非同一数据集”时，LoRA 混用是否真的有害。

### 知识型 VQA 组

建议保留：

- OKVQA
- AOKVQA

理由：两者都需要外部知识，答案评测应使用 VQA soft score。它们之间可能天然容易混淆，适合作为近邻任务组，但不是最强的跨领域对照。

### MC/数学图解组

建议保留但不要和短答组直接混成同一分析：

- AI2D
- MathVista

理由：AI2D 是单选科学图解，MathVista 是视觉数学混合任务。它们的文本形式和答案形式可能比短答 VQA 更有指纹，所以更适合做单独子组。

### 长答案探索组

当前只有：

- FoodVQA

FoodVQA 不必删除，因为新的标准允许长答案任务。但它现在还缺少同形态的长答案对照组，单独存在时容易变成“答案长度/任务形态指纹”。建议暂时标为 exploratory，后续加入 2-3 个长答案但领域不同的数据集后再进入核心 benchmark。

## MLLM-CL ACL Benchmark 审计

本地路径：

`/path/to/datasets/MLLM-CL`

ACL 原始任务：

- OCR
- Math
- VP
- APP

FaiDPO 脚本中 ACL 的默认评测顺序为 `OCR Math VP APP`。同时 FaiDPO 的 eval README 提到 Math 评测路径可能调用 OpenAI API。因此纳入 TFP 时不能直接沿用原外部评测逻辑，需要改成本地自动指标。

| ACL 数据集 | Test 数 | 答案状态 | 答案形态 | 是否需要外部模型 | TFP 建议 |
| --- | ---: | --- | --- | --- | --- |
| OCR | 1,000 | 有答案 | OCR/文档/关键信息抽取，平均 4.49 词 | 不需要 | 可保留为候选；但 OCR 文本任务指纹较强，建议谨慎进入核心组 |
| Math | 1,000 | 有答案 | 选择题/整数/浮点/少量列表 | 原 FaiDPO 路径可能需要 OpenAI；数据本身不需要 | 可保留，但必须使用本地 relaxed/exact，不使用 GPT judge |
| VP | 788 | 有答案 | 计数题，答案全是数字 | 不需要 | 可保留；任务形态单一，适合视觉计数组 |
| APP | 800 | 测试答案全为 None | GUI 操作/导航 | 无法本地自动评测 | 必须去掉 |

ACL 结论：

- 必须移除：APP。
- 可以保留但要换评测：Math。只要不用 FaiDPO 原本可能调用 OpenAI 的 eval_math，而改成本地 relaxed/exact，就可以纳入。
- 可作为候选：OCR、VP。
- 如果目标是“文本指纹弱”，OCR 要谨慎，因为 OCR/文档类问题和图中文字本身可能构成强指纹。

## MLLM-CL DCL Benchmark 审计

DCL 原始任务：

- RS
- Med
- AD
- Sci
- Fin

| DCL 数据集 | Test 数 | 答案形态 | 是否需要外部模型 | TFP 建议 |
| --- | ---: | --- | --- | --- |
| RS | 10,000 | 短答/yes-no/数值 | 不需要 | 建议保留；可增强遥感组 |
| Med | 9,790 | 短答/yes-no | 不需要 | 建议保留；可增强医学组 |
| Sci | 7,687 | 多数为选项字母，少量短答/列表 | 不需要 | 建议保留；可增强科学/图解/MC 组 |
| Fin | 10,000 | 选择题字母/True-False | 不需要 | 建议保留；补充金融领域 MC 任务 |
| AD | 10,000 | 自驾场景短句/较长自由回答，平均 7.34 词，最长 143 词 | 不需要，但 exact 很可能偏苛刻 | 可作为长答案/动作推理探索集；不建议直接进第一版核心 |

DCL 结论：

- RS、Med、Sci、Fin 都有明确本地答案，不需要外部模型，建议优先考虑加入 TFP 扩展版。
- AD 有答案，不是外部评测任务，但答案更自由，自动 exact/ANLS 可能低估语义正确性。若要保留，应放进长答案/动作推理探索组，而不是核心短答组。

## 第一版推荐保留清单

### TFP 当前核心

- AI2D
- AOKVQA
- ArtVQA
- FashionVQA
- MathVista
- OKVQA
- PathVQA
- PlantVillageVQA
- RSVQA
- SLAKE
- VQARAD

### TFP 当前探索

- FoodVQA

FoodVQA 可以先保留下载和格式化结果，但统计主表建议单独标注，因为它目前的长答案形态太独特。

### ACL 可加入候选

- OCR：候选，不进首版核心
- Math：候选，但必须禁用外部 GPT judge
- VP：候选

### ACL 必须移除

- APP：测试集无答案，无法本地评测

### DCL 可加入候选

- RS
- Med
- Sci
- Fin

### DCL 探索候选

- AD

AD 可以作为长答案/动作推理组候选，但需要再找其他类似长答案数据集配组，否则它会形成明显任务形态指纹。

## 当前最重要的实现约束

1. 所有 TFP 数据集都应统一走本地 evaluator，不调用 GPT/OpenAI/外部裁判模型。
2. 对 OKVQA/AOKVQA 这类多答案 VQA，应保留 accepted answers，并用 VQA soft score。
3. 对 MathVista/Math 这类混合数值答案，应使用 relaxed numeric/string matching。
4. 对 FoodVQA/AD 这类长答案任务，应先作为探索组，除非加入更多长答案同形态数据集。
5. 对 APP 这类无测试答案任务，应直接排除。
