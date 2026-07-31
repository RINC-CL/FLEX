# TFP Benchmark v2 问题数据集审计

本文基于当前实验结果：

- Base: `results/llava/TFP/same/06-30-drop_imagenetr_same_hc_resume3_base/summary.json`
- HC: `results/llava/TFP/same_hc/06-30-drop_imagenetr_same_hc_resume3_hc/summary.json`
- Oracle: `results/llava/TFP/same/06-30-drop_imagenetr_same_hc_resume3_oracle/summary.json`
- 对比表: `results/llava/TFP/same_hc/06-30-drop_imagenetr_same_hc_resume3_hc/base_hc_oracle_comparison.md`

TFP v2 的筛选原则：

1. 优先保留文本指纹弱、LoRA 匹配率低、专家权重有提升空间的数据集。
2. 如果数据集设置本身有问题，但修复后仍能形成有效混淆，应修复后保留。
3. 如果数据集自身匹配率和正确 LoRA 权重已经接近饱和，但它是其他重要数据集的混淆来源，可以作为辅助混淆集保留；否则不进入 v2 core。

## 总览结论

| 数据集 | 主要现象 | 判断 | v2 建议 |
|---|---:|---|---|
| Grounding | match 约 100%，GT weight 约 99%，acc 无提升 | bbox 坐标任务，文本指纹很强 | 删除 |
| PMCVQA | match 约 97%，答案只有 A/B/C/D，acc 无提升 | 自身过于模板化，但和科学/医学 MCQ 有轻度混淆 | 不进 core；可作为可选混淆集或重构 |
| DocVQA | match 高但非饱和，HC match 下降约 3 点 | 答案 schema 有问题，但文档/OCR 混淆价值高 | 修复后保留 |
| AI2D | HC match 和 acc 大幅下降，路由偏向 DCL_Sci | 数据转换疑似有问题，但科学图表混淆价值高 | 修复后保留 |
| FashionVQA | match 100%，GT weight 约 97-100%，无混淆价值 | 指纹极强，答案模板化 | 删除或彻底重构 |
| FoodVQA | acc 恒为 0，match 100%，GT weight 约 100% | 长文本 recipe 生成不适合当前短答评测 | 删除 |
| MathVista | match/acc 都下降，oracle 略高 | 小样本且混合格式，但数学/图表混淆有价值 | 修复扩容后保留 |
| ACL_OCR | 正确 LoRA 权重极低，oracle acc 异常低 | evaluator/输出格式不匹配，但 OCR 混淆价值高 | 修复后保留 |
| DCL_RS | match 约 100%，GT weight 约 98-99%，acc 到顶 | 远程感知域指纹强，提升空间小 | 从 core 删除，必要时保留为 control |
| DCL_Fin | match 约 100%，GT weight 约 95-100%，acc 到顶 | 金融任务过于饱和，答案空间小 | 删除或 control |
| DCL_AD | match 100%，GT weight 约 99-100%，acc 无提升 | 特殊对象编码导致强指纹 | 删除或 control |

## 逐项核实

### Grounding

- 当前指标：Base acc 76.37，HC acc 76.37，Oracle acc 76.17；Base match 100.00%，HC match 99.97%；GT LoRA weight 约 99%。
- 数据形态：答案是 bounding box 坐标，如 `[0.02, 0.14, 0.16, 0.52]`，prompt 固定为提供 bbox 坐标。
- 问题判断：这不是典型文本答案任务，且路由几乎完全由格式指纹决定。
- 结论：不适合 TFP v2 core，建议删除。

### PMCVQA

- 当前指标：Base acc 41.13，HC acc 40.87，Oracle acc 40.93；match 约 97%；GT weight 约 78%。
- 数据形态：几乎全是医学图像 MCQ，答案只有 `A/B/C/D`。
- 混淆关系：和 DCL_Sci、ArxivQA、AI2D、ScienceQA、MathVista、PathVQA 有一定混淆。
- 问题判断：自身文本指纹仍然偏强，答案空间过小，HC 和 oracle 都不能带来收益。
- 结论：不建议作为 v2 core 主任务；如果需要医学/科学 MCQ 的混淆锚点，可保留小规模版本，或重构为非纯选项字母答案。

### DocVQA

- 当前指标：Base acc 39.77，HC acc 39.60，Oracle acc 38.94；Base match 92.73%，HC match 89.43%；GT weight 从 65.15% 到 69.62%。
- 数据形态：答案中存在字符串化 Python list，例如 `"['age at menarche', 'Age at menarche']"`。
- 混淆关系：和 InfographicVQA、ACL_OCR、OCRVQA、ChartQA、DCL_Med 等文档/OCR 类任务有明显关联。
- 问题判断：数据 schema 和 accepted answers 需要修，但它是文档/OCR 混淆簇的重要成员。
- 修复建议：把字符串化 list 修成结构化 accepted answers；评测时使用 ANLS 或统一的 normalized multi-answer matching。
- 结论：修复后保留。

### AI2D

- 当前指标：Base acc 54.85，HC acc 52.10，Oracle acc 55.99；Base match 82.36%，HC match 41.75%；GT weight 从 50.11% 降到 41.99%。
- 数据形态：样本数较少，部分选项文本疑似转换异常，例如选项只有 `a/b/c/d/c` 这类不完整内容。
- 混淆关系：和 DCL_Sci、ScienceQA、MathVista、IconQA、PMCVQA 的混淆很强。
- 问题判断：当前 HC 失败主要是路由被 DCL_Sci 抢走，同时数据转换质量可能放大了这个问题。
- 修复建议：从原始 AI2D 重新生成 clean MCQ，保留完整选项文本；扩大样本数；统一 answer 和 evaluator。
- 结论：不应直接删除，修复后保留。

### FashionVQA

- 当前指标：Base acc 74.13，HC acc 74.27，Oracle acc 74.07；match 100%；GT weight 约 97-100%。
- 数据形态：答案只有少量属性模板，如 `Fabric: Cotton`、`Fit: Regular Fit`、`baseColour_y: Green`。
- 混淆关系：几乎没有有效入向混淆。
- 问题判断：数据集指纹过强，模型几乎不需要在专家间做有效区分。
- 结论：删除；除非彻底重构为自然问答、去掉属性字段前缀并增加答案熵。

### FoodVQA

- 当前指标：Base/HC/Oracle acc 全部为 0；match 100%；GT weight 约 100%。
- 数据形态：长 recipe 生成，平均答案接近 200 词。
- 问题判断：当前短答/ANLS 风格评测不适合长文本 recipe；acc 为 0 不是 LoRA 选择问题，而是任务和指标不匹配。
- 结论：删除；若要保留食品域，应改成菜名、食材识别、属性判断等短答案任务。

### MathVista

- 当前指标：Base acc 25.50，HC acc 24.00，Oracle acc 27.00；match 从 92.00% 降到 88.50%；GT weight 从 78.74% 降到 74.90%。
- 数据形态：当前只有 200 个样本，混合数值题、选择题、中英文 prompt。
- 混淆关系：和 OCRVQA、ScienceQA、IconQA、AI2D、ChartQA 等数学/图表/视觉推理任务有重要混淆。
- 问题判断：当前版本样本量偏小、格式混杂，但作为混淆任务有价值。
- 修复建议：扩容到更稳定的测试规模；统一语言和 answer normalization；区分 choice、numeric、text answer 的评测。
- 结论：修复扩容后保留。

### ACL_OCR

- 当前指标：Base acc 28.90，HC acc 29.00，Oracle acc 16.40；Base GT weight 5.99%，HC GT weight 10.81%；match 只有 8.50% 到 11.30%。
- 数据形态：OCR prompt 包含普通文字、数字、公式等；答案常为短文本或 LaTeX。
- 异常现象：Oracle 明确使用 ACL_OCR expert 后反而更差，常见原因是输出变成解释句，例如 `the word "centre" is written...`，而 evaluator 期待短答案。
- 混淆关系：和 DocVQA、InfographicVQA、OCRVQA、ChartQA 的混淆很强。
- 问题判断：这不是应该删除的弱指纹数据集，而是 evaluator/prompt/训练输出格式需要修复。
- 修复建议：强制 short OCR answer；评测做 case/punctuation/quote/sentence wrapper normalization；必要时对公式 OCR 单独处理。
- 结论：修复后保留，是 v2 中很有价值的 OCR 弱指纹任务。

### DCL_RS

- 当前指标：Base acc 77.63，HC acc 77.70，Oracle acc 77.83；match 约 100%；GT weight 约 98-99%。
- 数据形态：远程感知 yes/no/count/area 等短答任务。
- 混淆关系：只有少量来自文档/医学任务的入向混淆，不构成关键混淆锚点。
- 问题判断：领域指纹很强，性能接近到顶。
- 结论：不适合 TFP v2 core；可移到 control suite，或替换为更弱指纹的 RS-VQA。

### DCL_Fin

- 当前指标：Base acc 87.47，HC acc 87.57，Oracle acc 87.47；match 接近 100%；HC GT weight 接近 100%。
- 数据形态：答案空间极小，主要是 A/B/C/D/Yes/No。
- 混淆关系：几乎没有有效入向混淆。
- 问题判断：性能和路由都接近饱和，无法有效衡量文本指纹弱场景。
- 结论：删除或移到 control suite。

### DCL_AD

- 当前指标：Base acc 58.25，HC acc 58.07，Oracle acc 58.01；match 100%；GT weight 约 99-100%。
- 数据形态：prompt 中含有非常特殊的对象编码，例如 `<c,CAM,[cx,cy]>`。
- 混淆关系：几乎没有有效入向混淆。
- 问题判断：数据格式本身提供了强烈任务指纹。
- 结论：删除或移到 control suite；若要保留，需要去掉特殊编码并改成自然视觉问答格式。

## 推荐的 v2 分层

### v2 core: 修复后保留

- DocVQA
- AI2D
- MathVista
- ACL_OCR

这些数据集虽然当前结果不理想，但它们对应文档/OCR、图表/科学、数学推理等关键混淆簇，且问题主要来自数据 schema、prompt、answer normalization 或样本构造，可以修复。

### v2 optional/confuser

- PMCVQA

PMCVQA 自身匹配率偏高、答案空间过小，不适合作为核心弱指纹任务；但它和医学/科学 MCQ 任务有混淆关系。如果 v2 需要保留医学 MCQ 混淆背景，可以降权、小规模保留，或重构为更开放的短答案任务。

### 移出 v2 core

- Grounding
- FashionVQA
- FoodVQA
- DCL_RS
- DCL_Fin
- DCL_AD

这些数据集要么任务形式不适合 TFP 的文本短答设定，要么任务指纹过强、LoRA 匹配和正确权重已经接近饱和，要么没有作为混淆集的明显价值。

## TFPv2 正式注册

已注册新的 benchmark：`tfpv2`，数据根目录为：

`/path/to/datasets/textfingerprintbench/TFPv2`

构建脚本：

`/path/to/helper_script`

注册文件：

- `config/benchmarks/TFPv2.py`
- `config/benchmarks/__init__.py`

TFPv2 共 35 个数据集。相比 TFP v1：

- 删除：`Grounding`, `FashionVQA`, `FoodVQA`, `DCL_RS`, `DCL_AD`
- 替换：`DocVQA -> DocVQA_v2`, `AI2D -> AI2D_v2`, `MathVista -> MathVista_v2`, `ACL_OCR -> ACL_OCR_v2`
- 其他数据集保持不变

最终顺序：

| id | dataset |
|---:|---|
| 0 | ImageNet200_1 |
| 1 | ImageNet200_2 |
| 2 | ImageNet200_3 |
| 3 | ImageNet200_4 |
| 4 | ImageNet200_5 |
| 5 | ArxivQA |
| 6 | Vizcap |
| 7 | IconQA |
| 8 | CLEVR |
| 9 | Flickr30k |
| 10 | ScienceQA |
| 11 | TextVQA |
| 12 | GQA |
| 13 | VQAv2 |
| 14 | OCRVQA |
| 15 | PMCVQA |
| 16 | DocVQA_v2 |
| 17 | ChartQA |
| 18 | InfographicVQA |
| 19 | Roadside |
| 20 | ChemVQA |
| 21 | FloodNetVQA |
| 22 | AI2D_v2 |
| 23 | AOKVQA |
| 24 | OKVQA |
| 25 | ArtVQA |
| 26 | MathVista_v2 |
| 27 | PathVQA |
| 28 | PlantVillageVQA |
| 29 | SLAKE |
| 30 | VQARAD |
| 31 | ACL_OCR_v2 |
| 32 | DCL_Med |
| 33 | DCL_Sci |
| 34 | DCL_Fin |

## 补充：PMCVQA / AI2D / MathVista / ACL_OCR 的 top-1 混淆计数

这里统计的是逐样本 `argmax(mask_signal)`，即真实的 top-1 LoRA 路由归属；它比平均 LoRA 权重更适合回答“是不是只有几十个样本误混淆到某个 LoRA”的问题。

### 入向混淆：其他数据集被误路由到该 LoRA

| 目标 LoRA | Base 入向误路由 | HC 入向误路由 | 主要来源 | 判断 |
|---|---:|---:|---|---|
| PMCVQA | 157 | 84 | Base: ArxivQA 49, DCL_Sci 48, PathVQA 27；HC: ArxivQA 51, DCL_Sci 10 | HC 下确实接近“小几十到百级”，不是关键混淆核心 |
| AI2D | 1880 | 463 | Base: DCL_Sci 1306, ScienceQA 486；HC: DCL_Sci 434 | 主要是 DCL_Sci/ScienceQA 科学图解簇混淆，不是小噪声 |
| MathVista | 1130 | 17 | Base: OCRVQA 570, ScienceQA 131, IconQA 127, ACL_OCR 101；HC: 分散且总量只有 17 | HC 后入向混淆几乎消失，保留价值更多来自任务语义而非当前混淆量 |
| ACL_OCR | 61 | 2250 | HC: OCRVQA 1983, DocVQA 126, InfographicVQA 90 | HC 下成为 OCRVQA 的强吸收 LoRA，不能按“小几十”删除 |

### 出向混淆：该数据集自身被误路由到其他 LoRA

| 源数据集 | Base 出向误路由 | HC 出向误路由 | 主要去向 | 判断 |
|---|---:|---:|---|---|
| PMCVQA | 69 / 3000 | 88 / 3000 | ArxivQA、DCL_Sci、VQARAD、SLAKE | 自身路由非常稳定，可删除或仅作为 optional confuser |
| AI2D | 109 / 618 | 360 / 618 | HC 下 347 个去 DCL_Sci | 当前 AI2D 设置/数据转换会被 DCL_Sci 强烈吞掉，需修复后再判断 |
| MathVista | 16 / 200 | 23 / 200 | DCL_Sci、CLEVR、AI2D、ScienceQA | 样本太少，当前混淆量不足以支撑核心结论 |
| ACL_OCR | 915 / 1000 | 887 / 1000 | Base 去 DocVQA/InfographicVQA/MathVista；HC 去 DCL_Med/DocVQA/InfographicVQA | ACL_OCR 自身专家几乎没学成，需修复训练/评测 |

基于 top-1 计数，PMCVQA 可以从 v2 core 删除；MathVista 当前 200 test 的混淆证据偏弱，但任务类型仍有价值；AI2D 和 ACL_OCR 不是“小几十误混淆”的问题，应优先修复。

## 补充：具体修复与扩容方案

### 已生成的 v2 数据

已用 `/path/to/helper_script` 生成四个新目录，原 v1 数据不覆盖：

| v2 数据集 | train | test | 主要修缮 |
|---|---:|---:|---|
| `DocVQA_v2` | 10,000 | 3,000 | 显式补齐 `text` / `answer` / `accepted_answers`，训练用主答案，评测可用多答案 |
| `AI2D_v2` | 1,926 | 481 | 从 raw parquet 重建，过滤 681 条选项退化样本，保留选项文本为 accepted answer |
| `MathVista_v2` | 500 | 500 | 使用公开带答案的 testmini 1,000 条重新切分；去掉官方 `Hint:` 前缀；525 条多选题主答案改为选项字母 |
| `ACL_OCR_v2` | 2,187 | 1,000 | 从 `train_30000` 过滤短 OCR/文本抽取题，去掉 yes/no；不再加入 v2 独有 prompt 后缀 |

每个目录下均写入 `v2_repair_report.json`。Evaluator 映射也已补齐：

- `DocVQA_v2`: `anls`
- `AI2D_v2`: `choice`
- `MathVista_v2`: `relaxed`
- `ACL_OCR_v2`: `ocr_exact`

`ocr_exact` 会处理大小写、标点、引号，以及 `the word "..." is written in the image` 这类解释句外壳。

为避免修复过程引入新的强文本指纹，已做额外文本特征复查：

- `ACL_OCR_v2` 最初尝试加入的 `Answer with the exact text only.` 已移除；该短语当前出现 0 次。
- `MathVista_v2` 的官方 `Hint:` 前缀已移除；该短语当前出现 0 次。
- `AI2D_v2` 和 `MathVista_v2` 多选题仍使用 `Answer with the option's letter from the given choices directly.`，但这是跨 MC 数据集共享格式，不是单个数据集独有特征。
- `accepted_answers` 只存在于 JSON 字段，不进入 prompt 文本，不会直接形成文本路由指纹。

### DocVQA

当前 formal 数据中的 `answer` 已经是 list，例如 `["age at menarche", "Age at menarche"]`，不是字符串化 list。主要问题不是 schema 已坏，而是需要统一数据层和 evaluator 的多答案语义。

建议：

1. 数据层增加显式 `accepted_answers` 字段，同时保留 `answer` 为主答案或 list，避免不同 evaluator 读取规则不一致。
2. 训练时如果 `answer` 是 list，只使用第一个主答案作为监督输出；评测时使用全部 accepted answers。
3. evaluator 继续使用 ANLS，但应加入更强 normalization：大小写、标点、冠词、空白、引号、简单括号包装。
4. 对 DocVQA / InfographicVQA / OCRVQA / ChartQA / ACL_OCR 统一一个 OCR/document answer normalization，避免同簇任务口径不一致。

### AI2D

当前 AI2D formal 样本中存在明显选项退化，例如 `A. c B. D C. b D. a`。raw parquet 本身也有一部分 `options = ['c', 'D', 'b', 'a']`，说明问题来自所用 `lmms-lab__ai2d` 转换源，而不只是切分脚本。

建议：

1. 不继续使用当前 `lmms-lab__ai2d` 的这批 option 文本作为 v2 core。
2. 重新接入更原始的 AI2D annotation，保留完整 option 语义文本，而不是 `a/b/c/d` 标签。
3. 转换脚本里去掉重复 suffix 的风险：当前 `question()` 已经追加 `MC_SUFFIX`，随后 `convert_dataset_records(..., suffix=MC_SUFFIX)` 又传了一次 suffix，需要确认不会重复写入。
4. 修复后重新检查 answer 是否为正确 option letter，并抽样人工看 50 条。
5. 如果无法拿到完整 option 文本，建议删除当前 AI2D，换成更干净的 diagram/science QA 数据集。

### ACL_OCR

ACL_OCR 当前训练集来自 Monkey OCR 风格数据，test 来自 OCRBench；训练样本还包含 yes/no 问题，而 test 第一批是纯 OCR word recognition。这会导致 oracle expert 输出风格不稳定，例如输出解释句而不是短文本，进而被 exact evaluator 惩罚。

建议：

1. 训练集按 test 类型重采样：优先保留 `what is written/read/text` 这类短 OCR 抽取题，降低 yes/no VQA 比例。
2. prompt 统一加短答案约束，例如 `Answer with the exact text only.`。
3. evaluator 从纯 exact 改成 OCR-normalized exact：大小写不敏感、去标点、去引号、去常见 wrapper，如 `the word "..." is written`。
4. 公式 OCR 单独标记或单独评测，不要和普通 word OCR 混在一个 exact 口径里。
5. 修复后重点重看 oracle acc：如果 oracle 仍低，说明 ACL_OCR expert 本身训练源不匹配，需要重训该专家。

实际 v2 生成时没有把 `Answer with the exact text only.` 写进 prompt，因为这会成为 `ACL_OCR_v2` 独有强文本特征；短答案约束主要通过训练目标和 `ocr_exact` evaluator 实现。

### MathVista

本地 raw 目录不是简单“没下载全”：已有 `test` 两个 parquet，共 5141 条，但这些 full test 的 `answer` 为空；`testmini` 有 1000 条且有 answer。当前正式集的 800/200 正是从这 1000 条有标注样本切出来的。

官方 Hugging Face / project page 也确认：MathVista 共有 6,141 条，公开 split 为 `testmini` 1,000 条和 `test` 5,141 条；`test` 是标准评测集，但答案标签不会公开。因此 v2 不能直接把 full test 修成有标签自动评测集。

因此，当前能用于监督训练和自动评测的 MathVista 标注规模只有 1000。想扩容有三条路：

1. 如果只想扩大 eval：可以把 800/200 改成 500/500，或将全部 1000 作为 test，但这会减少/取消 MathVista 自身 LoRA 训练数据。
2. 如果要同时训练和评测：需要额外接入有答案的 MathVista train/validation 标注；当前本地 mirror 中没有这部分。
3. 如果拿不到更多 MathVista 标注：建议用几何、图表、数学 OCR、ScienceQA 数学子集等相近数据补充训练，但 test 仍只用 MathVista testmini，避免用无标签 full test 做自动评测。
