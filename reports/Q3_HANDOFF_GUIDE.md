# Q3 论文撰写素材包 · 导读与写作指引

> 面向：负责撰写论文**问题3 章节**的队友。
> 本包只含 Q3 的成品素材（方案、结果、解释卡、图、指标文件），**不含**原始数据、中间产物与模型权重（`.pt` 共 16.5 MB，需另取）。
> 包内路径以本文件所在目录为根。
>
> ⚠️ **两点版式约定**：① 配图已统一为 **300dpi PNG**（画布＝版心宽 5.77 in，插入论文后字号不缩水）；
> ② 本包内所有数值都可以在 `CODE_OUTPUTS_MANIFEST.md` 第 7 节反查到具体产物文件，**引用时以文件为准**。

---

## 一、赛题对 Q3 的要求 → 素材在哪

| 赛题要求 | 素材文件 | 对应图表 |
|---|---|---|
| 对附件4 样本给出情感预测结果 | `predictions/q3_predictions_explanations.csv`（20 行 × 39 列） | 表 |
| 给出**可解释**的预测（模态/时间证据） | 同上 CSV 的 `*_evidence`、`contrib_*`、`*_pos` 列 | `figures/fig_q3_explanation_card_09/17.png` |
| 解释要**可量化** | `metrics/q3_explain_summary.json`（各模态平均作用程度、证据集中度） | `figures/fig_q3_modality_contribution.png` |
| 解释要**可复核** | `metrics/q3_perturbation_summary.json` + `tables/t4_leave_one_out_perturbation.csv`（留一遮蔽验证）<br>`metrics/q3_explain_stability.json` + `tables/q3_explain_stability.csv`（跨种子稳定性） | `figures/fig_q3_perturbation.png` |
| 词级证据（解释落到原句的词） | `predictions/q3_predictions_explanations_wordlevel.csv`（18 行 × 45 列） | —（可在正文举例） |
| 主干与对照实验 | `metrics/q3_noaug_metrics.json`（对照主干：不做缺失增强） | — |
| **验证集错误归因**（题面 4.(5) 明文） | `metrics/q3_error_attribution.json`（汇总）<br>`tables/t9_q3_confusion_matrix.csv`、`t9_q3_error_attribution.csv`、`t9_q3_typical_errors.csv`（明细） | `figures/fig_q3_error_attribution.png` |
| 附件4 预测分布展示 | （数值见 §2.2；图由跨问脚本 `code/t26_pred_distribution_figure.py` 产出） | `figures/fig_q3_a4_pred_distribution.png` |

> 解释卡的 39 列可分四组使用：① 预测（`pred_polarity/pred_score/confidence`）；
> ② 模态级（`weight_*` 概率权重、`gate_*` 门控、`contrib_*` 作用程度、`spearman_*` 两法一致性）；
> ③ 时间级（`evidence_text/audio/vision`、`top_*_pos` 位置索引、`conc_*` 证据集中度）；
> ④ 视觉关键帧（`keyframe_files` 对应 `keyframes/` 内图片）。

---

## 二、可直接引用的关键数字（**逐字使用，不要重算**）

### 2.1 主干与训练

| 项 | 数值 | 来源 |
|---|---|---|
| Q3 归因主干 | 保留**无缺失增强**主干（`mat_q3_noaug.pt`），理由：解释不含"对零输入的鲁棒性伪迹"；切换到缺失增强主干无指标收益 | `metrics/q3_noaug_metrics.json` |
| 对照主干性能（验证集 728 条） | Acc **0.6374** / 宏F1 0.6103 / MAE **0.6455** / Corr 0.6442（最优第 7 轮） | `metrics/q3_noaug_metrics.json → best` |
| 平凡基线（多数类／均值回归） | Acc 0.4643 / MAE 0.7808 | `metrics/q3_noaug_metrics.json → trivial_baseline` |

### 2.2 附件4 推理结果（20 条，无标签）

| 项 | 数值 | 来源 |
|---|---|---|
| 预测极性分布 | 正向 **11** / 负向 **6** / 中性 **3** | `metrics/q3_explain_summary.json → pred_distribution` |
| 主导模态分布 | **文本 20/20**（全部样本主导模态均为文本） | 同上 → `main_modality_distribution` |

### 2.3 模态作用程度（Q3 的核心创新点）

| 模态 | 平均作用程度（因果遮蔽质量） | 平均门控权重 | 平均证据集中度 |
|---|---|---|---|
| 文本 | **0.828** | 0.342 | 见 `q3_explain_summary.json → mean_concentration` |
| 视觉 | 0.142 | 0.326 | 同上 |
| 语音 | 0.030 | 0.332 | 同上 |

> ★ **这一段是论文可写的"方法论贡献"**：门控权重三模态几乎均匀（0.342 / 0.326 / 0.332），
> 若用"注意力/门控质量聚合"做归因，会得到"三模态各占 1/3"的无信息结论（我们实测确实如此，故推翻原方案）；
> 改用**逐位置遮蔽敏感度**（`contrib_*`）后，模态差异才显现出来（文本 0.828 vs 语音 0.030，相差 27 倍）。
> 两法的 Spearman 一致性列在 CSV 的 `spearman_*`，可作为"两法不冗余"的证据。

### 2.4 解释质量验证：留一遮蔽（n=150，k=5）

| 遮蔽协议 | 情感强度变化 \|Δŷ\| |
|---|---|
| **梯度证据 top-k** | **0.291** |
| 整模态屏蔽 | 0.582 |
| 随机 k 个 | 0.111 |
| 最低 k 个 | 0.044 |

> 结论：遮蔽"我们给出的证据"造成的影响是随机遮蔽的 **2.6 倍**、是最低梯度位置的 **6.6 倍**
> → 证据确实是模型做决策的依据，而非事后编造。
> 来源：`metrics/q3_perturbation_summary.json → mean_dreg`；逐样本明细见 `tables/t4_leave_one_out_perturbation.csv`。

### 2.5 解释稳定性（3 个种子）

| 指标 | 数值 | 随机基线 |
|---|---|---|
| 主导模态一致率 | **1.0000** | — |
| 文本 top-5 证据重合率 | 0.497 | 0.100 |
| 语音 top-5 重合率 | 0.467 | 0.100 |
| 视觉 top-5 重合率 | 0.463 | 0.100 |
| 文本作用程度跨种子 Pearson | 0.9123 | — |
| 时间证据序列 Kendall τ（文本/语音/视觉） | 0.303 / 0.306 / 0.416 | 0 |

> 来源：`metrics/q3_explain_stability.json → aggregate`（种子 42/43/44，n=20，k=5）。
> 注意口径：随机基线 top-5 重合率 = k/n = 5/50 = 0.1，即实际重合率约为随机的 4.6~5.0 倍。

### 2.6 词级证据（诚实记录：**未带来提升**）

| 指标 | 词级化之前 | 词级化之后 |
|---|---|---|
| 与情感词典重合率（全部词） | 0.0714 | 0.0338 |
| 与情感词典重合率（仅内容词） | 0.0676 | 0.0333 |
| 覆盖样本数 | 20 | 18（2 条因分词器不匹配跳过） |

> 来源：`metrics/q3_word_level_summary.json`。
> **写作建议**：如实写"把 token 级证据聚合到原句词后，与情感词典的重合率并未上升，说明模型关注的
> 多为话题实词而非情感词"——这是诚实的负面结论，比夸大解释力更经得起追问；同时说明改进方向
> （换情感词典、或改用人工标注的 evidence span）。

### 2.7 验证集错误归因（题面 4.(5) 明文要求，专为问题3 补做）

| 项 | 数值 |
|---|---|
| 验证集规模 | 728 条（附件2 aligned_50） |
| 整体指标（复算值，与 `q3_noaug_metrics.json` 完全一致） | Acc **0.6374** / 宏F1 0.6103 / MAE **0.6455** / Corr 0.6442 |
| 错误数 | **264 / 728**（错误率 36.3%） |
| 错误流向 | **相邻档 72%**、跨档 28%（相邻档 = 负↔中、中↔正；跨档 = 负↔正） |
| 各类 F1 | 负向 0.679（n=206）／中性 **0.443**（n=184）／正向 0.709（n=338） |
| 真实强度 \|y\| 与错误的 Spearman | **−0.381**（强度越弱越易错） |
| 分层错误率（\|y\| 由弱到强） | 0–0.5：0.55（n=331）→ 0.5–1：0.32（n=118）→ 1–2：0.17（n=205）→ 2–3：0.11（n=74） |

> 来源：`q3_error_attribution.json`、`tables/t9_q3_confusion_matrix.csv`、`t9_q3_error_attribution.csv`、
> `figures/fig_q3_error_attribution.png`。
> **与 Q2 章节的对照点**（可写进讨论）：Q2 最终集成的错误中相邻档占 76.3%、Neutral F1 0.410；
> Q3 主干的相邻档占 72%、Neutral F1 0.443——两个主干口径不同（Q2 为缺失增强集成、Q3 为无缺失增强单模型），
> 对比时务必标注口径，不要当成"同一个模型的两次测量"。

---

## 三、写作要点（评审会盯的点）

1. **必须回答"解释是怎么算出来的、为什么可信"**。链条建议写成：
   逐位置遮蔽敏感度（算作用程度）→ 留一遮蔽验证（证明证据有效，§2.4）→ 跨种子稳定性（证明可复核，§2.5）。
2. **不要只给一张热图**。建议至少用：模态作用构成的堆叠条（`figures/fig_q3_modality_contribution.png`）
   + 两张解释卡（`fig_q3_explanation_card_09/17.png`）+ 扰动验证（`fig_q3_perturbation.png`）。
3. **解释卡图内已按版心宽排版**（面板 `(a)~(d)`，长标题交给 caption），论文 caption 里补：
   样本编号、预测极性/强度/置信度、主导模态、以及"证据帧 1~3 为 top-3 遮蔽敏感度帧"。
4. **主干口径要写明**：本包主干是"不做缺失增强"的对照主干，与 Q2 最终集成主干不同；
   论文里必须说明这一选择及其理由（见 §2.1），否则会与 Q2 章节的数字对不上。
5. **三处口径别混**：
   - Q3 主干在**验证集 728 条**上的指标（§2.1）≠ 附件4 20 条上的预测（无标签，只能给分布）；
   - 附件4 预测分布（正 11/负 6/中 3）与 Q2 章节的附件3 预测分布是**两份不同的数据**；
   - 文本作用程度 0.828 是**相对值**（三模态归一到 1），不是"文本贡献 82.8% 的信息量"。
6. 所有数字标注来源文件（`CODE_OUTPUTS_MANIFEST.md` 第 7 节可反查），避免与 Q2 章节口径冲突。

---

## 四、包内文件清单

```
q3_handoff/
├── 00_导读与写作指引.md            ← 本文件
├── ANALYSIS_MODELING_REPORT.md     建模方案与实现（§7 为 Q3 方法）
├── RESULTS_REPORT.md               全部实测数值（含 Q3 段）
├── CODE_OUTPUTS_MANIFEST.md        脚本/产物/关键数值索引（数字反查用）
├── predictions/                    附件4 预测与解释卡
│   ├── q3_predictions_explanations.csv             20 行 × 39 列
│   └── q3_predictions_explanations_wordlevel.csv   18 行 × 45 列（+词级证据列）
├── metrics/                        全部汇总 JSON（8 个，含 q3_error_attribution.json）
├── tables/                         7 个：留一扰动明细、解释稳定性、错误归因（混淆矩阵/分层/典型错误）、附件4 视频元数据
├── figures/                        论文配图 6 张（300dpi PNG）
├── keyframes/                      视觉关键帧 57 张（解释卡内引用）
└── code/q3/                        实现脚本 9 个 + academic_style.py（出图样式）
```

不含：`mat_q3_noaug*.pt`（模型权重，需时用 `--with-models` 重新打包）、原始数据、中间产物、训练日志。

---

## 五、如需自行复跑

```bash
# Python 3.13；在项目根目录执行（需先有附件2/4 数据与本地模型）
python code/q3/t1_noaug_trunk.py         # 对照主干（CPU 约 5 分钟）
python code/q3/t2_attribution.py         # 归因模块
python code/q3/t3_explain_a4.py          # 附件4 解释卡 + 关键帧
python code/q3/t4_perturbation.py        # 留一遮蔽验证
python code/q3/t7_word_level_evidence.py # 词级证据映射
python code/q3/t8_explain_stability.py   # 跨种子解释稳定性
python code/q3/t9_q3_error_attribution.py # 验证集错误归因（题面 4.(5)）
python code/q3/t5_figures.py             # 出图（只出 PNG）
python code/t26_pred_distribution_figure.py  # 附件3/附件4 预测分布展示图（跨问）
python code/q3/t6_pack_handoff.py        # 重新生成本素材包
```
