# 整包更新说明（2026-09-25）

> 本包为 **2026-09-25 全量版**：在 2026-09-24 晚版本基础上，并入当日全部新增实验与两项重要更正。
> 相对旧包的**变化/新增文件**见下表；未列出的文件与旧包一致。
> 数值以本文与 `CODE_OUTPUTS_MANIFEST.md` 为准，与旧报告冲突处**以本文件为准**。

## 一、两项重要更正（论文引用务必采用新结果）

1. **"缺失增强在完整输入上是净收益（Acc 0.6484 vs 0.6374，+1.1pp）"撤回。**
   这是 seed 42 单种子值；三种子逐种子差 = **+1.10 / −0.96 / +0.14 pp（翻符号）**，
   均值 +0.09pp，配对 bootstrap 95% CI [−1.24, +1.51]，p=0.55（`t29_winning_criteria.csv` 的 C_given_G 行）。
2. **"缺失敏感度大幅下降"属错位归因。** 该对比是 t8 vs t5（两者都含缺失增强），且旧记的"↓14.5×"**无法从当前产物复现**（实测为 9.7 倍／幂律拟合 18.1 倍，见 `TECHNICAL_REPORT.md` §3.4.5）；
   敏感度优势来自 **BERT 文本塔微调**。缺失增强 C 的直接检验（G2−G1 与 G4−G3）
   在完整输入与重度缺失两种输入条件下均不显著。
   ⇒ **缺失感知三件套的价值 = 机制证据（门控随可用率正确降权）+ 推理期必需性（掩码是输入接口），
   不是精度收益**——论文应按此表述。

## 二、Q2 新增（模块贡献 / 补全基线 / 容量档位，全部 3 种子 + 配对 bootstrap 2000 次）

| 内容 | 结论 | 关键文件 |
|---|---|---|
| 模块级消融多种子检验（t28/t29） | E/C/G 单模块及组合贡献**全部不显著**（\|Δ\|≤1.1pp，95% CI 全跨 0） | `runs/module_ablation/`、`tables/t29_*.csv`、`metrics/t29_module_ablation_stats.json`、`figures/fig_q2_module_ablation.png` |
| 特征补全基线（t30） | 缺失感知门控 **显著优于** 均值补全（+8.70pp Corr [4.63,12.85]）/ 线性插值（+7.96pp）/ 零填充（+2.34pp） | `runs/imputation/`、`figures/fig_q2_imputation_baseline.png` |
| 容量档位消融（t31） | 升档 256×2 层（5.4M）不显著（+1.10pp [−0.53,+2.68]）、降档 64×1 层亦无损失 ⇒ **1.36M 选型合理，容量非瓶颈** | `runs/capacity/`、`figures/fig_q2_capacity.png` |
| 新脚本 | `code/q2/t28_module_ablation_seeds.py`、`t29_module_ablation_stats.py`、`t30_imputation_baseline.py`、`t31_capacity_ablation.py` | — |

说明：`runs/` 下是逐 run 的**逐样本预测**（npz：38 条件 × 728 样本）与逐条件指标（csv），
供复核配对 bootstrap；模型权重（.pt）按旧约定不入包。

## 三、Q3 新增（主干统一 + 分极性 + 判别力 + 词性 + 语义描述）

1. **主干统一**：`load_trunk()` 缺省已改为 `mat_q3_noaug.pt`（此前 t3/t4/t7 误用 mat_full），
   t3/t4/t7/t10 已重跑，**包内全部 Q3 数值与解释卡基于 noaug 主干**。变化最大的三处：
   附件4 预测分布 **负 9／中 3／正 8**（旧 负6/中3/正11）；平均作用程度 文本 **0.865**／视觉 **0.114**／语音 **0.021**；
   留一遮蔽梯度证据 |Δŷ| **0.347** vs 随机 0.134（旧 0.291/0.111，更强）。
2. **分极性模态作用差异**（题面 4.(3)）：视觉作用程度随极性单调递增
   负 0.070 → 中 0.108 → 正 0.137（置换检验 p=0.0016；n=150 按真实标签）。
   `tables/t10_polarity_contribution.csv`、`figures/fig_q3_polarity_contribution.png`。
3. **归因量判别力对比**：逐样本模态区分度 注意力质量 **0.0000**（行 softmax 恒等式，恒为 1/3）
   < 门控 0.0166 < 梯度层 0.3113 < 遮蔽敏感度 **0.8435**（Spearman 0.9167）。
   `tables/t10_discrimination.csv`、`figures/fig_q3_discrimination.png`。
4. **词性统计**：top-5 证据内容词**名词 55.4%**／形容词 10.8%，与全句实词构成同构
   （Fisher p≥0.38）；情感词典命中 3/65 ⇒ 词典重合率低的根源是转写的话题性。
   `tables/t11_pos_statistics.csv`、`figures/fig_q3_pos_distribution.png`。
5. **证据语义描述**：解释卡新增 `evidence_audio_desc`／`evidence_vision_desc` 两列——
   语音"基频升高(+1.2σ)"类（eGeMAPSv02 LLD）、视觉"嘴角上扬 +2.1σ"类（OpenFace AU）。
   `predictions/q3_predictions_explanations.csv`（41 列）、`tables/t12_evidence_semantics.csv`（636 行明细）。
6. 新脚本：`code/q3/t10_polarity_discrimination.py`、`t11_pos_statistics.py`、`t12_evidence_semantics.py`。

## 四、其他同步

- `CODE_OUTPUTS_MANIFEST.md`：在册 54 py／12 467 行；Q2 §4.4、Q3 §5 数值与清单已全部更新。
- `figures/`：Q2 新增 3 张（模块消融/补全基线/容量档位），Q3 新增 3 张（分极性/判别力/词性分布）。
- 模型权重交付范围不变：Q2 包不含权重；Q3 包默认不含，`--with-models` 可附。
