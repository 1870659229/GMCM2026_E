# 代码与产物总表（支撑材料索引）

> 生成日期：2026-09-24｜适用题目：2026 中国研究生数学建模竞赛 E 题（多模态情感预测）
> **本文件是全项目"脚本 → 运行方式 → 产物 → 关键数值"的唯一索引**。论文引用任何数值时，
> 只要在本文件第 7 节反查，就能定位到承载该数值的产物文件。

## 0. 怎么用这份文档

| 你的目的 | 看哪一节 |
|---|---|
| 想知道某个脚本干什么、怎么跑 | 第 3／4／5 节（按 Q1／Q2／Q3 分节） |
| 想从头复现全部结果 | 第 6 节「一键复现顺序」 |
| 想查某个数从哪来 | 第 7 节「关键数值 → 来源文件 反查」 |
| 找不到某个脚本（如 `t13_meta_sampling.py`） | 第 8 节「归档清单」+ 第 9 节「编号断层说明」 |
| 要打包提交（≤50MB） | 第 10 节「提交规范」 |

---

## 1. 总览

| 环节 | 在册脚本 | 目录 | 代码行数 | 交付主产物 |
|---|---|---|---|---|
| Q1 特征提取与时序对齐 | 16 个 py | `code/q1/` | 3 185 | 汇总表 300 行 + 特征文件 + 对齐图 2 张 + 论文图 4 张 |
| Q2 模态缺失鲁棒预测 | 27 个 py | `code/q2/` | 6 582 | 全量档指标 + 32 组消融 + 附件3 预测 + 图 12 张 + 模块贡献多种子检验 |
| Q3 可解释情感预测 | 13 个 py | `code/q3/` | 3 048 | 解释卡 20 条（含语义描述）+ 关键帧 57 张 + 图 9 张 + 错误归因 + 分极性作用差异 + 词性统计 |
| 公共/跨问（样式模块 + 专项展示图） | 2 个 py | `code/` | 562 | `academic_style.py`、`t26_pred_distribution_figure.py` |
| **在册合计** | **58 个 py** | | **13 377** | |
| 已归档（过程/探索/负面结论/云端运维） | 16 py + 7 sh | `code/_archive/` | 2 629 | 见第 8 节 |

> 脚本数量说明：三问 × 完整特征管线 + 32 组消融 + 归因 + 可解释性，32 个结果脚本属合理量级
> （平均一问约 11 个）。竞赛对脚本数量**无上限**，受限的是提交体积（≤50MB）。

---

## 2. 公共模块（被多个脚本 import，改动需谨慎）

> 「被引用数」统计范围＝ `code/` 在册 58 个 py **内部**的 import 关系（不含 `_archive/`）。

| 文件 | 作用 | 被引用数 |
|---|---|---|
| `code/q1/config.py` | Q1 路径与常量（统一 50 位置、采样率、模型目录） | 10 |
| `code/q2/config.py` | Q2／Q3 共用配置（含 `DEVICE` 自动探测、云端路径环境变量 `GMCM_*`） | 17 |
| `code/q2/t0_data.py` | 数据接口：加载附件2/3/4、BERT 文本编码、一致性校验 | 17 |
| `code/q2/t1_missing.py` | 缺失检测器与人工缺失注入 | 13 |
| `code/q2/t2_mat.py` | MAT（缺失感知跨模态 Transformer）模型定义，Q3 复用同一主干 | 9 |
| `code/q2/t3_smoke.py` | **端到端最小管线（名字像测试，实为公共管线）**：10 分钟预算跑通全流程 | 11 |
| `code/academic_style.py` | 插图统一样式：版心反推尺寸、语义配色、导出前自检、PNG 输出 | 7 |

> ⚠️ 提醒：`t3_smoke.py`（被 11 个脚本 import）与 `t0_data.py`（17 个）虽然名字朴素，
> 但被十几个脚本依赖，**不要按文件名判断可删**。

---

## 3. Q1 —— 特征提取与时序对齐（16 个脚本）

| # | 脚本 | 作用 | 主要产物 |
|---|---|---|---|
| 1 | `t1_fetch_models.py` | 从魔搭社区获取 BERT／wav2vec2（可重入 + 逐文件校验） | `models/bert-base-uncased/`、`models/wav2vec2-base-960h/` |
| 2 | `t2_organize.py` | 整理附件1 清单与视频元数据 | `output/q1/manifest.csv`（100 行：样本编号／时长／fps／路径） |
| 3 | `t3_extract_audio.py` | 音频特征：ffmpeg 抽轨 + openSMILE eGeMAPSv02 LLD 25 维 + Δ25 | `work/audio/<id>.npz`、`tables/t3_audio_status.csv` |
| 4 | `t4_extract_vision.py` | 视觉特征：OpenFace 2.2.0 CLNF（17 AU + 2 视线 + 3 头姿 + 1 检测位 + 12 几何 = 35 维），8 进程并行 | `work/vision/<id>.npz`、`tables/t4_vision_status.csv` |
| 5 | `t5_extract_text.py` | 文本特征：bert-base-uncased 冻结前向 768 维 + wordpiece 对齐信息 | `work/text/<id>.npz`、`tables/t5_text_status.csv` |
| 6 | `t6_align.py` | 词级 CTC 强制对齐（自实现 Viterbi）+ 统一 50 位置重采样 | `features/q1_features.pkl`、`tables/t6_align_status.csv` |
| 7 | `t7_merge_crossval.py` | 合并全量特征 + 与附件2 官方特征交叉验证（同源性 RSA） | `tables/text_encoding_verification.csv`、`tables/cross_validation.csv` |
| 8 | `t8_summary.py` | 汇总表 + 典型样本三模态对齐图 + 复现说明 | `q1_summary_100.csv`（300 行）、`q1_summary_wide.csv`、`figures/alignment_*.png`、`README_reproduce.md` |
| 9 | `t9_a2_membership.py` | 附件1↔附件2 归属关系严格核验（L1 至 L4 逐级判据） | `tables/t9_a2_membership.csv`（100 行明细） |
| 10 | `t10_delivery_check.py` | 交付自检：逐项核对产物齐备性与提交合规性 | 控制台报告 |
| 11 | `t11_pack_handoff.py` | Q1 素材包制作（给论文撰写用的成品材料） | `output/q1/handoff/q1_handoff.zip` |
| 12 | `fig2_data_probe.py` | 论文图2：附件1 数据探查（时长／帧率／分辨率／极性四面板） | `figures/图2_附件1数据探查.png` |
| 13 | `fig3_extract_scale.py` | 论文图3：序列规模与检测率 | `figures/图3_序列规模与检测率.png` |
| 14 | `fig4_unified_timeline.py` | 论文图4：统一 50 位置重采样示意图 | `figures/图4_统一时间轴示意.png` |
| 15 | `t12_q1_selfcheck.py` | 素材包离线自检（对照赛题第四节提交要求，可脱离工程在队友机器复核） | 控制台报告（16/16 通过） |
| — | `config.py` | 路径与常量 | — |

> 第 12 至 15 项为 2026-09-26 从 `q1_handoff` 整合包回收（原为队友在素材包内补写，
> 见 `reports/Q1_素材包对比与整合报告.md`）。三张数据图的脚本依赖包内清单，
> 在工程内运行需显式指定数据目录：`python code/q1/fig2_data_probe.py --handoff output/q1`
> （实测三脚本输出与随包配图**逐字节一致**）。`figures/图1_技术路线图.png` 为
> drawio 手工产出，无对应脚本。

**Q1 关键事实（来源见 §7）**：100 条样本 × 3 模态 = 300 行汇总；统一 50 时间位置；特征维度
文本 768／语音 50／视觉 35；实测时长 2.260 至 29.290 s；★ 附件1↔附件2 归属：id 精确匹配 18/100、
`video_id` 级 75/100、25 条不在附件2 内；文本编码同源性 Pearson = 1.0000。

---

## 4. Q2 —— 模态缺失鲁棒预测（27 个脚本）

### 4.1 数据与主干

| 脚本 | 作用 | 主要产物 |
|---|---|---|
| `t1b_calibrate_detector.py` | 缺失判据标定：选"缺失 vs 自然静音"的判别特征 | `tables/t1b_feature_compare.csv`、`t1b_rule_eval.csv` |
| `t5_full.py` | **全量档训练 + 完整 32 组消融矩阵**（CPU/GPU 通用） | `full_metrics.json`、`tables/t5_ablation_matrix.csv`、`tables/t5_train_history.csv` |
| `t6_analysis.py` | 补充分析：模态可用性、门控分化、线性探针、按严重度错误率 | `tables/t6_modality_availability.csv`、`t6_gate_vs_missing.csv`、`t6_error_by_severity.csv`、`t6_linear_probe.csv` |
| `t10_baselines.py` | 传统机器学习基线（下限基准） | `t10_baselines_metrics.json`、`tables/t10_baselines_scenarios.csv` |

### 4.2 微调与集成（论文结果主体）

| 脚本 | 作用 | 主要产物 |
|---|---|---|
| `t7_finetune_text.py` | 文本塔微调（仅文本，端到端 BERT） | `t7_finetune_text_metrics.json`、`tables/t7_finetune_text_history.csv` |
| `t8_finetune_mm.py` | 多模态联合微调（三模态 + 可训练 BERT，云端 GPU 档） | `mat_mm_ft.pt`、`t8_finetune_mm_metrics.json`、`tables/t8_finetune_mm_ablation.csv` |
| `t14_ensemble.py` | 三档集成（冻特征／文本微调／联合微调，概率+回归平均） | `t14_ensemble_metrics.json`、`tables/t14_ensemble_metrics*.csv` |
| `t17_variant_gpu.py` | **t17 变体实验（每 run 一次，需 GPU）**：`base`／`selfmm`／`dlfr`／`selfmm_dlfr` 四变体 × 多种子，写 `<GMCM_T17_OUT>/<variant>_s<seed>/` | `valid_pred.npz`、`a3_pred.npz`、`metrics.json`（**t18 的输入**） |
| `t17_aggregate.py` | 多变体 × 多种子结果汇总 + 种子级集成评估（读 `GMCM_T17_OUT`） | `t17_summary.csv`、`t17_variant_stats.csv` |
| `t17_significance.py` | 显著性检验：种子集成 vs base 的配对 bootstrap（读 **6 种子档** `GMCM_T17_SIG_OUT`） | `t17_results/t17_significance.csv` |
| `t18_super_ensemble.py` | **超级集成（最终推荐方案）**：跨模型类型 + 跨种子双重多样性 | `t18_super_ensemble_metrics.json`、`tables/t18_super_ensemble_metrics.csv`、`t18_final_a3_predictions.csv` |

### 4.3 赛题明文要求的分析

| 脚本 | 对应赛题要求 | 主要产物 |
|---|---|---|
| `t23_degradation_law.py` | 第四章 3.(2)「缺失影响的规律分析」 | `tables/t23_degradation_fits.csv`、`t23_degradation_summary.json` |
| `t24_error_attribution.py` | 第四章 3.(4)(5) 与 4.(5)「错误归因结论」 | `tables/t24_error_attribution.csv`、`t24_confusion_matrix.csv`、`t24_typical_errors.csv`、`t24_error_attribution.json` |
| `t25_confusion_figure.py` | 混淆矩阵独立成图 | `figures/fig_q2_confusion_matrix.png` |
| `t27_cls_ensemble.py` | **分类导向方案的显著性验证**：预设组合（不做权重搜索）+ 配对 bootstrap(2000) + McNemar 精确检验 | `t27_cls_ensemble.json`、`tables/t27_cls_ensemble.csv`、`t27_bootstrap_ci.csv` |
| `t4_figures.py` | 阶段图表（退化曲线／位置-可用性／门控-严重度／判据标定／微调对比） | `figures/fig_q2_*.png`（5 张） |

### 4.4 模块贡献与补全基线（多种子统计检验，2026-09-25 增补）

| 脚本 | 作用 | 主要产物 |
|---|---|---|
| `t28_module_ablation_seeds.py` | 模块级五组消融（G0 至 G4）× **3 种子** × **缺失敏感度轴**（38 条件/模型：complete + 7 组合×r∈{0.1,0.3,0.5,0.7} + 3 模态×3 位置），逐样本预测落盘。seed 42 复用定稿权重（设置与 t11 逐位一致），s43/s44 补训 6 次 | `t28_module_seeds/<group>_s<seed>.{npz,csv}`、`meta_s<seed>.json` |
| `t29_module_ablation_stats.py` | 聚合 + **向量化配对 bootstrap（2000 次）** + 种子维统计 + 判赢表；装载 t28/t30 两组产物；2 张图 | `tables/t29_module_contrib_conditions.csv`、`t29_module_sensitivity.csv`、`t29_scenario_seeds.csv`、`t29_winning_criteria.csv`、`t29_module_ablation_stats.json`、`figures/fig_q2_module_ablation.png`、`fig_q2_imputation_baseline.png` |
| `t30_imputation_baseline.py` | **特征补全基线**：零填充／均值补全／线性插值 + 无缺失感知融合（`use_miss_embed=False`、可用率恒 1），与主干同注入标定同 `miss_prob` 训练；npz 格式与 t28 一致（t29 自动装载对比） | `t30_imputation/<arm>_s<seed>.{npz,csv}` |
| `t31_capacity_ablation.py` | **容量档位消融（2026-09-25 增补，闭环"实现取值降档"开口项）**：`CAP_64L1`（0.45M）/ `CAP_128L1`（现役=复用 G4 权重）/ `CAP_256L2`（5.4M，MulT/MISA 量级），3 种子 × 38 条件，npz 同 t28 格式 | `t31_capacity/<arm>_s<seed>.{npz,csv}` |

### 4.5 打包与运维

| 脚本 | 作用 | 主要产物 |
|---|---|---|
| `t16_pack_handoff.py` | Q2 素材包制作（不含模型权重与原始数据） | `output/q2/handoff/q2_handoff.zip` |
| `t17_status.py` | 跑批状态监看（云端/本机均可，评委不需要） | 控制台报告 |
| `t3_smoke.py` | 端到端最小管线（见 §2，公共模块） | `smoke_metrics.json` 等 |

**Q2 关键数值（来源见 §7）**：全量档完整输入 Acc 0.6484／宏F1 0.6254／MAE 0.5960／Corr 0.6465，
平凡基线 Acc 0.4643／MAE 0.7808；★ **最终推荐方案 `t14_plus_selfmm`：Acc 0.6470／宏F1 0.6094
（先验校正 0.6208）／加权F1 0.6386／MAE 0.5523／Corr 0.6997**（验证集 n=728）；
退化规律 ΔCorr = a·r^0.759±0.011，文本敏感度 κ = 81.6，头部缺失损失为随机缺失的 1.50 倍；
错误中相邻档占 76.3%，Neutral 类 F1 0.410，误差与真实强度 |y| 的 Spearman = −0.432。

**⚠️ 模块贡献多种子更正（t28/t29，2026-09-25，写论文必须采用此结论）**：
E／C／G 单模块及组合贡献在**完整输入**与**重度缺失（r=0.7）**两种输入条件下全部不显著
（3 种子 + 配对 bootstrap 2000 次，|Δ|≤1.1pp，95% CI 全部跨 0，上界 ±2.8pp 内）。
其中"缺失增强在门控之上（G4−G3）"的完整输入 Acc 逐种子差 = **+1.10 / −0.96 / +0.14 pp（翻符号）**，
均值 +0.09pp，CI [−1.24, +1.51]——原先结论"缺失增强净收益 +1.1pp"是 seed 42 幸运值；
"缺失敏感度大幅下降"对比的是 t8 vs t5（两者都有缺失增强），应归因于 **BERT 文本塔端到端微调**而非缺失增强。
⚠️ 旧记的"↓14.5×"**无法从当前产物复现**：按两版消融矩阵的文本条件 ΔCorr 之比为 **9.7 倍**、按 t23 幂律拟合为 **18.1 倍**，以实测值为准（见 `TECHNICAL_REPORT.md` §3.4.5）。
缺失感知三件套的价值 = 机制证据（门控随可用率正确降权）+ 推理期必需性（掩码是输入接口）。

**✅ 补全基线对照（t30，同日增补，防守性关键结论）**：缺失感知主干显著优于全部补全臂——
vs 均值补全 完整输入 **+8.70pp Corr** [4.63, 12.85]、vs 线性插值 **+7.96pp** [4.09, 12.00]、
vs 零填充 **+2.34pp** [0.52, 4.15]；r=0.7 时分别为 +3.96pp [0.49, 7.43]／+3.22pp [−0.005, 6.44]／+4.06pp [2.13, 6.02]。
均值/插值臂的 Δ≈0 是"补全把输入修回自身训练分布"的假象，绝对量（`fig_q2_imputation_baseline.png`）
显示其完整输入性能已塌至 0.56 至 0.59。

**✅ 容量档位结论（t31，同日增补，闭环选型合理性）**：三档 3 种子两两对照全部不显著——
升档 256×2 层（5.4M，4×参数，MulT/MISA 量级）vs 现役：完整输入 **+1.10pp Corr [−0.53, +2.68]**、
r=0.7 时 +1.39pp [−0.45, +3.18]（点估计为正但种子 sd 1.54pp，不能主张升容量有效）；
现役 vs 降档 64×1 层（0.45M）：−0.34pp [−1.85, +1.19]，降档亦无显著损失。
⇒ "`d_model=128` + 1 层编码器"的选型在统计上与 5.4M 无差异，**容量不是瓶颈也不是杠杆**，
选型合理性有了实验支撑（与"瓶颈在特征层"的结论一致）。

---

## 5. Q3 —— 可解释情感预测（13 个脚本）

| # | 脚本 | 作用 | 主要产物 |
|---|---|---|---|
| 0 | `t0_probe_a4.py` | **前置步骤**：附件4 视频元数据探测（从 mp4 实测时长/fps/帧数）。附件4 对齐版 pkl 不含 `position_times`，t3 要把 50 位置映射回"原始语音时段/视觉帧号"必须先有本步产物 | `tables/t0_a4_video_meta.csv`、`tables/t0_a4_probe.txt` |
| 1 | `t1_noaug_trunk.py` | 对照主干：不做缺失增强的完整输入主干（支持 `GMCM_SEED`／`GMCM_Q3_TAG` 出多种子权重） | `mat_q3_noaug.pt`、`q3_noaug_metrics.json` |
| 2 | `t2_attribution.py` | 归因模块：模态级作用程度 + 时间级关键证据 | 归因中间产物（供 t3 使用） |
| 3 | `t3_explain_a4.py` | 附件4 可解释预测：20 条预测 + 解释卡（30 字段） | `q3_predictions_explanations.csv`、`keyframes/*.jpg`（57 张） |
| 4 | `t4_perturbation.py` | 解释质量验证：留一遮蔽一致性 + 情感词典重合率 | `q3_perturbation_summary.json`、`tables/t4_leave_one_out_perturbation.csv` |
| 5 | `t5_figures.py` | 阶段图表：解释卡 ×2、模态作用分布、留一扰动、错误归因（错因图由 t9 产出） | `figures/fig_q3_*.png`（6 张，含附件4 分布图） |
| 6 | `t7_word_level_evidence.py` | 词级证据映射：50 位置 token 级证据聚合到原始文本的词 | `q3_predictions_explanations_wordlevel.csv`、`q3_word_level_summary.json` |
| 7 | `t8_explain_stability.py` | 跨种子解释稳定性（赛题"可量化、可复核"要求） | `q3_explain_stability.json`、`tables/q3_explain_stability.csv` |
| 8 | `t9_q3_error_attribution.py` | **验证集错误归因（题面四(一)4.(5) 明文要求）**：对 Q3 主干 `mat_q3_noaug` 重做混淆矩阵 + 分层错误 + 典型错误清单，归因方式与 t24（Q2 集成）一致，便于两问对照 | `q3_error_attribution.json`、`tables/t9_q3_confusion_matrix.csv`、`t9_q3_error_attribution.csv`、`t9_q3_typical_errors.csv`、`figures/fig_q3_error_attribution.png` |
| 9 | `t6_pack_handoff.py` | Q3 素材包制作（给论文撰写用，不含模型权重） | `output/q3/handoff/q3_handoff.zip` |
| 10 | `t10_polarity_discrimination.py` | **分极性模态作用差异（题面四(一)4.(3)）+ 归因量判别力对比**：Part A 按真实标签（验证集 150 条）/预测极性（附件4 20 条）分组，bootstrap 95% CI + 置换检验；Part B 在同一批样本上对比 注意力质量／门控／梯度／遮蔽敏感度 的逐样本模态区分度（含主干模型自检） | `tables/t10_polarity_contribution.csv`、`t10_permutation.csv`、`t10_discrimination.csv`、`t10_sample_level.csv`、`figures/fig_q3_polarity_contribution.png`、`fig_q3_discrimination.png`、`output/q3/t10_summary.json` |
| 11 | `t11_pos_statistics.py` | **词级证据词性统计（2026-09-25 增补）**：NLTK 平均感知机标注器（整句标注+词形回查），证据词 vs 全句实词的词性构成 + Fisher 精确富集检验；把"词典重合率未提升"转化为解释性发现 | `tables/t11_pos_statistics.csv`、`output/q3/t11_pos_summary.json`、`figures/fig_q3_pos_distribution.png` |
| 12 | `t12_evidence_semantics.py` | **关键证据语义描述（2026-09-25 增补，解释卡新增 2 列）**：语音段→openSMILE eGeMAPSv02 LLD（基频/响度/HNR，相对全片基线的 z 值）→"基频升高(+1.2σ)"类中文描述；视觉帧→OpenFace 17 AU+3 头姿→"嘴角上扬 +2.1σ"类描述；阈值 \|z\|≥0.5 取 top-2 | 解释卡 `evidence_audio_desc`/`evidence_vision_desc` 两列、`tables/t12_evidence_semantics.csv`（636 行明细）、`output/q3/t12_semantics_summary.json` |
| 13 | `t13_fragment_importance.py` | **主要参考模态内局部片段重要性分布（2026-09-26 增补，补齐赛题 Q3-(3) 逐字要求）**：(a) 三模态证据片段 top-1 占比跨样本分布（箱线+散点，文本 n=18／语音 n=20／视觉 n=19）；(b) 文本词级 top-k 累计贡献曲线（k≤12，中位数+四分位带，top-5 累计中位 0.655）。词级数据覆盖 18/20（wordlevel 表缺 07、18） | `tables/t13_fragment_importance.csv`（20 行）、`figures/fig_q3_fragment_importance.png` |

> 另：`code/t26_pred_distribution_figure.py`（根目录，**跨问题**）读两份预测 CSV，出两张"预测分布展示图"——
> 附件3（30 条，属问题2）→ `output/q2/figures/fig_q2_a3_pred_distribution.png`；
> 附件4（20 条，属问题3）→ `output/q3/figures/fig_q3_a4_pred_distribution.png`。对应题面 3.(3) 与 4.(4) 的"结果展示"。

**Q3 关键数值（来源见 §7；2026-09-25 主干统一为 `mat_q3_noaug` 后重跑）**：
附件4 20 条平均作用程度 文本 0.865／视觉 0.114／语音 0.021，主导模态文本 20/20；
**附件4 预测分布：负 9／中 3／正 8**；留一遮蔽（n=150，k=5）梯度证据 |Δŷ| **0.347**
vs 随机 0.134 vs 最低 0.046（胜出率 60.7%，整模态屏蔽 0.743）；
解释稳定性：主导模态一致率 1.0000（3 种子）；词级证据覆盖 18/20，
内容词重合率 token 级 0.042 → 词级 0.033 → 过滤后 0.047。

**分极性作用差异（t10，验证集 150 条按真实标签）**：视觉作用程度随极性单调递增
负向 0.070 → 中性 0.108 → 正向 0.137（负向 CI 上界 0.085 < 正向 CI 下界 0.112），
置换检验 p 文本 0.0018／语音 0.0848／**视觉 0.0016**；文本反向最高（负向 0.911）。
即"负向情感几乎纯文本驱动（音+视合计仅 0.089），正向情感视觉贡献为负向的 2.0 倍"。

**归因量判别力（t10，同一批 150 条）**：逐样本模态区分度 max−min 均值
注意力质量 **0.0000** < 门控 0.0166 < 梯度层 0.3113 < 遮蔽敏感度 **0.8435**；
梯度层与因果层互为交叉验证（Spearman 0.9167）。
⚠️ 注意力质量恒为 1/3（行 softmax 恒等式）⇒ 其"主模态一致率 0.987"是并列取首元素的假象，不可读。

**词性统计（t11，2026-09-25 增补）**：top-5 证据内容词以**名词为主（55.4%）**，
形容词仅 10.8%、副词 6.2%；与全句实词背景构成（名词 48.8%／形容词 10.0%）相比
富集比 0.78 至 1.14，Fisher 精确检验全部 p≥0.38（n=65 vs 160，无显著富集）；
情感词典命中仅 3/65（hate/terrible 等，2 个形容词）。
⇒ 词典重合率低的根源是 **MOSEI 转写的话题性（名词主导）**，模型证据在词性维度与句子同构、
未偏向也未回避情感词性——"重合率未提升"由此从否定结果变为有解释的发现。

**证据语义描述（t12，2026-09-25 增补）**：解释卡新增 `evidence_audio_desc`／`evidence_vision_desc`
两列——语音段描述如"音质(HNR)更干净(+1.6σ)、基频升高(+1.2σ)"（eGeMAPSv02 LLD 基频/响度/HNR
相对全片浊音基线的 z 值），视觉帧描述如"下巴上抬 +3.4σ、抿唇紧绷 +2.8σ"（OpenFace AU 强度
相对全片成功帧基线）；阈值 |z|≥0.5 取 top-2，不足则如实写"与全片均值接近"。
高频 AU：AU15 嘴角下垂（40 次）／AU26 下颌张开（36）／AU25 张嘴（35）——与说话动作一致。
头姿只报"俯仰/偏转/倾斜偏移"不作方向声称（OpenFace 符号约定未在本项目验证）。

---

## 6. 一键复现顺序

```bash
# ── Q1：特征提取与时序对齐（CPU，首次约数十分钟）──────────────────
python code/q1/t1_fetch_models.py        # 下载 BERT / wav2vec2（走魔搭社区）
python code/q1/t2_organize.py            # 生成 manifest
python code/q1/t3_extract_audio.py       # 语音特征（ffmpeg + openSMILE）
python code/q1/t4_extract_vision.py      # 视觉特征（OpenFace，8 进程并行）
python code/q1/t5_extract_text.py        # 文本特征（BERT 冻结前向）
python code/q1/t6_align.py               # CTC 词级对齐 + 50 位置重采样
python code/q1/t7_merge_crossval.py      # 合并特征 + 交叉验证
python code/q1/t8_summary.py             # 汇总表 + 对齐图 + 复现说明
python code/q1/t9_a2_membership.py       # 附件1↔附件2 归属核验
python code/q1/t10_delivery_check.py     # 交付自检
python code/q1/t11_pack_handoff.py       # 打包 Q1 交接包

# ── Q2：缺失鲁棒预测（CPU 约 6 分钟；云端 GPU 更快）──────────────
python code/q2/t1b_calibrate_detector.py # 缺失判据标定
python code/q2/t5_full.py                # 全量档训练 + 32 组消融（382.4 s）
python code/q2/t6_analysis.py            # 补充分析（探针/门控/严重度）
python code/q2/t7_finetune_text.py       # 文本塔微调（CPU 约 20 分钟）
python code/q2/t8_finetune_mm.py         # 多模态联合微调（建议 GPU）
python code/q2/t10_baselines.py          # 传统 ML 基线
python code/q2/t14_ensemble.py           # 三档集成

# ★ t17 四变体 × 多种子 —— **t18 的必需输入**（需 GPU；缺产物时 t18 会直接报错退出，不静默降级）
#   输出根默认 output/q2/t17_results_12s/<variant>_s<seed>/（可用 GMCM_T17_OUT 覆盖）
for s in 42 43 44 45 46 47 48 49 50 51 52 53; do
  for v in base selfmm; do
    GMCM_VARIANT=$v GMCM_SEED=$s python code/q2/t17_variant_gpu.py
  done
done
for s in 42 43 44 45 46 47; do
  for v in dlfr selfmm_dlfr; do
    GMCM_VARIANT=$v GMCM_SEED=$s python code/q2/t17_variant_gpu.py
  done
done
#   共 36 个 run（base/selfmm 各 12 种子 42 至 53、dlfr/selfmm_dlfr 各 6 种子 42 至 47），RTX 3090 上单 run 约 1 至 2 分钟
python code/q2/t17_aggregate.py          # 变体汇总 + 种子级集成（可选，供论文表格）
python code/q2/t17_significance.py       # 变体显著性检验（可选，读**6 种子档** output/q2/t17_results/）

python code/q2/t18_super_ensemble.py     # 超级集成 → 最终推荐方案（★ 依赖上面的 t17 产物）
python code/q2/t23_degradation_law.py    # 退化规律形式化
python code/q2/t24_error_attribution.py  # 错误归因
# 出图（顺序执行即可全量重绘，只出 PNG）
python code/q2/t4_figures.py
python code/q2/t25_confusion_figure.py

# ── Q2 模块贡献与补全基线（多种子统计检验，CPU；t28 逐种子跑）────
GMCM_SEED=42 python code/q2/t28_module_ablation_seeds.py   # s42 全复用定稿权重（约 2 min）
GMCM_SEED=43 python code/q2/t28_module_ablation_seeds.py   # s43 补训 4 组（约 15 min）
GMCM_SEED=44 python code/q2/t28_module_ablation_seeds.py   # s44 补训 4 组
GMCM_SEED=42 python code/q2/t30_imputation_baseline.py     # 补全基线 3 臂 × 3 种子（各约 12 min）
GMCM_SEED=43 python code/q2/t30_imputation_baseline.py
GMCM_SEED=44 python code/q2/t30_imputation_baseline.py
GMCM_SEED=42 python code/q2/t31_capacity_ablation.py       # 容量档位 64/256 两档 × 3 种子（128 档复用 G4）
GMCM_SEED=43 python code/q2/t31_capacity_ablation.py
GMCM_SEED=44 python code/q2/t31_capacity_ablation.py
python code/q2/t29_module_ablation_stats.py                # 聚合 + 配对 bootstrap + 3 张图（约 30 s）

# ── Q3：可解释预测（CPU）────────────────────────────────────────
python code/q3/t0_probe_a4.py            # 前置：附件4 视频元数据（t3 的关键帧时间映射必需）
python code/q3/t1_noaug_trunk.py         # 对照主干（seed=42 → mat_q3_noaug.pt）
GMCM_SEED=43 GMCM_Q3_TAG=_s43 python code/q3/t1_noaug_trunk.py   # 解释稳定性所需（t8 读 s43/s44）
GMCM_SEED=44 GMCM_Q3_TAG=_s44 python code/q3/t1_noaug_trunk.py
python code/q3/t2_attribution.py         # 归因模块
python code/q3/t3_explain_a4.py          # 附件4 解释卡 + 关键帧
python code/q3/t4_perturbation.py        # 留一遮蔽验证
python code/q3/t7_word_level_evidence.py # 词级证据映射
python code/q3/t8_explain_stability.py   # 解释稳定性
python code/q3/t10_polarity_discrimination.py            # 分极性作用差异 + 归因量判别力（约 2.5 min）
python code/q3/t10_polarity_discrimination.py --figs-only # 只重绘两张图（跳过归因复算）
python code/q3/t11_pos_statistics.py      # 词性统计（需 nltk + averaged_perceptron_tagger_eng）
python code/q3/t12_evidence_semantics.py  # 证据语义描述（解释卡新增 2 列；需 openSMILE/OpenFace/ffmpeg）
python code/q3/t9_q3_error_attribution.py # ★ 验证集错误归因（题面 4.(5)）
python code/q3/t5_figures.py             # 出图

# ── 跨问：专项测试集预测分布展示图（题面 3.(3) / 4.(4)）──────────
python code/t26_pred_distribution_figure.py   # 同时出附件3、附件4 两张分布图
```

云端（GPU）实验的打包／上传／跑批／回传脚本见 `code/_archive/cloud/`，流程说明见
`reports/CLOUD_GPU_PLAN.md` 与 `reports/CLOUD_ENV_VERSIONS.md`（含实测环境版本）。

---

## 7. 关键数值 → 来源文件 反查

| 数值／结论 | 来源文件 |
|---|---|
| 附件1↔附件2：id 精确 18/100、`video_id` 级 75/100、25 条不在附件2 | `output/q1/tables/t9_a2_membership.csv`、`output/q1/README_reproduce.md` §10 |
| 文本编码同源性 Pearson = 1.0000（n=18） | `output/q1/tables/text_encoding_verification.csv` |
| 特征维度 文本768／语音50／视觉35、统一 50 位置 | `output/q1/q1_features.pkl` 字段表、`output/q1/README_reproduce.md` §8 |
| 全量档基线 Acc 0.6484／宏F1 0.6254／MAE 0.5960／Corr 0.6465 | `output/q2/t14_ensemble_metrics.json`（`combo = main`） |
| 平凡基线 Acc 0.4643／MAE 0.7808 | `output/q2/full_metrics.json` → `trivial_baseline` |
| 32 组消融、模型参数 1,359,242、全量档耗时 382.4 s | `output/q2/full_metrics.json` |
| 传统基线 RF 0.5591／XGB 0.6113／LGBM 0.5975（complete 场景 Acc） | `output/q2/t10_baselines_metrics.json` → `metrics` |
| 文本塔微调 Acc 0.6470／加权F1 0.6356／MAE 0.5628／Corr 0.6899 | `output/q2/t7_finetune_text_metrics.json` → `best.metrics` |
| ★ **最终推荐方案 `t14_plus_selfmm`：Acc 0.6470／宏F1 0.6094（先验 0.6208）／加权F1 0.6386／MAE 0.5523／Corr 0.6997** | `output/q2/t18_super_ensemble_metrics.json` → `recommended.metrics` |
| ↑ 该方案的 t17 成员（种子集成预测） | `output/q2/t17_results_12s/<variant>_s<seed>/valid_pred.npz`（由 `code/q2/t17_variant_gpu.py` 产出，生成命令见 §6） |
| 附件3 最终推荐预测分布：正向 17／中性 9／负向 4 | `output/q2/t18_super_ensemble_metrics.json` → `a3_pred_distribution`、`output/q2/t18_final_a3_predictions.csv` |
| 附件3 冻特征主干预测分布：正向 13／中性 12／负向 5 | `output/q2/full_metrics.json` → `a3_pred_distribution`、`output/q2/q2_predictions.csv` |
| 退化规律 ΔCorr = a·r^0.7594±0.0114（4 个非退化组合） | `output/q2/t23_degradation_summary.json` |
| 文本敏感度 κ = 81.637；头部缺失 = 随机缺失的 1.501 倍 | `output/q2/t23_degradation_summary.json`（`type_effect`／`position_effect`） |
| 错误归因：n=728，相邻档 76.3%／跨档 23.7%，Neutral F1 0.410 | `output/q2/t24_error_attribution.json`、`output/q2/tables/t24_confusion_matrix.csv` |
| 误差与 |y| 的 Spearman = −0.432 | `output/q2/t24_error_attribution.json` → `stratified` |
| **模块贡献多种子检验**：E/C/G/C×G/C\|G 五对照全不显著，\|Δ\|≤1.1pp；G4−G3 完整输入 Acc 逐种子 +1.10/−0.96/+0.14（翻符号；mean +0.09pp、CI[−1.24,+1.51]） | **按 Acc 计**取 `output/q2/tables/t29_module_contrib_conditions.csv`（`contrast=C_given_G, metric=acc, condition=complete`）；**按 Pearson 计**取 `t29_winning_criteria.csv`（同对照 +0.22pp [−1.02,+1.34]）；聚合 JSON `output/q2/t29_module_ablation_stats.json` |
| **补全基线对照**：vs 均值补全 完整输入 +8.70pp Corr [4.63,12.85]、vs 插值 +7.96pp [4.09,12.00]、vs 零填充 +2.34pp [0.52,4.15]；r=0.7 时 +3.96/+3.22/+4.06pp | `output/q2/tables/t29_module_contrib_conditions.csv`（`vs_impute_*` 行）、`figures/fig_q2_imputation_baseline.png` |
| **容量档位**：升档 256×2 层 vs 现役 +1.10pp Corr [−0.53,+2.68]（不显著）；现役 vs 降档 64×1 层 −0.34pp [−1.85,+1.19]（不显著）⇒ 容量非瓶颈 | `output/q2/tables/t29_module_contrib_conditions.csv`（`cap_*` 行）、`output/q2/t31_capacity/`、`figures/fig_q2_capacity.png` |
| 附件4 平均作用程度 文本 0.828／视觉 0.142／语音 0.030；主导模态文本 20/20 | `output/q3/q3_explain_summary.json` |
| 留一遮蔽（n=150，k=5）证据 0.291／随机 0.111／最低 0.044 | `output/q3/q3_perturbation_summary.json` → `mean_dreg` |
| 解释稳定性：主导模态一致率 1.0000、文本 top-5 重合 0.497（随机 0.100） | `output/q3/q3_explain_stability.json` → `aggregate`、`random_baseline` |
| 词级证据覆盖 18/20（跳过 2 条） | `output/q3/q3_word_level_summary.json` |
| 对照主干（无缺失增强）指标 | `output/q3/q3_noaug_metrics.json` → `best` |
| **Q3 验证集错误归因**：Acc 0.6374／宏F1 0.6103／MAE 0.6455／Corr 0.6442；错误 264/728（**相邻档 72%、跨档 28%**）；各类 F1 负 0.679／中 **0.443**／正 0.709；\|y\| 与错误 Spearman **−0.381** | `output/q3/q3_error_attribution.json`、`tables/t9_q3_confusion_matrix.csv`、`figures/fig_q3_error_attribution.png` |
| 附件3 预测分布：负 4（13%）／中 9（30%）／正 17（57%）；强度均值 +0.24、标准差 0.62 | `output/q2/t18_final_a3_predictions.csv`、`figures/fig_q2_a3_pred_distribution.png` |
| 附件4 预测分布：负 9（45%）／中 3（15%）／正 8（40%）（noaug 主干结果） | `output/q3/q3_predictions_explanations.csv`、`figures/fig_q3_a4_pred_distribution.png` |
| **分极性模态作用**：视觉 负向 0.070／中性 0.108／正向 0.137；置换检验 p 文本 0.0018／语音 0.0848／视觉 0.0016（n=150，真实标签） | `output/q3/tables/t10_polarity_contribution.csv`、`t10_permutation.csv`、`figures/fig_q3_polarity_contribution.png` |
| **归因量判别力**：注意力质量 0.0000／门控 0.0166／梯度层 0.3113／遮蔽敏感度 0.8435（逐样本 max−min） | `output/q3/tables/t10_discrimination.csv`、`figures/fig_q3_discrimination.png` |
| **主干一致性校验（已统一）**：`load_trunk()` 缺省已改为 `mat_q3_noaug.pt`，t3/t4/t7/t10 于 2026-09-25 全部重跑；旧 `mat_full` 产物已被覆盖 | `code/q3/t2_attribution.py`、`output/q3/t10_summary.json` → `part_b.trunk_check` |
| **词性统计**：证据内容词 名词 55.4%／形容词 10.8%；vs 背景（48.8%／10.0%）富集比 0.78 至 1.14，Fisher p≥0.38；情感词典命中 3/65 | `output/q3/tables/t11_pos_statistics.csv`、`output/q3/t11_pos_summary.json`、`figures/fig_q3_pos_distribution.png` |
| **证据语义描述**：解释卡新增 2 列（语音"基频升高(+1.2σ)"类、视觉"嘴角上扬 +2.1σ"类）；636 条 z 值明细；高频 AU15/26/25 | `output/q3/q3_predictions_explanations.csv`（`evidence_*_desc` 列）、`tables/t12_evidence_semantics.csv`、`output/q3/t12_semantics_summary.json` |

---

## 8. 归档清单（`code/_archive/`，共 23 个文件）

归档 **不等于删除**：文件仍在项目内，只是移出主目录以保持 `code/` 只放支撑材料脚本。

### 8.1 探索/探查类（3）

| 文件 | 归档原因 |
|---|---|
| `q1/probe_a2_semantics.py` | 附件2 语义探查（一次性分析） |
| `q2/t0_probe.py` | 数据探查（结论已写入 `t0_data.py` 注释） |
| `q2/t20_datastructure.py` | 数据结构探查（结论已写入报告） |

### 8.2 被判定的负面结论实验（8，论文方法论章节素材）

| 文件 | 结论（见 `reports/Q2_V2_RESULTS.md`） |
|---|---|
| `q2/t11_module_ablation.py` | 模块级五组消融：差异全 ≤1.1pp < 标准误，读不出归因 |
| `q2/t13_meta_sampling.py` | M3S 元采样：5 种子下 0/32 缺失条件优于主干 |
| `q2/t15_m3s_seed_stats.py` | M3S 多种子统计 |
| `q2/t18_tta_modality.py` | 模态子集投票 TTA：Acc 掉 1 至 2pp |
| `q2/t19_threshold_calib.py` | 验证集阈值标定：样本外 Acc −2.9pp |
| `q2/t21_small_data.py` | 小样本范式探索（LoRA 等） |
| `q2/t22_corn.py` | **CORN 序数回归**（2026-09-24 本机 CPU 24.3 min）：与 base 12 种子均值逐指标不显著（最大 1.07σ）；同种子下 Acc 完全相同、宏F1 反低 3.2 pp |
| `q2/t12_make_lite_data.py` | 云端精简数据集生成（配套工具） |

### 8.3 其他（12）

| 文件 | 说明 |
|---|---|
| `q1/t12_rebuild_two_align.py` | 为 2 个典型样本重建绘图所需中间产物（`output/q1/work/` 曾被清理时使用） |
| `cloud/`（3 py + 7 sh） | 云端运维：打包上传（`cloud_ssh.py`）、环境搭建（`cloud_bootstrap.sh`）、跑批（`cloud_run_*.sh`、`t17_one_run.sh`）、调参（`cloud_tune_t8.sh`） |
| `q2/t9_pack_for_cloud.py` | 云端数据包制作（1117MB → 60.7MB） |

**取回方法**（归档脚本依赖同级 `config.py`，须放回原目录才能运行）：

```bash
mv code/_archive/q2/t13_meta_sampling.py code/q2/     # 例：取回 M3S 元采样脚本
mv code/_archive/cloud/cloud_ssh.py code/             # 例：取回云端运维脚本
```

---

## 9. 编号断层说明（常见疑问）

`code/q2/` 现有编号为 `t0, t1, t1b, t2, t3, t4, t5, t6, t7, t8, t10, t14, t16, t17×4, t18, t23, t24, t25`，
**缺号并非丢失**，而是对应脚本已归档（第 8 节）：

| 缺号 | 去向 |
|---|---|
| `t9`, `t11`, `t12`, `t13`, `t15`, `t19`, `t20`, `t21`, `t22` | 归档：探索类 + 负面结论实验 + 未执行脚本 |

`code/q1/` 缺 `t12`（归档，见上）；`code/q3/` 缺 `t6`（编号未使用）。

> `t17_variant_gpu.py` 曾一度归档，2026-09-24 复审后**取回在册**——它是 t18 推荐方案的
> **必需上游**（产出 `t17_results_12s/` 下的种子预测），归档会让头条指标无法复现。
> 同理 `q3/t0_probe_a4.py` 亦已取回（`t3_explain_a4.py` 的必需前置）。

---

## 10. 提交规范与体积核算（对接 D 阶段）

| 提交项 | 文件 | 体积 |
|---|---|---|
| Q1 特征与汇总表 | `q1_features.npz` + `q1_summary_100.csv` + 支撑表 | 约 7 MB |
| Q2 结果 | `full_metrics.json`、`t18_final_a3_predictions.csv`、`tables/`（34 个 CSV） | < 1 MB |
| Q3 结果 | 解释卡 2 份 CSV + `keyframes/`（57 张） | 约 3.2 MB |
| 论文配图（PNG 300dpi，13 张） | `output/q{1,2,3}/figures/*.png` | 约 2.5 MB |
| 代码（在册 46 个 py） | `code/` | 约 0.55 MB |
| **合计** | | **约 14 MB** ✓ 满足 ≤50MB |

> 中间产物（`output/q1/work/`、`output/q2/cloud/` 647MB、`output/q2/bert_text_ft.pt` 419MB）
> **不随附件提交**；预览图 `figures/_preview/`（72dpi）亦不进提交包。
> 提交前须复核：**物内不得出现参赛单位、队员姓名、队伍编号**（`code/q1/t10_delivery_check.py`
> 与 D 阶段身份扫描共同把关）。

---

## 11. 已知缺口与后续动作

| 项 | 状态 |
|---|---|
| 论文正文（竞赛统一格式） | 未撰写（素材齐备，见 `reports/TECHNICAL_REPORT.md`） |
| Q3 交接包 | ✅ 已生成（`output/q3/handoff/q3_handoff.zip`，4.48 MB / 93 文件；Q1/Q2 亦有） |
| D 阶段：打包 / 身份扫描 / 6verity 验收 | 未执行（D1 打包脚本待建；D2 身份扫描已闭合；D3 验收待做） |
| 云端实验复现 | 实例已释放；脚本在 `code/_archive/cloud/`，环境版本见 `reports/CLOUD_ENV_VERSIONS.md` |

### 11.1 2026-09-24 复审已修复项（提交前代码审查）

| 问题 | 处理 |
|---|---|
| ★ **t18 头条结果不可复现**：读 `t17_results_12s/` 但无脚本产出该目录，且成员缺失时**静默降级**为 `t14_three`（Corr 0.6997→0.6972） | `t17_variant_gpu.py` **取回在册**；路径统一到 `config.T17_OUT_DIR`；成员缺失改为**直接退出并打印生成命令**；§6 补生成步骤 |
| Q3 复现链缺 2 环（`t0_a4_video_meta.csv` 依赖已归档脚本；s43/s44 权重生成命令只在错误提示里） | `t0_probe_a4.py` **取回在册**；§6 补齐 `GMCM_SEED=43/44 GMCM_Q3_TAG=_s43/_s44` 命令 |
| Q1 无环境变量支持、根路径硬编码两次 | `code/q1/config.py` 引入与 q2 同款 `_path()`（`GMCM_ROOT`/`GMCM_MODELS`/`GMCM_OUT1` 等）；`t1_fetch_models.py` 改为从 config 取 |
| 多处 CWD 相对路径与云端路径写死 | `t14`/`t18`/`t23`/`t24`/`t17_*` 全部改读 `config` 常量；新增 `first_existing()` 做"本机产物优先、云端副本兜底" |
| t23/t24 缺数据时静默跳过 → 图上静默少一条曲线 | 改为 `logger.warning` 并明确告知缺哪个文件、如何补齐 |
| t18 产物 `note` 与 `RECOMMENDED_COMBO` 自相矛盾 | note 改为与实际推荐配置一致 |
| `t4_figures.py` 硬编码冻结主干四项指标 | 新增 `_frozen_metrics()`，从 `t18_super_ensemble_metrics.json` 的 main 记录读取（重绘后 PNG **字节级一致**，证明取数正确） |
| 本文档 §1/§2/§5 脚本数与实际不符 | 已按实际重算（在册 46 py / 10 038 行） |

> 验证记录：修复后重跑 `t18_super_ensemble.py` → t17 四变体全部加载（12/12/6/6 种子，零跳过），
> 推荐方案五项指标与修复前**完全一致**（`t18_final_a3_predictions.csv`、`t18_final_valid_pred.npz`
> 字节级未变）；重跑 `t4_figures.py` 五张图字节级未变。

### 11.2 三分类上限的实证（2026-09-24 晚，两个新实验均被否定）

**背景**：`t18` 推荐方案 `t14_plus_selfmm` 是**为 Corr 选**的，其分类指标（宏F1 0.6094）低于单主干
`main`（0.6254）；而 `t18` 的 Acc 网格上界（0.6593）权重恰为 `main`+`t8` 等权。据此曾推测
"改成分类导向方案可白赚 1.2 pp"。**两个实验分别对此做了检验，均否定。**

**实验一 `t27_cls_ensemble.py`（预设组合 + 配对 bootstrap + McNemar，56.2 s）**

| 组合 | Acc | 宏F1 | 加权F1 | MAE | Corr |
|---|---|---|---|---|---|
| `main` 单模 | 0.6484 | 0.6254 | 0.6475 | 0.5960 | 0.6465 |
| **`main`+`t8`（分类导向）** | **0.6593** | **0.6357** | **0.6590** | 0.5604 | 0.6864 |
| `main`+`t7`+`t8`+`selfmm`（当前推荐） | 0.6470 | 0.6094 | 0.6386 | **0.5523** | **0.6997** |

统计检验（分类导向 − 当前推荐）：**McNemar 精确检验 p = 0.2430**；配对 bootstrap Acc 差值
**+1.228 pp，95% CI [−0.549, +3.159]（跨 0）**。→ **差异不显著**，不能宣称分类导向更优。
（差异仅体现在 47/728 条样本上：28 条翻转改进、19 条翻转变差。）

> **副产品**：`main`+`t8`+`selfmm` 与当前推荐的 Acc/宏F1 **完全相同**（0.6470/0.6094）
> → `t7` 对分类结果**零影响**（argmax 一条未变），它是纯回归成员。

**实验二 `t22_corn.py`（CORN 序数回归，本机 CPU 24.3 min，早停第 6 轮 / 最优第 3 轮）**

| 对照 | Acc | 宏F1 | 加权F1 | MAE | Corr |
|---|---|---|---|---|---|
| CORN（seed 42） | 0.6429 | 0.5913 | 0.6234 | 0.5719 | 0.6807 |
| `t17_base` 同种子 s42 | **0.6429** | **0.6237** | **0.6450** | **0.5572** | **0.6914** |
| `t17_base` 12 种子均值±σ | 0.6387±0.0115 | 0.5915±0.0234 | 0.6229±0.0181 | 0.5908±0.0176 | 0.6774±0.0093 |

- **对 12 种子均值**：逐指标 z 值最大仅 **1.07σ**（MAE），全部不显著 → 无增益；
- **对同种子 s42**：Acc 完全相同（0.6429），但宏F1 低 3.2 pp、加权F1 低 2.2 pp
  ——（注：s42 本身是宏F1 上的幸运种子，不宜单独作对照，故以 12 种子均值为准）。

**结论**：**CORN 无收益**，与"M3S / 模块消融 / TTA / 阈值标定 / LoRA"一样被否定。
连同实验一，**三分类在当前约束下（3395 训练 / 728 验证 / 仅附件数据）已无任何可检测的改进空间**：
判赢门槛需 ≥ 1.5σ ≈ **2.7 pp**，而所有"看起来合理"的方案收益都在 ±1.3 pp 内。

> **这是本项目第 3、4 次自我纠错**（前两次：t8 的 3→6 种子、M3S 的 1→5 种子）。
> 论文方法论章节可直接使用这条主线：**在 728 条验证集上，小于 2.7 pp 的改进无论多合理都读不出来**。

> 本文件由人工核对生成，所有数值均从第 7 节所列产物文件读出后写入，未凭记忆填写。
> 若后续重跑脚本导致数值变化，以产物文件为准并同步更新第 7 节。
