# 交接包增量更新说明（2026-09-24 晚）

> 本包**只含相对"已发出旧包"发生变化/新增的文件**，用于覆盖到你已有的 `q1_handoff/`、`q2_handoff/` 目录。
> **未变动的文件一律不重发**（判定依据见文末）。若你手上没有旧包，请直接索取三包全量版。

## 一、为什么会有这次更新

1. **配图规范升级**：全部插图改为 **300dpi PNG**，画布宽度锁定论文版心宽（A4 − 左右 3.17cm ≈ 5.77 in）。
   原因是旧图画布过宽（3/4 面板图达 11.6/15.5 in），插入论文后被等比缩小，**印刷字号只剩 3~4 pt，不可读**；
   现在锁定版心宽后，印刷字号＝设定值 8.5 pt。
2. **配图统一风格**：新增统一样式模块 `academic_style.py`（字体、语义配色、灰度可分线型、图例下移共享、
   面板 `(a)(b)` 短标签、导出前自检）。
3. **Q1 对齐图重绘**：词区间色带与词文本移到波形上方留白带，不再压住波形。
4. **代码结构整理**：过程/探索/云端脚本移入 `code/_archive/`，包内代码快照同步（**部分旧脚本从包内删除**）。

## 二、Q1 增量（`q1_handoff/`）

| 包内路径 | 动作 | 说明 |
|---|---|---|
| `figures/alignment_000_Positive.png` | **替换** | 重绘：版心宽 + 统一样式；词文本上移 |
| `figures/alignment_008_Negative.png` | **替换** | 同上 |
| `code/t8_summary.py` | **替换** | 样式统一；新增"本脚本会整体重写 README"的警示注释 |
| `code/academic_style.py` | **新增** | 出图样式模块（`t8_summary.py` 依赖，缺了无法重绘） |
| `CODE_OUTPUTS_MANIFEST.md` | **新增** | 全项目脚本/产物/关键数值索引（论文引用数值时反查用） |
| `code/probe_a2_semantics.py` | **删除** | 一次性探查脚本，已归档，非支撑材料 |

## 三、Q2 增量（`q2_handoff/`）

| 包内路径 | 动作 | 说明 |
|---|---|---|
| `figures/fig_q2_*.png`（5 张） | **新增** | 替代原同名 PDF：退化曲线／位置-可用性／门控-严重度／判据标定／微调对比 |
| `figures/t23_degradation_law.png` | **新增** | 替代原 PDF |
| `figures/t24_error_attribution.png` | **新增** | 替代原 PDF；**改为两面板**（混淆矩阵已独立成图） |
| `figures/fig_q2_confusion_matrix.png` | **新增** | 全新：混淆矩阵独立成图（计数 + 行归一化） |
| `figures/*.pdf`（6 张） | **删除** | 已被上述 PNG 取代 |
| `code/q2/t4_figures.py` | **替换** | 重写：版心宽、图例下移共享、灰度可分 |
| `code/q2/t23_degradation_law.py` | **替换** | 图例下移；幂指数说明并入面板标签 |
| `code/q2/t24_error_attribution.py` | **替换** | 三合一改两面板；长标签改横向条形 |
| `code/q2/t25_confusion_figure.py` | **新增** | 独立混淆矩阵图脚本 |
| `code/q2/t16_pack_handoff.py` | **替换** | 修两处取文件路径错误（取图/取云端脚本） |
| `code/academic_style.py` | **新增** | 出图样式模块（出图脚本依赖） |
| `CODE_OUTPUTS_MANIFEST.md` | **新增** | 全项目索引 |
| `00_导读与写作指引.md` | **替换** | 补充"配图改为 PNG + 负面实验脚本已归档"两点提示 |
| `code/q2/` 下 12 个脚本 | **删除** | 已归档到 `code/_archive/q2/`（探索/负面结论实验/未跑）：<br>`t0_probe`、`t9_pack_for_cloud`、`t11_module_ablation`、`t12_make_lite_data`、`t13_meta_sampling`、`t15_m3s_seed_stats`、`t17_variant_gpu`、`t18_tta_modality`、`t19_threshold_calib`、`t20_datastructure`、`t21_small_data`、`t22_corn`<br>⚠️ **其结论与数据仍在包里**（`metrics/`、`tables/` 与报告），只是执行脚本不再随包发 |

## 四、明确**未变动、不必重发**的部分

- `q1_handoff/`：`manifest.csv`、`q1_summary_100.csv`、`q1_summary_wide.csv`、`README_reproduce.md`、
  `tables/*.csv`、`ANALYSIS_MODELING_REPORT.md`、`00_导读与写作指引.md`
- `q2_handoff/`：`metrics/*.json`、`predictions/*.csv`、`tables/*.csv`、`t8_cloud/**`、
  `ANALYSIS_MODELING_REPORT.md`、`RESULTS_REPORT.md`、`Q2_V2_RESULTS.md`、`LITERATURE_BENCHMARK_SURVEY.md`

**判定依据**：改动前后对 `output/` 下 309 个 CSV/JSON/MD 做哈希比对——除 `README_reproduce.md`
（重跑被覆盖后已从旧包逐字节还原，MD5 `824d5a84…`）与一个新建的重建状态表外，**零差异**；
即所有数值类产物与旧包完全一致，只有图件与代码快照发生变化。

## 五、怎么用

**方式 A（推荐，最省事）**：解压后把 `q1_handoff/`、`q2_handoff/` 两个目录**直接拖到**你已有同名目录上覆盖，
再按第二、三节的"删除"行手动删掉对应旧文件。

**方式 B**：重新索取三包全量版（`q1_handoff.zip` 0.81 MB / `q2_handoff.zip` 1.13 MB /
`q3_handoff.zip` 4.31 MB），覆盖旧包，无需手动删除。

## 六、Q3 说明

Q3 是**首次交付**，没有增量概念——请直接使用整包 `q3_handoff.zip`（4.31 MB，含 20 条解释卡、
57 张关键帧、4 张配图、7 个指标 JSON）。写作要点见包内 `00_导读与写作指引.md`。

---

## 七、第二批补充（2026-09-24 22:00 追加，4 项）

补齐题面两个明文要求后，Q2 侧又新增了 1 张图与 1 个脚本，总索引也更到最新，故本增量包同步更新：

| 包内路径 | 动作 | 说明 |
|---|---|---|
| `q2_handoff/figures/fig_q2_a3_pred_distribution.png` | **新增** | 附件3（30 条）预测分布展示图：极性分布（负 4/中 9/正 17）+ 强度分布（均值 +0.24、σ 0.62）。对应题面 3.(3) 的"结果展示" |
| `q2_handoff/code/t26_pred_distribution_figure.py` | **新增** | 产出上述图与附件4 分布图的**跨问**脚本（`code/` 根目录） |
| `q1_handoff/CODE_OUTPUTS_MANIFEST.md`<br>`q2_handoff/CODE_OUTPUTS_MANIFEST.md` | **替换** | 总索引更新：脚本 41→44 个、新增 Q3 错误归因与预测分布两类产物、数值反查表新增 3 项 |

> 说明：Q3 整包（`q3_handoff.zip`）已包含附件4 分布图与错误归因全套产物，无需用本增量包补 Q3。
>
> 另：题面 4.(5) 要求的"问题3 模型验证集错误归因"已完成（新增 `code/q3/t9_q3_error_attribution.py`），
> 结论为：错误 264/728（相邻档 72%、跨档 28%），Neutral F1 0.443，|y| 与错误 Spearman −0.381——
> 全套产物随 Q3 整包交付。

---

## 八、第三批补充：补齐 Q2 关键指标与**最终提交文件**（22:03 追加，7 项）

**原因**：核对发现原 Q2 素材包（以及本增量包的前一版）**漏收 7 个关键文件**——
其中两个是论文问题2 章节的核心依据，缺了它们**论文无法直接引用最终结果**：

| 包内路径 | 为什么关键 |
|---|---|
| `q2_handoff/predictions/t18_final_a3_predictions.csv` | ★ **附件3 最终提交文件**（30 条，推荐口径 `t14_plus_selfmm`）。原包只有冻特征主干与 t8 变体的预测，**没有最终提交版本** |
| `q2_handoff/metrics/t18_super_ensemble_metrics.json` | ★ **最终推荐口径的全部指标**：Acc 0.6470 / 宏F1 0.6094（先验校正 0.6208）/ 加权F1 0.6386 / MAE 0.5523 / Corr 0.6997，及附件3 预测分布 |
| `q2_handoff/metrics/t23_degradation_summary.json` | ★ 题面 3.(2) 要求的**退化规律**汇总：ΔCorr = a·r^0.759±0.011、κ=81.6、head 1.50× |
| `q2_handoff/metrics/t24_error_attribution.json` | ★ 题面 3.(4) 要求的**错误归因**汇总：n=728、相邻档 76%、Neutral F1 0.410、\|y\| 相关 −0.432 |
| `q2_handoff/metrics/t18_tta_metrics.json` | TTA 被否定的证据（论文方法论章节的负面结论素材） |
| `q2_handoff/metrics/t19_threshold_calib.json` | 阈值标定被否定的证据（同上） |
| `q2_handoff/metrics/t20_datastructure.json` | 数据结构探查结论（口径与先验分布的依据） |

> 校验方式：以上 7 个文件已逐一与磁盘最新产物做哈希比对，**全部一致**。
> 打包脚本 `code/q2/t16_pack_handoff.py` 的清单已同步修正，后续重打不会再漏。
> 相应地，Q2 整包已重打为 **1.20 MB / 117 文件**（原 1.13 MB / 107 文件）。
