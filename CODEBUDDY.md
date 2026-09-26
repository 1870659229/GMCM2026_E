# GMCM2026_E 项目记忆（项目级）

> 本文件是**项目级**上下文：供协作时快速掌握项目状态、环境与本机约束。
> IDE 侧另有一份私有记忆（用户偏好类）存于 `C:\Users\18706\.codebuddy\projects\d-py_project-GMCM2026_E\memory\`，两处分工：本文件记项目事实，IDE 记忆记协作偏好。

## 1. 题目

2026 中国研究生数学建模竞赛 **E 题**：复杂场景下多模态情感预测的数学建模与算法设计。
数据基础：CMU-MOSEI 英文多模态情感数据集。三问：

| 问题 | 任务 | 数据 |
|---|---|---|
| Q1 | 多模态情感特征提取与时序对齐的数学建模 | 附件1（100 条原始视频） |
| Q2 | 模态局部缺失条件下的鲁棒情感预测 | 附件2 训练/验证 + 附件3 推理 |
| Q3 | 可解释性情感预测 | 附件2 训练/验证 + 附件4 推理 |

## 2. 进度

- **Q1 已完成**（2026-09-23）：方案 + 实现 + 全部交付物。
- **Q2 已完成**（2026-09-24，全量档，**全程本机 CPU，未用 GPU**）：
  - 训练：3395 条全量 / 早停第 15 轮（最优第 7 轮）/ 含 32 组消融与附件3 推理共 **382.4 s**；
  - 完整输入验证集 **Acc 0.6484 / 宏 F1 0.6254 / MAE 0.5960 / Pearson 0.6465**（平凡基线 Acc 0.4643 / MAE 0.7808）；
  - 32 组消融矩阵规律：**文本主导**（T/TA/TV/TAV 退化明显，A/AV 几乎无影响）、退化随时长单调、
    **头部缺失最伤**（head 0.6099 < mid 0.6387 < tail 0.6470）；
  - 补充分析（`t6_analysis.py`）：仅音频 Acc 0.4643 ≈ 多数类、仅视觉 0.4354，**线性探针证明瓶颈在特征层而非融合层**
    （音频探针 Pearson 0.079 ≈ 模型 0.066；视觉 0.179 < 模型 0.236）；门控随视听可用率下降正确降权；缺失越重错误率越高；
  - 附件3 30 条预测：Positive 13 / Neutral 12 / Negative 5（`output/q2/q2_predictions.csv`）。
- **Q3 已完成**（2026-09-24，本机 CPU）：
  - 归因：模态级改用**逐位置遮蔽敏感度**（原"注意力质量聚合"实测恒为 1/3 被推翻，见报告 §7.2），
    时间级保留 **rollout × gradient**，两法 Spearman 0.22 至 0.83；
  - 附件4 20 条解释卡（`output/q3/q3_predictions_explanations.csv`，30 字段）+ **57 张关键帧**；
    平均作用程度 文本 0.865 / 视觉 0.114 / 语音 0.021；主导模态文本 20/20；
    **预测分布 负 9 / 中 3 / 正 8**；
  - 留一遮蔽验证（n=150, k=5）：梯度证据 |Δŷ| **0.347** vs 随机 0.134 vs 最低 0.046（胜出率 60.7%）；
    词级证据覆盖 18/20，内容词重合率 0.042（**词性统计**：证据以名词为主 55.4%，与全句实词构成
    同构，Fisher p≥0.38 → 重合率低源于转写的话题性，非证据偏倚）；
  - **⚠️ 2026-09-25 更正**：`load_trunk()` 缺省已改为 `mat_q3_noaug.pt`（此前 t3/t4/t7 误用
    mat_full），t3/t4/t7/t10 已全部重跑，本段数值基于 noaug 主干；分极性作用差异与归因量判别力
    见 `output/q3/tables/t10_*.csv`（视觉作用程度 负 0.070/中 0.108/正 0.137，p=0.0016）；
  - **⚠️ 缺失增强收益主张已撤回**：t29 三种子检验显示"缺失增强净收益 +1.1pp"是 seed 42 幸运值
    （逐种子 +1.10/−0.96/+0.14，CI [−1.24,+1.51]），模块贡献详见 `reports/CODE_OUTPUTS_MANIFEST.md` §4.4。
- **文本塔微调试点已完成**（2026-09-24，本机 CPU **20.1 min**，`code/q2/t7_finetune_text.py`）：
  仅文本微调 BERT-base（109.6M 全参可训）**Acc-3 0.6470 / 加权F1 0.6356 / MAE 0.5628 / Corr 0.6899**，
  对比三模态冻特征 MAT（0.6484 / 0.6475 / 0.5960 / 0.6465）——**回归指标反超**（Corr +4.3 pp、MAE −0.033），分类持平；
  与文献 MulT 的 Corr 差距由 −8.7 pp 缩到 −4.3 pp，MAE 已接近（0.5628 vs 0.5593）。**"微调更优"被自己的数据证实。**
- **指标对标调研已完成**（`reports/LITERATURE_BENCHMARK_SURVEY.md`）：Acc-3 低 MulT 2.2 pp、加权 F1 持平，
  **回归 Corr 低 8.7 pp 是差距集中区**；关键背景是赛题训练集仅 3395 条 = 官方 MOSEI(16326) 的 **20.8%**，评测集也不同。
- **多模态联合微调（t8）已完成**（2026-09-24，恒源云 RTX 3090 单次全量仅 56 至 96 s）：
  `code/q2/t8_finetune_mm.py`（110.8M 参数 = BERT 109.5M + MAT 1.4M，text 特征改由可训练 BERT 现场生成，
  其余逐层复用 MAT）。**6 种子统计：Acc 0.6403±0.0089 / Corr 0.6787±0.0074**；
  对照冻特征主干（0.6484 / 0.6465）：仅 **Corr +3.22 pp（4.35σ 显著）**，其余三项不显著。
  超参搜索发现降融合层 lr（3e-4→1e-4）使宏F1 +4.3 pp，已固化默认值。
- **Q2 v2 完整结果见 `reports/Q2_V2_RESULTS.md`**（2026-09-24 新增，含全部新增实验）。
  三项被验证有效：**三档集成**（Acc 0.6511 / MAE 0.5530 / **Corr 0.6972**，距 0.70 仅 0.3 pp）、
  **t8 微调**（Corr 显著 +3.22 pp）、**传统 ML 基线对照**（RF 0.5591 < XGB 0.6113 < LGBM 0.5975 < MAT 0.6484）。
  **两项被多种子否定**：**M3S 元采样**（arXiv:2210.03428，FOMAML 实现，5 种子下 0/32 缺失条件优于主干）、
  **模块级五组消融**（差异全 ≤1.1 pp < 1.77 pp 标准误，读不出归因）。
  **核心方法论教训**：728 条验证集上 1 至 2 pp 差异基本是噪声，单种子结论不可信（t8 的 3 种子 vs 6 种子、
  M3S 的单种子 vs 5 种子两次翻转）；宏F1 种子间标准差达 2.87 pp（小数类 Negative 仅 18/728 条）。
- GPU 化改造与租机手册：`config.py` 的 `DEVICE` 自动探测 + 路径环境变量化（`GMCM_*`）、
  `t9_pack_for_cloud.py` 打包（经优化：去 `text` 字段 + float64→float32 + BERT 改由云端魔搭下载，
  **1117 MB → 60.7 MB，上传仅 207 s**）、`reports/CLOUD_GPU_PLAN.md`（云上流程留档，已跑通）。
- **统一技术文档**（问题分析+建模思路+实测结果）见 `reports/TECHNICAL_REPORT.md`（2026-09-25 合并重写，替代旧 `ANALYSIS_MODELING_REPORT.md` 与 `RESULTS_REPORT.md`）。

## 3. 目录结构

```text
GMCM2026_E/
├── 题面/赛题_E题.md              # 赛题原文
├── E题/E题数据/                  # 附件1 至 4 原始数据
├── code/q1/                      # Q1 脚本 16 个（config + t1 模型下载/t2 清单/t3 语音/t4 视觉/t5 文本
│                                 #   /t6 CTC 对齐/t7 合并核验/t8 汇总+图/t9 归属核验/t10 交付自检/t11 打包
│                                 #   + fig2/3/4 论文图脚本 + t12 素材包自检，后 4 个 2026-09-26 自素材包回收）
├── code/q2/                      # Q2 脚本 22 个（config + t0 数据接口/t1 缺失/t1b 判据标定/t2 MAT/t3 公共管线
│                                 #   /t4 图/t5 全量+32组消融/t6 补充分析/t7 文本微调/t8 多模态微调
│                                 #   /t10 传统基线/t14 集成/t16 打包/t17 变体跑批+聚合+显著性+状态/t18 超级集成
│                                 #   /t23 退化规律/t24 错误归因/t25 混淆矩阵图）
├── code/q3/                      # Q3 脚本 10 个（t0 附件4视频元数据/t1 对照主干/t2 归因/t3 解释卡
│                                 #   /t4 扰动验证/t5 图/t6 打包/t7 词级证据/t8 解释稳定性/t9 错误归因）
├── code/academic_style.py        # 插图统一样式模块（版心反推尺寸 + 导出前自检，被 7 个脚本 import）
├── code/_archive/                # 归档：探索/负面结论实验/云端运维 共 23 个文件（见下列说明）
│                                 #   ├── q1/ probe_a2_semantics、t12_rebuild_two_align
│                                 #   ├── q2/ t0_probe、t9_pack_for_cloud、t11 模块消融、t12 轻量数据、
│                                 #   │      t13 M3S、t15 M3S多种子、t18 TTA、
│                                 #   │      t19 阈值标定、t20 数据结构、t21 小样本、t22 CORN(未跑)
│                                 #   └── cloud/ cloud_*.py|sh（打包/上传/跑批/调参）+ t17_one_run.sh
│                                 #   ⚠️ 归档脚本依赖同级 config.py，取回须放回原目录
│                                 #   ⚠️ t17_variant_gpu / q3_t0_probe_a4 已于 2026-09-24 取回在册
│                                 #      （前者是 t18 头条结果的必需上游，后者是 t3 解释卡的必需前置）
├── output/q1/                    # Q1 交付物（features/ tables/ figures/ handoff/ + CSV + README）
├── output/q2/                    # Q2 交付物（full_metrics.json + q2_predictions.csv + mat_full.pt + tables/ + figures/
│                                 #   + handoff/q2_handoff.zip 交接包 + cloud/ 云端 t8 全部产物）
├── output/q3/                    # Q3 交付物（解释卡 CSV + 关键帧 + 汇总 JSON + mat_q3_noaug.pt + tables/ + figures/ + logs/）
├── tools/OpenFace_2.2.0_win_x64/ # OpenFace 2.2.0（CLNF 路线可用）
├── models/                       # bert-base-uncased、wav2vec2-base-960h
├── reports/                      # ★ CODE_OUTPUTS_MANIFEST（脚本→产物→关键数值的唯一索引，先读这个）
│                                 # TECHNICAL_REPORT（统一技术文档，2026-09-25 更新后的结果）
│                                 # Q2_V2_RESULTS（Q2 扩展实验）｜LITERATURE_BENCHMARK_SURVEY（指标对标）
│                                 # Q1_HANDOFF_GUIDE / Q2_HANDOFF_GUIDE（交接导读）｜CLOUD_GPU_PLAN（租机手册）
└── CODEBUDDY.md                  # 本文件（与 AGENTS.md 是同一文件的硬链接，改一处两处同步）
```

## 4. Q1 交付物（对应赛题要求）

| 赛题要求 | 文件 | 状态 |
|---|---|---|
| 全量结果汇总表（100 样本×3 模态，含样本编号/模态类型/原始有效时长/特征维度/对齐粒度） | `output/q1/q1_summary_100.csv`（300 行） | ✅ |
| 全量原始特征文件（随附件提交，≤50MB） | `output/q1/features/q1_features.pkl`（16.3MB）/ `.npz`（6.5MB，提交版） | ✅ |
| 典型样本验证（文本片段/语音时段/视频帧段/三类特征对应） | `output/q1/figures/alignment_000_Positive.png`、`alignment_008_Negative.png` | ✅ |
| 方案可复现性说明（工具/模型版本、核心参数、运行流程） | `output/q1/README_reproduce.md` | ✅ |
| **最终参赛论文正文（竞赛统一格式）** | 尚未生成（Q1 内容现仅在建模报告 md 中） | ⚠️ 待撰写 |

支撑文件：`manifest.csv`（样本清单+视频元数据）、`q1_summary_wide.csv`、`tables/t3 至 t6_*_status.csv`（处理日志）、`tables/text_encoding_verification.csv`（编码同源性）、`tables/cross_validation.csv`。

## 5. 环境与工具链（2026-09-23 实测）

**本机硬件**：Intel Core Ultra 7 255H（16 核 16 线程）｜内存 31.4 GB｜**无 NVIDIA GPU**（Intel Arc 140T 核显）｜`torch` 2.12.0+**cpu**，`torch.cuda.is_available()=False`｜D 盘可用 247 GB。

| 环节 | 工具（版本） | 获取通道 |
|---|---|---|
| 抽轨/抽帧 | imageio-ffmpeg 0.6.0（内含 ffmpeg 7.1） | pip |
| 语音特征 | openSMILE 2.6.0 eGeMAPSv02 **LLD 25 维** @100Hz + 一阶差分 25 = **50 维** | pip |
| 视觉特征 | OpenFace 2.2.0 `FeatureExtraction`（CLNF 路线，35 维） | GitHub release 直连（断点续传 7.19 MB/s） |
| 文本特征 | transformers 5.9.0 + bert-base-uncased（冻结，768 维） | **魔搭社区镜像** |
| 词级对齐 | wav2vec2-base-960h + **自实现 Viterbi CTC** | 魔搭 + 本项目代码 |

**关键约束**：
- huggingface.co 直连超时，一律走**魔搭社区**；系统代理 `127.0.0.1:7897` 反而更慢，不要走。
- torchaudio 与 torch ABI 冲突 → 已弃用，音频 I/O 用 `soundfile`。
- OpenFace 缺 CEN patch experts，但 **CLNF 路线可跑通**：`FeatureExtraction.exe -mloc model/main_clnf_general.txt -f <mp4> -of <csv> -aus -pose -gaze -2Dfp -q`。
- OpenFace 为 CPU 单线程，脚本已改 **8 进程并行**（100 条 75 秒）。

## 6. 关键数据事实（影响后续设计）

- **附件1 ↔ 附件2 是 MOSEI 不同片段子集**（2026-09-24 严格核验，`code/q1/t9_a2_membership.py`）：id 精确匹配 **18/100**（确凿同源，与文本完全匹配数一致、零歧义）；video_id 级匹配 **75/100**（同一原始视频、片段不同）；25 条 video_id 不在附件2 内。
  **原"loose 94"是假阳性**——附件2 含 `'M'`/`'Hi'` 等超短转写（raw_text 最短 1 字符），子串包含误命中 76 条；已改为 token Jaccard≥0.9 且词数≥3 双阈值判据，`t7` 重跑后 RSA 样本由 n=94 修正为 n=19（rsa_vision 中位 0.040 → **0.143**）。
- **附件2 的 `text`(50,768) 是 token 顺序组织，不是时间轴**；用附件2 自带 `text_bert` 走本管线 BERT，逐位置 **Pearson = 1.0000**（同源确证）。
- **附件3 对齐版只有 `text_bert`(3,50)，无预计算 `text`** → Q2 推理须 `text_bert` + BERT 编码；未对齐版只有 `raw_text`。
- **附件2 的 audio/vision 零值不是 padding**：全零行占 54.7%/57.2%（COVAREP/FACET 在静音段、无脸段的输出）；判缺失不能只看"整行全零"。
- 附件3 共 30 样本、附件4 共 20 样本（均无标签）。
- 附件1 实测时长 2.260 至 29.290 s（中位 6.725），与题面标称 2.648 至 34.567 不一致，以实测为准；fps 有 30/29.97/25/23.98。
- **4 条样本人脸检测失败**（`-NFrJFQijFE$_$1/2`、`-mJ2ud6oKI8$_$1`、`-ri04Z7vwnc$_$0`）——抽帧确认画面中本无人脸（动画/风景镜头）。按题面规则**保留样本**，以 `vision_success=0` 标记，不删除。

## 7. 处理规则

- 附件1 内容不得替换/增补/删除/修改；异常片段可掩码或截断，但**须保留原始样本并在报告说明规则**。
- 全流程仅以赛题 CMU-MOSEI 数据为唯一数据源，不得引入其他情感数据集。
- 提交物**严禁出现参赛单位、队员姓名、队伍编号**；总附件 **≤50MB**。
- Q1 输出：统一 **50 位置** + 逐模态有效长度 + 掩码，组织与附件2 `aligned_50.pkl` 同构。

## 8. 下一步待办

**当前入口（新对话先读这三份）**：`reports/REMAINING_WORK.md`（剩余工作与题面合规表）→
`reports/CODE_OUTPUTS_MANIFEST.md`（脚本/产物/关键数值索引）→ 本文件 §2 进度。

**技术工作已全部完成**（含 2026-09-24 晚补齐的两个题面明文项：Q3 验证集错误归因、附件3/附件4 预测分布展示图）；
**云端实验已全部跑完并回传**（实例已释放）。**剩余 3 件事，按顺序**：

1. **决策 M1（阻塞 D 阶段）**：题面四(二)1 要求提交"模型参数文件"，但全部 `.pt` 合计 **909MB**
   （`bert_text_ft.pt` 418MB + `mat_mm_ft.pt` 423MB 是大头），远超 50MB 上限。**建议**：只交 MAT 融合层小模型
   （各 5.23MB，合计约 20MB）+ 训练脚本/超参/环境说明，两个 BERT 微调权重改以"公开预训练权重 + 脚本可复现训练"论证。
2. **D 阶段**：D1 打包（`code/t25_pack_submission.py` **尚不存在，需新建**）→ D2 身份信息扫描
   （⚠️ 先处理 `reports/CLOUD_GPU_PLAN.md` 内的**租机登录凭据**，绝不能进提交包）→ D3 `6verity` 验收
   → `reports/VERIFY_REPORT.md`；提交文件建议改规范名（`附件3_预测结果.csv` / `附件4_预测与解释结果.csv`）。
3. **论文正文**（最大工作量）：底稿 = `reports/TECHNICAL_REPORT.md`（统一技术文档，含建模思路+全部数值）+
   `Q2_V2_RESULTS.md`（扩展实验）+ `LITERATURE_BENCHMARK_SURVEY.md`（指标对标）；
   论文图用 300dpi PNG（**不再是 PDF**，样式与规范见 `CODE_OUTPUTS_MANIFEST.md` §10）。

**交接包（已全部生成，论文手可直接用）**：Q1 `output/q1/handoff/q1_handoff.zip`、
Q2 `output/q2/handoff/q2_handoff.zip`（1.20MB/117 文件）、**Q3 `output/q3/handoff/q3_handoff.zip`（4.48MB/95 文件）**；
Q1/Q2 的增量更新 `output/handoff_update_20260924.zip`（1.74MB/31 文件，含最新指标与最终提交文件）。
生成脚本 `code/q1/t11_pack_handoff.py` / `q2/t16_pack_handoff.py` / `q3/t6_pack_handoff.py`，
导读 `reports/Q{1,2,3}_HANDOFF_GUIDE.md`。
⚠️ **打包脚本用"手工白名单"会漏新产物**——每次重打后必须做一次"磁盘产物全量 vs 包内"的哈希比对
（2026-09-24 就漏过 7 个 Q2 关键文件，含最终提交文件与最终指标）。

发给队友/提交前三红线：禁出现单位/姓名/队号、正文不写内部脚本名、指标必须标注评价集（valid 728 / 训练 3395）。

1. **撰写参赛论文 docx**：Q1/Q2/Q3 的模型、数值与全部图表素材已齐备，仅缺成稿；
   `output/q1|q2|q3/figures/*.png`（论文图，13 张 + 新增 3 张）。
2. **指标对标结论**（2026-09-24，见 `reports/LITERATURE_BENCHMARK_SURVEY.md` 与 `reports/Q2_V2_RESULTS.md` §4）：
   三档集成已达 Acc-3 65.11 / 加权 F1 64.63 / **MAE 0.5530（反超 MulT 0.5593）/ Corr 0.6972**；
   对比 MulT（Acc-3 67.04 / Corr 0.7331）仍有差距，但赛题训练集仅 3395 条 = 官方 MOSEI(16326) 的 **20.8%**、
   评测集不同，属"偏低但严格不可直接比"。**论文定位建议：主打"受限数据 + 局部缺失鲁棒"，勿主打 SOTA。**
3. **文本塔微调试点已完成**（2026-09-24，本机 CPU 20.1 min，`code/q2/t7_finetune_text.py`）：
   仅文本微调 BERT（109.6M 全参可训）Acc-3 64.70 / 加权F1 63.56 / **MAE 0.5628 / Corr 68.99**，
   对比原三模态冻特征 MAT（0.6484 / 0.6475 / 0.5960 / 0.6465）——**回归指标反超**（Corr +4.3 pp、MAE −0.033），
   分类基本持平；后续 t8 多模态联合微调进一步把 Corr 提到 0.6787±0.0074（相对主干 +3.22 pp，4.35σ 显著）。
4. **（可选）Q3 归因换 t8 主干重跑**：改 `code/q3/t2_attribution.py` 的主干加载为多模态微调主干，
   使 Q2/Q3 主干一致（GPU 上约几分钟）；保持现有冻特征主干亦可，但须在论文中说明主干选择。
5. **（可选）容量档位对比**：把 `config.D_MODEL/N_ENCODER_LAYERS` 由 128/1 提到 256/2 重训，做容量灵敏度；
   或补"模块级消融多种子"（5 组 × 3 种子，本机约 50 min），把"差异落在噪声内"变成确定判断。
6. **（历史留档）云端流程**：如需再上云，按 `reports/CLOUD_GPU_PLAN.md` 步骤 5 至 8；脚本已归档在
   `code/_archive/cloud/`（`cloud_*.sh` + `cloud_ssh.py`）与 `code/_archive/q2/t9_pack_for_cloud.py`
   （取回方法见 `reports/CODE_OUTPUTS_MANIFEST.md` 第 8 节；上传包约 1.1 GB，执行前先确认）。

## 9. 协作约定

- **按阶段交付**：只做用户指定的阶段（如"只做方案 + 只完成 Q1"），不顺带实现后续问题；边界外只登记接口约束，不展开。
- 涉及破坏性操作（删除、覆盖原始数据）前先确认。
- **长任务（训练等）要主动分段汇报**：给具体 ETA（带分钟数/时刻），按里程碑回报；用户看不到后台日志，
  静默会被理解成"卡住了"（2026-09-24 微调试点时用户曾追问"有点久了"）。
- **要不要租 GPU 先用实测速度算端到端**：CPU 端到端 < 1 h 的活直接本机做完、不提租卡；
  只有明显扛不住时才提，并给配置/耗时/费用/上传方式。实测速度参考：Q2 MAT 全量 1 轮 17 至 19 s；
  BERT-base 全参微调（3395 条、seq 50、batch 32）237 至 366 s/轮。
