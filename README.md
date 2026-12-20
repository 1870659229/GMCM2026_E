# GMCM2026_E — 复杂场景下多模态情感预测的数学建模与算法设计

> 2026 中国研究生数学建模竞赛 **E 题** 工作区。
> 数据基础：CMU-MOSEI 英文多模态情感数据集（视频 + 语音 + 文本），三分类（Negative / Neutral / Positive）连续情感强度回归。

本仓库是**代码与文档的主仓库**：只收录「可复现的代码、分析文档、小体积结果表与配图」。
原始赛题数据（3.8 GB）、预训练权重（1.6 GB）、第三方工具（OpenFace，443 MB）均**不入库**，
按第 4 节的说明在本地准备即可（忽略规则见 [`.gitignore`](.gitignore)）。

---

## 1. 三问任务与成果

| 问题 | 任务 | 核心方法 | 主要产物 |
|---|---|---|---|
| **Q1** | 多模态情感特征提取与时序对齐的数学建模 | openSMILE eGeMAPSv02（语音 50 维）+ OpenFace CLNF（视觉 35 维）+ BERT 冻结（文本 768 维）；wav2vec2 CTC Viterbi 词级对齐 | `output/q1/`（汇总表 300 行 + 特征文件 + 典型样本对齐图 + 复现说明） |
| **Q2** | 模态局部缺失下的鲁棒情感预测 | MAT 缺失感知融合主干 + 缺失增强训练 + BERT 文本塔微调 + 多模型集成 | `output/q2/`（度量 JSON + 附件3 预测 + 32 组消融 + 8 张论文图） |
| **Q3** | 可解释性情感预测 | 逐位置遮蔽敏感度（模态级）+ rollout×gradient（时间级）；词级证据映射；留一遮蔽与跨种子稳定性验证 | `output/q3/`（20 条解释卡 30 字段 + 57 张关键帧 + 归因/稳定性 JSON + 配图） |

### 核心指标（验证集 n = 728，均为实测产物，非估计）

| 模型 | Acc | 宏 F1 | 加权 F1 | MAE | Pearson |
|---|---|---|---|---|---|
| Q2 冻特征主干（`main`） | 0.6484 | 0.6254 | 0.6475 | 0.5960 | 0.6465 |
| **Q2 最终推荐集成**（`t14_plus_selfmm`） | **0.6470** | **0.6094**（先验校正 0.6208） | 0.6386 | **0.5523** | **0.6997** |
| Q3 解释主干（`mat_q3_noaug`，无缺失增强） | 0.6374 | 0.6103 | — | 0.6455 | 0.6442 |
| 平凡基线（多数类） | 0.4643 | — | — | 0.7808 | — |

- 来源：`output/q2/t18_super_ensemble_metrics.json`、`output/q3/q3_noaug_metrics.json`（含逐轮训练历史）。
- Q2 最终提交版本对应 `output/q2/t18_final_a3_predictions.csv`（附件3 30 条：正 17 / 中 9 / 负 4）。
- **主要瓶颈在特征层而非融合层**：线性探针 Pearson 为文本 0.547 / 视觉 0.179 / 音频 0.079，
  音视频特征本身几乎不含情感信号——这是 8 类结构/正则改进全部无效的根本原因（见 `reports/Q2_V2_RESULTS.md`）。

---

## 2. 目录结构

```text
GMCM2026_E/
├── code/                          # 全部脚本（在册 46 个，10038 行）
│   ├── academic_style.py          # 论文插图统一样式模块（版心反推尺寸 + 导出前自检）
│   ├── t26_pred_distribution_figure.py
│   ├── q1/  (12)                  # 特征提取 / 对齐 / 汇总 / 交付自检 / 打包
│   ├── q2/  (21)                  # 数据接口 / 缺失注入 / MAT / 训练 / 消融 / 集成 / 归因 / 配图
│   ├── q3/  (9)                   # 对照主干 / 归因 / 解释卡 / 扰动验证 / 词级证据 / 稳定性 / 配图
│   └── _archive/ (25)             # 过程脚本与负面结论实验（⚠️ 取回须放回原目录，依赖同级 config.py）
├── output/                        # 结果产物（q1 / q2 / q3，按问分目录）
├── reports/                       # 全部分析与交接文档（见第 5 节索引）
├── 题面/                           # 赛题原文与题图
├── E题/                           # ⛔ 原始数据（不入库）
├── models/                        # ⛔ 预训练权重 bert-base-uncased / wav2vec2-base-960h（不入库）
├── tools/                         # ⛔ OpenFace 2.2.0（不入库）
├── CODEBUDDY.md (= AGENTS.md)     # 项目级上下文记忆：进度、目录、环境约束、关键数据事实
└── .gitignore
```

**先读哪个**：`reports/CODE_OUTPUTS_MANIFEST.md` 是**脚本 → 运行方式 → 产物 → 关键数值的唯一索引**，
配合 `reports/REMAINING_WORK.md`（题面逐条合规表 + 剩余工作）即可在不开代码的情况下掌握全貌。

---

## 3. 环境

| 项 | 本机（CPU 路线） | 云端（GPU 路线，可选） |
|---|---|---|
| Python | 3.13 | 3.11.14 |
| 关键依赖 | torch 2.12.0+**cpu**、transformers 5.9.0、openSMILE 2.6.0、imageio-ffmpeg 0.6.0、soundfile | torch 2.9.1+cu128、transformers 5.9.0 |
| 硬件 | 16 核 CPU / 31 GB 内存 / 无 NVIDIA GPU | RTX 3090 24 GB |

- **实测版本回执**（论文「方案可复现性说明」用）：`reports/CLOUD_ENV_VERSIONS.md`。
- 本机即可跑通全部主线：Q2 训练 + 32 组消融 + 附件3 推理约 **382 s**；
  Q3 主干训练单种子约 **4.5 min**（多种子本机并行即可）。
- `torchaudio` 与 torch ABI 冲突，音频 I/O 一律用 `soundfile`。
- 权重下载：直连 huggingface.co 超时，**一律走魔搭社区（ModelScope）镜像**。

---

## 4. 快速开始

### 4.1 准备数据与模型（不入库，需手动放置）

```
E题/E题数据/                                     # 附件1 至 4 原始数据（赛题方提供）
models/bert-base-uncased/                        # 文本编码器
models/wav2vec2-base-960h/                       # 词级对齐用（Q1）
tools/OpenFace_2.2.0_win_x64/                    # 视觉特征提取（Q1）
```

模型可用仓库自带脚本从魔搭拉取：

```bash
python code/q1/t1_fetch_models.py
```

**权重备份**：`output/q2`、`output/q3` 下被 `.gitignore` 排除的 18 个微调权重（`.pt`，约 925 MiB）已托管到私有 HuggingFace 仓库 [`Shiguo2026/GMCM2026_E-weights`](https://huggingface.co/Shiguo2026/GMCM2026_E-weights)，含文本塔微调权重 `output/q2/bert_text_ft.pt`（约 418 MiB）与融合模型微调权重 `output/q2/cloud/final/q2/mat_mm_ft.pt`（约 423 MiB）。仓库目录结构与本项目一致，逐文件大小与 sha256 见该仓库 `README.md`。

### 4.2 路径配置

脚本默认根目录为 `d:/py_project/GMCM2026_E`，换机器时用环境变量覆盖（无需改代码）：

```bash
export GMCM_ROOT=/your/path/GMCM2026_E      # 其余路径默认由 GMCM_ROOT 派生
# 可单独覆盖：GMCM_DATA_DIR / GMCM_A2 / GMCM_A3 / GMCM_A4 / GMCM_BERT / GMCM_OUT / GMCM_OUT3
```

### 4.3 运行主线

| 目标 | 命令 |
|---|---|
| Q1 特征提取与对齐（全流程） | `python code/q1/t2_organize.py` → `t3_extract_audio` → `t4_extract_vision` → `t5_extract_text` → `t6_align` → `t7_merge_crossval` → `t8_summary` |
| Q2 全量训练 + 32 组消融 + 附件3 推理 | `python code/q2/t5_full.py` |
| Q2 最终集成（生成提交版本预测） | `python code/q2/t18_super_ensemble.py` |
| Q3 主干训练 + 归因 + 解释卡 | `python code/q3/t1_noaug_trunk.py` → `t2_attribution.py` → `t3_explain_a4.py` → `t4_perturbation.py` |
| 重绘论文全部插图 | `q2/t4_figures.py` → `q2/t23_degradation_law.py` → `q2/t24_error_attribution.py` → `q2/t25_confusion_figure.py` → `q3/t5_figures.py` → `q1/t8_summary.py`（均为 300 dpi PNG） |

> 每个脚本的运行方式、依赖与产出文件，逐条列在 `reports/CODE_OUTPUTS_MANIFEST.md` §复现清单。

### 4.4 打包与交付

```bash
python code/q1/t11_pack_handoff.py --dry-run    # Q1 交接包（可加 --with-features）
python code/q2/t16_pack_handoff.py --dry-run    # Q2 交接包
python code/q3/t6_pack_handoff.py --dry-run     # Q3 交接包（可加 --with-models）
```

---

## 5. 文档索引（`reports/`）

| 文档 | 用途 |
|---|---|
| **`CODE_OUTPUTS_MANIFEST.md`** | ★ 唯一索引：脚本 → 运行方式 → 产物 → 关键数值反查 → 一键复现 → 归档清单 |
| **`REMAINING_WORK.md`** | ★ 题面逐条合规表 + 剩余工作清单（含待决事项与风险） |
| **`TECHNICAL_REPORT.md`** | ★ 统一技术文档：完整问题分析 + 建模求解思路 + 关键实测结果（2026-09-25 更新后的结果） |
| `Q2_V2_RESULTS.md` | Q2 扩展实验：有效手段与被多种子否定的负面结论 |
| `Q2_PLAN_V2.md` / `Q2_T17_RESULTS.md` | Q2 v2 实验计划与变体种子结果 |
| `LITERATURE_BENCHMARK_SURVEY.md` | 与 MulT 等文献的指标对标与差距归因 |
| `Q1_HANDOFF_GUIDE.md` / `Q2_HANDOFF_GUIDE.md` / `Q3_HANDOFF_GUIDE.md` | 三问交接导读（写论文直接看这三份） |
| `HANDOFF_UPDATE_20260924.md` | 交接包增量说明（哪些要删、哪些不用重发） |
| `CODE_REVIEW_Q2Q3.md` | Q2/Q3 代码审查记录 |
| `CLOUD_ENV_VERSIONS.md` | 云端实测环境版本回执 |
| `CLOUD_GPU_PLAN.md` | 云端 GPU 租用与跑批手册（内部运维用，**不进提交包**） |

---

## 6. 复现与数值说明注意事项

1. **数据版本唯一**：全程使用附件2 的 `aligned_50` 版本，`unaligned_50` 未被任何脚本引用（题面硬性要求）。
2. **语音特征两套定义并存**：Q1 基于附件1 原始视频自建 **50 维**（openSMILE eGeMAPSv02 LLD 25 + Δ25）；
   附件2 官方语音为 **74 维**（COVAREP）。两套服务于不同问题，论文中须分别说明。
3. **Q3 主干与 Q2 最终集成不是同一模型**：Q3 使用**不做缺失增强**的主干（`mat_q3_noaug`），
   理由是解释结果不含「对零输入的鲁棒性伪迹」，且切换主干无指标收益（已 3 种子验证）。
4. **方法论纪律**：728 条验证集上 1 至 2 pp 的差异基本是噪声（种子间 Corr 标准差约 0.9 至 1.2 pp）。
   本项目两次出现单种子结论被多种子推翻，**判赢门槛为 Δ ≥ 1.5× 参照组种子标准差**。
5. **附件3 预测有两套，勿混**：冻特征主干模型为正 13 / 中 12 / 负 5（`output/q2/q2_predictions.csv`）；
   **最终推荐方案为正 17 / 中 9 / 负 4**（`output/q2/t18_final_a3_predictions.csv`）。
6. **类别分布更正**：实测训练集 Neg 967 / Neu 758 / Pos 1670，验证集 Neg 206。
   早期文档中「Negative 仅 18/728」的说法**是错的**，引用时须更正为 206/728。

---

## 7. 仓库约定

- 分支：`main`；提交信息遵循 `<type>(<scope>): <中文简述>`（见项目规则）。
- **严禁提交**：真实个人身份信息、云服务器登录凭据、原始赛题数据、预训练权重、第三方工具目录。
- 打包类产物（`*.zip` / `*.tar.gz`）与模型权重（`*.pt` / `*.pkl`）已在 `.gitignore` 中排除，
  如需纳入版本管理请用 `git add -f <file>` 显式指定。
- `.workbuddy/`（本地工作记忆）默认不入库；如希望团队共享可 `git add -f .workbuddy/memory/`。
