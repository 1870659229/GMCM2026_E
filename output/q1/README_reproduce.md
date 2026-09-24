# 问题1 特征提取可复现说明

## 1. 运行环境
- Python: 3.13.7
- 关键依赖: numpy 2.4.4, pandas 2.3.3, torch 2.12.0+cpu, transformers 5.9.0, opensmile 2.6.0, librosa 1.0.0, soundfile 0.14.0, imageio-ffmpeg 0.6.0（内含 ffmpeg 7.1）
- 算力: 纯 CPU（Intel Core Ultra 7 255H, 16 核, 32GB 内存），无需 GPU

## 2. 工具与模型版本（题面要求统一标注）
| 环节 | 工具/模型 | 版本 | 获取方式 |
|---|---|---|---|
| 抽轨抽帧 | ffmpeg | 7.1 (imageio-ffmpeg 0.6.0) | pip |
| 文本特征 | bert-base-uncased | transformers 5.9.0，冻结前向 | 魔搭社区镜像 |
| 词级对齐 | wav2vec2-base-960h | CTC 强制对齐（自实现 Viterbi） | 魔搭社区镜像 |
| 语音特征 | openSMILE eGeMAPSv02 | 2.6.0，LLD 25 维 @100Hz + Δ25 | pip |
| 视觉特征 | OpenFace | 2.2.0（CLNF 模型路线） | GitHub release |

## 3. 核心参数
- 统一序列位置数 MAX_POS = 50
- 音频采样率 = 16000 Hz 单声道；LLD 帧率 = 100 Hz
- BERT 输入长度 = 50（truncation=True）
- 统一时间轴：τ_i = (i+0.5)/50 · T_s，T_s = min(音频时长, 视觉覆盖时长)
- Δ 定义：Δx[t] = x[t+1] - x[t]，末帧置 0

## 4. 完整运行流程（单命令顺序执行）
```bash
python code/q1/t1_fetch_models.py     # 下载 bert/wav2vec2（魔搭）
python code/q1/t2_organize.py         # 生成 manifest（100 条 + 视频元数据）
python code/q1/t3_extract_audio.py    # 语音特征（ffmpeg + openSMILE）
python code/q1/t4_extract_vision.py   # 视觉特征（OpenFace，8 进程并行）
python code/q1/t5_extract_text.py     # 文本特征（BERT 冻结前向）
python code/q1/t6_align.py            # CTC 词级对齐 + 50 位置重采样
python code/q1/t7_merge_crossval.py   # 合并特征文件 + 交叉验证
python code/q1/t8_summary.py          # 汇总表 + 对齐图 + 本说明
```

## 5. 本次运行统计
- 样本覆盖: 100/100（零缺失）
- 语音 LLD 帧数范围: 218~2906
- 视觉帧数范围: 67~875
- 统一时长范围: 2.202~29.110 秒
- CTC 对齐成功: 100/100（兜底 0 条）
- 文本编码同源性验证: Pearson 中位 = 1.0000

## 6. 处理规则（题面要求显式记录）
- **极短片段**：有效时长 < 1s 或词元数 < 3 的样本保留原样本，特征照常提取，不足 50 位置零填充，处理日志记录
- **样本完整性**：不增删改任何样本与标签；所有 100 条样本均产出特征，不做丢弃
- **填充规则**：位置 i >= 有效长度 L 时全零填充，且掩码 mask=0（与附件2 aligned_50 零填充规则一致）
- **静音段处理**：无词元覆盖的位置取时间最近词元的 BERT 特征，mask=1（静音信息由语音模态表达）
- **人脸检测失败**：该帧视觉特征按 OpenFace 原始输出保留，success 列如实记录（0 表示检测失败）
- **有效长度**：统一有效长度 L = min(L_txt, L_aud, L_vis)，各模态掩码独立记录
- **对齐失败兜底**：CTC 对齐失败样本按词序均匀线性分配时间区间，并在日志中标记

## 7. 输出文件
| 文件 | 内容 |
|---|---|
| `features/q1_features.pkl` | 主特征文件（三模态统一 50 时间位置 + 掩码 + 标签 + 元信息） |
| `features/q1_features.npz` | 压缩提交版 |
| `manifest.csv` | 100 条样本清单与视频元数据 |
| `q1_summary_100.csv` | 题面要求的全量汇总表（长表） |
| `q1_summary_wide.csv` | 每样本一行的宽表 |
| `tables/t9_a2_membership.csv` | **附件1↔附件2 归属核验**（L1 id 精确 / L2 video_id 级 / L3 文本完全 / L4 文本强相似） |
| `tables/cross_validation.csv` | 时序结构一致性（RSA） |
| `tables/text_encoding_verification.csv` | 文本编码同源性验证 |
| `figures/alignment_*.png` | 典型样本三模态时序对齐图 |

## 8. 特征文件读取方式

**字段对照表**

| 字段 | 形状 | 含义 |
|---|---|---|
| `id` | (100,) list[str] | 样本标识 `video_id$_$clip_id`，顺序与 `label-100.xlsx`、`manifest.csv` 一致 |
| `text` | (100, 50, 768) float32 | bert-base-uncased 最后一层隐状态，按 CTC 词区间分配到 50 个时间位置 |
| `audio` | (100, 50, 50) float32 | eGeMAPSv02 LLD 25 维 + 一阶差分 25 维 |
| `vision` | (100, 50, 35) float32 | 17 AU 强度 + 2 视线 + 3 头姿 + 1 检测位 + 12 几何派生 |
| `text_masks` / `audio_masks` / `vision_masks` | (100, 50) bool | 各模态逐位置有效掩码 |
| `vision_success` | (100, 50) float32 | 逐位置人脸检测成功率（0 表示该时刻画面中无人脸） |
| `position_times` | (100, 50) float32 | 统一时间轴各位置中心时刻 τ_i（秒） |
| `duration_sec` | (100,) float32 | 统一时间轴长度 T_s = min(音频时长, 视觉覆盖时长) |
| `text_lengths` / `audio_lengths` / `vision_lengths` | (100,) int32 | 各模态有效位置数 |
| `regression_labels` | (100,) float32 | 情感强度标注（连续值，范围 [-3, 3]） |
| `classification_labels` | (100,) int64 | 极性标签（0=Negative, 1=Neutral, 2=Positive） |
| `annotations` / `raw_text` | (100,) list[str] | 极性文字标注 / 原始英文转写文本 |
| `meta` | dict | 工具版本、处理规则、形状与统一时间轴对齐规则 |

**读取示例**（两种等价方式：pkl 为主文件含 meta，npz 为压缩提交版）

```python
import pickle
import numpy as np

# 方式一：pickle 主文件（字段最全，含 meta）
with open("features/q1_features.pkl", "rb") as f:
    feats = pickle.load(f)

# 方式二：npz 压缩提交版（allow_pickle 用于读取字符串数组）
with np.load("features/q1_features.npz", allow_pickle=True) as z:
    feats = {k: z[k] for k in z.files}

# 按 id 取单样本
ids = [str(x) for x in feats["id"]]
j = ids.index("video_id$_$clip_id")
text   = feats["text"][j]           # (50, 768) float32
audio  = feats["audio"][j]          # (50, 50)  float32
vision = feats["vision"][j]         # (50, 35)  float32
taus   = feats["position_times"][j]  # (50,) 各位置中心时刻（秒）
ok     = feats["audio_masks"][j]     # (50,) bool 逐位置有效掩码
```

**组织结构约定**：三模态均为 50 个**统一时间位置**，位置 i 的中心时刻为
τ_i = (i + 0.5) / 50 · T_s。同一 i 在三模态中对应同一时刻，可直接按位置索引做跨模态对齐；
`position_times[j]` 提供逐位置的绝对时刻，用于回溯到原始素材。

## 9. 提交包构成与体积（题面要求 ≤50 MB）

| 提交内容 | 体积 |
|---|---|
| `features/q1_features.npz`（压缩主特征，提交版） | 6.48 MB |
| `manifest.csv` + `q1_summary_100.csv` + `q1_summary_wide.csv` + 本说明 | 0.09 MB |
| `tables/`（逐样本状态表、交叉验证与同源性验证） | 0.03 MB |
| `figures/`（典型样本三模态对齐图） | 0.53 MB |
| **提交合计（npz 版）** | **约 7.2 MB** ✓ |
| 若同时附 `features/q1_features.pkl`（未压缩主文件 16.3 MB） | 约 23.5 MB，亦满足 |

> `output/q1/work/`（约 133 MB）为**中间产物，不随附件提交**；如需缩小体积可整目录删除，重新运行 t3~t6 即可重建。

## 10. 已知限制与说明
- **附件归属核验（2026-09-24 严格重做）**：附件1 的 100 条中，**18 条**与附件2 样本的 id 与文本完全一致（确凿同源）、**75 条**与附件2 样本来自同一原始视频但片段不同、**25 条**的 video_id 不在附件2 的 4850 条内。
  逐级判据明细见 `tables/t9_a2_membership.csv`（脚本 `code/q1/t9_a2_membership.py`）。
  初版"子串匹配宽松集 94 条"经复核为**假阳性**（附件2 含 `'M'`、`'Hi'` 等超短转写，子串包含会误命中数十条），已改为 **token Jaccard ≥ 0.9 且两侧词数 ≥ 3** 的双阈值判据并重跑。
- 附件2 的 `text` 为 **token 顺序**组织（非时间轴），故与本文统一时间轴组织不做逐位置比较；改用「同源性验证」证明编码管线一致（结果 Pearson=1.0，n=18）。
- 语音/视觉与附件2 官方特征**工具不同**（eGeMAPS vs COVAREP、OpenFace vs FACET），时序结构相关性弱属预期（RSA 中位：audio −0.034、vision 0.143，n=19），不作为正确性判据。
- 4 条样本画面中无人脸（动画/风景镜头），视觉特征按 OpenFace 原始输出记录、`vision_success`=0，样本与标签均保留不删改。