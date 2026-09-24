# 建模报告 —— 2026 研究生数模 E 题（问题1 阶段）

> **本阶段范围（用户确认 2026-09-23）**：仅完成 **问题1** 的建模方案与全部实现交付物。
> 问题2、问题3 不在本阶段范围内，§6 仅保留一行接口说明，不展开建模。

> **修订记录（2026-09-23 实测校核）**：本报告初稿中三处假设经实测证伪/修正，已在 §5.0 汇总实测结论，并就地修订 §5.2（语音维度）、§5.5（交叉验证途径）、§5.6（算力）、§5.8（环境与降级预案）。

## 1. 总体建模框架

本赛题共 3 个子问题：Q1 特征提取与时序对齐（附件1，100 条原始视频）、Q2 缺失鲁棒预测（附件2 训练 + 附件3 推理）、Q3 可解释预测（附件2 训练 + 附件4 推理）。三者递进：Q1 是数据基础，Q2/Q3 在附件2 预计算特征上建模。

```text
题面 -> Q1: 附件1原始视频 -> 音视频分离 -> 三模态特征提取(MMSA-FET工具链)
     -> 词级CTC对齐 -> 统一50位置重采样 -> 自生成特征文件(pkl, 与附件2同构)
     -> 交叉验证(与附件2官方特征比对) -> 汇总表+典型样本验证+复现文档
```

## 2. 数据理解（实测）

### 附件1（Q1 输入）
- 37 个 `video_id` 子文件夹 × 100 个 `clip_id.mp4`，时长 2.648~34.567 秒
- `label-100.xlsx`：`video_id, clip_id, text, label∈[-3,3], annotation`
- 硬约束：不得增删改样本及标签；极短/异常片段仅可掩码或截断并保留原件，报告中说明规则

### 附件2（Q2/Q3 训练数据，兼作 Q1 交叉验证参照）
- `aligned_50.pkl`（0.99GB）/ `unaligned_50.pkl`（2.9GB），train/valid/test 共 4850 条（train=3395）
- 字段：`id("video_id$_$clip_id"), raw_text, text(N,50,768), text_bert(N,3,50), audio(N,50,74), vision(N,50,35), regression_labels, classification_labels, annotations`；未对齐版另有 `audio_lengths/vision_lengths`
- 对齐版三模态均按 50 个相互对应的序列位置组织，有效位置外按规则填充（零填充）

### Q1 与附件2 的关系（关键定位）
Q1 的自生成特征**不要求维度与附件2 一致**，但**存储格式与组织方式与附件2 同构**可带来三重收益：
1. 论文可展示"自主管线输出 ↔ 官方标准特征"的交叉验证，直接证明管线正确性；
2. 若 100 条样本的 id 在附件2 的 4850 条中存在（代码阶段实测确认），可逐样本比对；
3. 为 Q2 的训练/推理接口统一铺路。

## 3. 假设敏感性预检

### 模糊表述及解释

**歧义1：Q1 特征维度是否必须等于附件2 的 74/35/768？**
- 解释A：必须一致，否则无法与附件2 衔接。
- 解释B：不要求一致，题面仅要求"特征的定义与提取方法明确、可核验、可复现"，且明示"参赛队可使用开源工具或预训练模型完成特征提取基础处理"；74 维是附件2 原始提取流程（COVAREP）的历史产物，题面自己都说"不对其每一维的具体物理含义作额外假定"。
- **采信解释B**。理由：题面第四条(2)要求的汇总表字段是"样本编号、模态类型、原始有效时长、特征维度、对齐粒度"——若维度必须固定就无需列"特征维度"字段。风险对冲：自生成特征在**序列组织**上与 aligned_50 同构（50 位置、零填充、有效长度记录），维度自由。

**歧义2："时序对齐"的目标是什么粒度？**
- 解释A：只需给出各模态独立时间戳。
- 解释B：需对齐到统一时间轴（题面图1 示意：三模态共享绝对时间轴）。
- 解释C：还需进一步重采样到统一序列位置（与附件2 aligned 的 50 位置组织一致）。
- **采信 B+C 两级**。理由：题面要求"序列位置、有效长度、填充规则及其与原始素材的对应记录"——"序列位置"即统一位置的编号，只有 C 才有"填充规则"问题。Q2 附件3 对齐版缺失就发生在统一位置序列上，Q1 产出同构特征才能自洽地演示缺失注入。

**歧义3：使用 BERT/wav2vec2 等预训练模型是否违反"数据来源唯一"约束？**
- 题面补充说明第1条已明确：允许开源特征提取工具、预训练模型与开源算法框架，须标注名称/版本/参数；禁止的是引入其他**情感数据集**参与训练、微调、参数优化、阈值选择或结果统计。
- 结论：冻结前向（inference only）合法；不得在 MOSEI 以外的情感数据上微调 BERT。Q1 文本特征 = 冻结 BERT 前向，合规。

**歧义4：极短/异常片段如何处理？**
- 规则预案：词元数 < 3 或有效时长 < 1s 的片段 → 保留原样本、特征照常提取（不足 50 位置则零填充），处理日志记录。不做删除。

### 快速验算与递进性检查
- 100 条样本时长中位数约 7s（2.6~34.6s），30fps 视频 → 每样本 79~1037 帧；44.1kHz 音频 → 采样点 11.7万~152万。若对齐到 50 位置，最长样本每位置约 0.69s，最短约 0.05s/位置——短样本位置重复率高，需记录有效位置数。
- 递进性：Q1 若产出与 aligned_50 同构的文件，Q2 的缺失注入代码可直接在自生成特征上演示，论文叙事连贯。

### 绘制的图像和对比表格
1. 处理流程图（技术路线图，drawio 阶段产出）
2. 典型样本时序对齐图（复刻题面图1 风格：三模态时间轴 + 词元区间 + 关键帧）
3. 自生成特征 vs 附件2 官方特征逐样本相关系数表/散点图（若 id 交集成立）
4. 100 条样本全量汇总表（题面硬性要求）

## 4. 符号说明

| 符号 | 含义 |
|---|---|
| $s = (v, c)$ | 样本，由 video_id 与 clip_id 唯一确定 |
| $T_s$ | 样本有效时长（秒） |
| $x^{txt}_i, x^{aud}_i, x^{vis}_i$ | 第 $i$ 个位置的文本/语音/视觉特征向量 |
| $L_s$ | 样本有效序列位置数（$L_s \le 50$） |
| $w_k, [t^{start}_k, t^{end}_k]$ | 第 $k$ 个词元及其发音时间区间 |
| $M^{aud}_i, M^{vis}_i, M^{txt}_i \in \{0,1\}$ | 位置 $i$ 各模态有效掩码（1=有效，0=填充） |

## 5. 问题1 模型：三模态特征提取与时序对齐

### 5.0 实测校核结论（2026-09-23，探测脚本 `code/probe_feasibility*.py`）

**A. 数据事实（附件1）**
- 100 个 `clip_id.mp4` ↔ `label-100.xlsx` 100 行**完全一一对应**（零缺失、零多余）；37 个 `video_id`；文件大小 0.19~5.02 MB（均值 1.04 MB）
- `label` 实测范围 `[-2.000, 2.667]`；`annotation` 分布 Positive 57 / Neutral 25 / Negative 18
- 标称"所有视频时长 2.648~34.567 秒"——待 T3 抽帧时逐样本实测并记入汇总表

**B. 附件1 与附件2 的归属关系（2026-09-24 严格核验修正）**

按判据由强到弱逐级核验（脚本 `code/q1/t9_a2_membership.py`，明细 `output/q1/tables/t9_a2_membership.csv`）：

| 判据 | 命中 | 含义 |
|---|---|---|
| L1 样本 id 精确匹配 | **18/100** | `video_id$_$clip_id` 与附件2 完全相等，**确凿同源** |
| L2 video_id 级匹配 | **75/100** | 同一原始视频，但 clip 编号/片段不同 |
| L3 文本完全匹配 | **18/100**（歧义 0） | 与 L1 完全吻合，互相印证 |
| L4 文本强相似（Jaccard≥0.9） | **19/100** | 仅比 L3 多 1 条 |

- `video_id$_$clip_id` 精确交集 **18/100**，与文本完全匹配数**完全一致且零歧义**，可确证这 18 条为**同一片段**
- **L2 = 75/100**：75 条附件1 样本与附件2 中的样本来自**同一原始视频**，但片段不同（例：`-3g5yACwYnA` 附件1 有 clips {2,3,9,13}、附件2 仅 {4}）
- **25/100**：其 video_id 在附件2 的 4850 条中完全不存在
- **口径修正**：初版曾用"子串包含"判据得到"宽松集 94 条"，经复核为**假阳性**——附件2 中存在 `'M'`、`'Hi'` 等超短转写（raw_text 最短仅 1 字符），子串包含会把数十条互不相关的样本匹配到同一条（实测原 94 条中 **76 条**属此类）。已改为 **token Jaccard ≥ 0.9 且两侧词数 ≥ 3** 的双阈值判据，`code/q1/t7_merge_crossval.py` 同步修正并重跑
- **结论**：附件1 与附件2 是 MOSEI 的**不同片段子集**，可确证同源者仅 18 条；Q1 自生成特征不用于 Q2/Q3 训练，交叉验证以 $S_{strict}$（18 条）为主

**C. 工具链实测（关键修正）**
| 项 | 初稿 | 实测 | 处置 |
|---|---|---|---|
| openSMILE eGeMAPSv02 LLD 维度 | 88 | **25**（88 是 Functionals 口径，句级无时序） | 主方案改为 25 维 LLD + 25 维 Δ = **50 维**，见 §5.2 |
| 算力 | "Q1 无需 GPU，GPU 留给 Q2/Q3（4090）" | 本机 **无 NVIDIA GPU**（Intel Arc 140T 核显，16 GB 共享）；torch 2.12.0+**cpu**，`torch.cuda.is_available()=False`；CPU 16 核、内存 31.4 GB、D 盘余 247 GB | Q1 全 CPU 路线不变（成立）；§5.6 的"租 4090"结论删除 |
| ffmpeg | 需系统安装 | `imageio-ffmpeg` 0.6.0 自带 **ffmpeg 7.1** 二进制（pip 可得，支持 `pcm_s16le`/`mjpeg`） | 直接采用，不依赖系统 PATH |
| torchaudio | 降级预案依赖 | 2.9.1 与 torch 2.12.0 **ABI 冲突**（`libtorchaudio.pyd` 加载失败） | **弃用**；音频读取改 `soundfile`，CTC 对齐改 `transformers` + `ctc_segmentation` 纯 Python 实现 |
| 预训练模型下载 | 未指定 | huggingface.co **直连超时**；`hf-mirror.com` 可达（HTTP 200）；**魔搭社区（ModelScope）** 有 `google-bert/bert-base-uncased`、`AI-ModelScope/wav2vec2-base-960h` 官方镜像，本机 `modelscope` 库已装 | 统一走魔搭下载，见 §5.6 |
| OpenFace 2.2.0 下载 | 未指定 | release tag `OpenFace_2.2.0`，资产名 **`OpenFace_2.2.0_win_x64.zip`（129.8 MB）**；GitHub 直连 ~64 KB/s，代理 `ghfast.top` 实测 ~497 KB/s | 走 `ghfast.top` 代理下载（约 4~5 分钟） |

**D. openSMILE 各特征集 LLD 实际维度（备查）**：eGeMAPSv01b=23、eGeMAPSv02=25、emobase=26、IS10=38、IS11=59、IS12=64、**ComParE_2016=65**、IS13=65。（附件2 官方 74 维来自 COVAREP，MATLAB 停更；65 维的 ComParE_2016 是最接近的 LLD 备选）

### 5.1 总体管线

```text
clip_id.mp4
 ├─ ffmpeg 抽轨 → wav (16kHz mono)  ──→ [音频特征] ─┐
 ├─ ffmpeg 抽帧 → 帧序列 ──────────→ [视觉特征] ─┤→ 词级CTC对齐 → 统一50位置重采样 → 掩码与长度记录 → pkl
 └─ label-100.xlsx 的 text ────────→ [文本特征] ─┘
```

工具链：**手工管线（主方案，组件级可控可复现）**，MMSA-FET 降为"可选一键对照路径"。

| 环节 | 选定工具/版本 | 获取途径（实测可达） |
|---|---|---|
| 抽轨/抽帧 | imageio-ffmpeg **0.6.0**（内含 ffmpeg 7.1 二进制） | pip ✓ |
| 语音特征 | openSMILE **2.6.0**，eGeMAPSv02 LLD @100Hz | pip ✓ |
| 视觉特征 | OpenFace **2.2.0** `FeatureExtraction`（AU + gaze + pose + landmark） | GitHub release + `ghfast.top` 代理 ✓ |
| 文本特征 | transformers **5.9.0** + bert-base-uncased（冻结） | 魔搭社区 ✓ |
| 词级对齐 | transformers Wav2Vec2 **wav2vec2-base-960h** + `ctc_segmentation` | 魔搭社区 + pip ✓ |

**为何以手工管线为主方案（实测依据）**：
- MMSA-FET 的模型/二进制依赖 `python -m MSA_FET install` 从 **Google Drive** 拉取；本机实测 huggingface.co 直连即超时（§5.0-C），Google Drive 更不可达，安装链路不可控
- 手工管线的**每个组件都独立可获取、版本可锁定、参数可显式记录**，恰好对上题面"标注所用工具与模型的版本、核心参数及完整运行流程"的硬性要求
- 与 MMSA-FET 功能等价：同样的 openSMILE/OpenFace/BERT/wav2vec-CTC 组合，仅损失"一条命令跑完"的封装（由本项目脚本封装弥补）
- TalkNet 活跃说话人检测（应对 MOSEI 多人视频）在附件1 上的必要性将在 T3 抽帧阶段实测确认；若确需，再单独接入

### 5.2 各模态特征定义与提取

**选型总则（依据赛题原文裁决，2026-09-23 定案）**：Q1 评分点为"覆盖完整性、时序组织的可核验性、方法的合理性与可复现性"（题面第四节(一)2），题面定位为"开源工具或预训练模型完成特征提取**基础处理**"，且要求"各模态情感特征的**定义**"明确——故取**同构可验证路线**（每维特征有标准命名/物理语义，与附件2 官方管线学理同源，可交叉验证），否决深度编码器路线（WavLM/CLIP 无逐维定义，损害可核验性，且 4-5 天预算不支持双轨）。备选池检索截至当前定案（用户确认不再扩搜 SOTA）。

**文本模态（768 维）**
- 工具：`bert-base-uncased`（transformers，冻结）
- 输入：label-100.xlsx 的 `text` 列（题面给定的转写文本，不自行 ASR，保证与标签对应关系）
- 输出：逐词元 last hidden state（768 维）→ 对齐后按位置聚合
- 版本记录：transformers==4.x（代码阶段固定），max_length=50

**微调决策：Q1 冻结 BERT，不微调**。依据（真实资源实证）：
1. 定位：Q1 是数据基础环节，微调需标签监督，会把特征"定制"向下游情感任务，破坏 Q1/Q2 分工与交叉验证的独立性
2. 数据量：附件1 仅 100 条样本，BERT-base 110M 参数微调必严重过拟合
3. 文献：CMU-MOSEI 上冻结 BERT + 轻量融合（DAF, arXiv:2509.22729）无需微调即超静态融合基线；冻结+adapter（AMB, arXiv:2212.00678）可匹敌甚至超过全量微调，且**对输入噪声更鲁棒**——模态缺失（Q2 场景）本质即输入噪声，冻结编码器是更稳的选择
4. 合规：冻结前向属"预训练模型基础处理"，题面明确允许；微调若引入外部情感数据才违规（在附件2 上微调本身合规，但属 Q2/Q3 的决策，见 §6）

**语音模态（主方案 50 维 = eGeMAPSv02 LLD 25 + 一阶差分 25，@100Hz）**
- 维度口径修正（实测，2026-09-23）：**`opensmile` 2.6.0 的 `eGeMAPSv02` + `LowLevelDescriptors` 实际输出 25 维**；初稿中的"88 维"是 `Functionals` 口径（句级统计量，**无时序**，与本问题时序对齐要求冲突）。`eGeMAPSv02` 亦不支持官方 `LowLevelDescriptors_Deltas` 层，故 Δ 由本文自行定义（见下方公式），公式显式写出以保证可复现。
- 选型评估（附件2 官方 74 维来自 COVAREP，MATLAB 工具箱，ICASSP 2014，官方至今未出 Python 版、停更——直接复用官方维度工程不可行，选学理最接近的替代）：
  - **openSMILE eGeMAPSv02 LLD（主方案）**：Eyben 等提出的情感计算声学标准（GeMAPS，IEEE TAFFC 2016），与 COVAREP 同属"韵律+声质+谱形状+共振峰"派；pip 可装、参数固定、逐维有标准命名
  - Librosa 自定义（辅助）：MFCC+差分+RMS/ZCR+谱特征，灵活但每维需自定义，可解释叙事弱于 eGeMAPS 的标准命名
  - Wav2vec2（不用）：深度表示脱离附件2 声学特征体系，且关键证据需物理可解释的声学时段
- **25 维 LLD 精确分组构成**（列名由 `opensmile` 直接导出，非人工命名）：

| 特征组 | 维数 | 精确列名 | 情感学理 |
|---|---|---|---|
| 响度能量 | 1 | Loudness_sma3 | 激活度、强度 |
| 谱平衡/谱形状 | 5 | alphaRatio_sma3, hammarbergIndex_sma3, slope0-500_sma3, slope500-1500_sma3, spectralFlux_sma3 | 谱倾斜与谱变化率 |
| 倒谱 | 4 | mfcc1_sma3 ~ mfcc4_sma3 | 音色/声道形状 |
| 韵律 | 1 | F0semitoneFrom27.5Hz_sma3nz | 音高（半音，27.5 Hz 基准） |
| 嗓音质量 | 3 | jitterLocal_sma3nz, shimmerLocaldB_sma3nz, HNRdBACF_sma3nz | 频率/幅度微扰、谐噪比 |
| 谱平衡辅助 | 2 | logRelF0-H1-H2_sma3nz, logRelF0-H1-A3_sma3nz | 发声类型（气声/紧喉） |
| 共振峰 | 9 | F1/F2/F3 各自的 frequency, bandwidth, amplitudeLogRelF0 | 元音空间、发音清晰度 |

  合计 1+5+4+1+3+2+9 = **25 维** ✓（其中带 `nz` 后缀者仅在 voiced 帧有定义，unvoiced 帧由 openSMILE 置 0，天然产生稀疏零——与附件2 官方 74 维的零值特性同源，见 §5.0-A）

- **Δ 补充（+25 维，合计 50 维）**：帧率 100 Hz（`sma3` = 10 ms 帧移），定义
  $$\Delta x[t] = x[t+1] - x[t],\quad t = 1,\dots,T-1,\qquad \Delta x[T] = 0$$
  即相邻帧一阶前向差分（最末帧置 0 以保持长度）。补充韵律变化率信息，使急缓交替的语音情绪（激动/平缓）可被表征。
- 对照方案（§7 敏感性分析用）：**ComParE_2016 LLD（65 维）**——维度最接近官方 74 维的 LLD 备选（实测维度见 §5.0-D），用于检验"声学特征集选择"对交叉验证相关性的影响
- 采样与工具参数：音频统一重采样至 **16 kHz 单声道**（`soundfile` 读取 + `librosa.resample`），`opensmile.Smile(feature_set=eGeMAPSv02, feature_level=LowLevelDescriptors)`，帧率 100 Hz

**视觉模态（精确 35 维设计，与官方 35 维同数）**
- 选型评估（附件2 官方 35 维来自 FACET/iMotions 商业软件，不可用）：
  - **OpenFace 2.2（主方案）**：与 FACET 同属 FACS/AU 体系，是 MOSEI 系论文的学术标配；输出 AU 强度+gaze+头姿，每维有 FACS 物理语义（Q3 关键证据定位到"AU12 嘴角上扬"这类可叙述证据）
  - MediaPipe holistic（降级备选）：landmark 派生，需自设计特征
  - LibreFace（USC 2023，备选）：深度 AU 模型，比 OpenFace 2.0 快 2 倍且 PCC 高 7%，但学术引用少、竞赛叙事风险高
- **35 维精确清单**（OpenFace `FeatureExtraction` 输出列直接映射）：

| 组 | 维数 | OpenFace 列名 | 说明 |
|---|---|---|---|
| AU 强度 | 17 | AU01_r, AU02_r, AU04_r, AU05_r, AU06_r, AU07_r, AU09_r, AU10_r, AU12_r, AU14_r, AU15_r, AU17_r, AU20_r, AU23_r, AU25_r, AU26_r, AU45_r | FACS 动作单元强度，核心表情通道 |
| 视线 | 2 | gaze_angle_x, gaze_angle_y | 弧度注视方向 |
| 头姿 | 3 | pose_Rx, pose_Ry, pose_Rz | 三轴头转 |
| 检测置信 | 1 | success | 帧级人脸检测成功位（缺失时置 0，天然兼容 Q2 缺失叙事） |
| 几何派生 | 12 | 由 68 个 2D landmark 派生：左右眼开度 2、眉高（左/右内中外 6 归一化）、嘴角-嘴角距 1、上下唇距 1、嘴宽 1、面部长宽比 1（均除以瞳距归一化，消除尺度与距离影响） | 补充 AU 之外的表情几何量 |

- 多脸处理：TalkNet ASD 选活跃说话人面部（MOSEI 场景必需，避免特征提取到非说话人）
- 帧率：视频原始 fps（对齐阶段插值到统一位置）

### 5.3 时序对齐数学模型（两级对齐）

**第一级：词级时间戳锚定（Wav2vec CTC 强制对齐）**

对音频 $a(t)$ 与转写词序列 $\{w_k\}_{k=1}^{K}$，CTC 对齐器给出每个词的发音区间 $[t^{start}_k, t^{end}_k]$（题面图1 的绿色词元区间即此产物）。

**第二级：统一 50 位置重采样**

定义统一时间轴 $\tau_i = \frac{i+0.5}{50} \cdot T_s,\ i=0,\dots,49$（等分有效时长，位置中心采样）。

- 文本位置 $i$ 的特征：落入 $\tau_i$ 的词元的 BERT 特征；无词元则取最近词元（或零填充并置 $M^{txt}_i=0$）
- 语音/视觉位置 $i$ 的特征：对 100Hz/视频帧率序列在 $\tau_i$ 处**线性插值**
  $$x^{aud}_i = (1-\lambda)\, x^{aud}(\lfloor \tau_i' \rfloor) + \lambda\, x^{aud}(\lceil \tau_i' \rceil),\quad \lambda = \tau_i' - \lfloor \tau_i' \rfloor$$
  其中 $\tau_i'$ 为 $\tau_i$ 映射到该模态自身帧序号
- 有效长度：按各模态帧覆盖计算（判定 τ_i 是否落在该模态实际覆盖区间内），$L_s = \min(L^{txt}, L^{aud}, L^{vis})$。**实测 100 条样本 $L_s$ 均为 50**：因 $T_s$ 取音频与视觉覆盖时长的较小者，故全部位置中心点均被覆盖
- 填充规则：$i \ge L_s$ 的位置全零填充且掩码置 0
- **重要澄清（实测）**：附件2 的 audio/vision "有效位置数"（均值约 22）**并非零填充所致**，而是 COVAREP/FACET 在静音段、无脸段输出的零值（附件2 全零行占比 54.7% / 57.2%，位置 49 为 100% 样本全零）。本文的零值语义与之同源（eGeMAPS 的 `nz` 特征在 unvoiced 帧由 openSMILE 置 0），故不人为引入填充零
- 视觉无脸区间单独用 `vision_success`（逐位置人脸检测率）标记，不并入掩码，以保留"画面真实存在但无人脸"与"序列越界"两种语义的区别

**边界规则表**（全部情况显式定义，保证 100 样本零人工干预）：

| 边界情况 | 规则 | 依据 |
|---|---|---|
| 词元（wordpiece）数 > 50 | `max_length=50, truncation=True` 截断（与附件2 `text_bert` 的 3×50 组织一致） | 附件2 所有样本统一 50 位置 |
| 词元数 < 50 | 有效位置为 wordpiece 实数，其余零填充 + mask=0 | 附件2 零填充规则 |
| 位置 $\tau_i$ 落在静音段（无词覆盖） | 文本特征取**时间最近的词**（保持语义连续性），mask=1；静音信息由语音模态表达 | 图1 样本尾部"静音 无词元"段处理 |
| 视频某帧人脸检测失败（success=0） | 该帧视觉特征保留 OpenFace 原始输出（数值为 0 或 NaN→置 0），success 列如实记录 | 题面"极短、无效或异常片段采取掩码，保留原始样本" |
| 音视频有效时长略短于 $T_s$（首尾静默） | 有效长度按**非零特征帧覆盖区间**计算，不假设 $T_s$ 全覆盖 | 附件2 "有效位置数可能小于最大长度" |
| 三模态覆盖终点不一致 | 统一 $L_s = \min(L^{txt}, L^{aud}, L^{vis})$，各模态 mask 独立记录 | 兼容 aligned 组织 + 保留各模态真实长度供校验 |

**T4 核心伪代码**（可直接交给代码阶段实现）：

```python
def align_resample(sample, MAX_POS=50):
    T = sample.duration
    taus = (np.arange(MAX_POS) + 0.5) * T / MAX_POS      # 统一采样时刻
    # --- 文本 ---
    wordpiece_feats = bert_forward(sample.text, max_length=MAX_POS)  # (K<=50, 768)
    word_times = ctc_align(sample.audio, sample.text)   # 每词 (start, end)
    # wordpiece → 词级映射后，将 wordpiece 特征按词区间聚合到词（取均值）
    text_pos = np.zeros((MAX_POS, 768)); text_mask = np.zeros(MAX_POS, bool)
    for i, tau in enumerate(taus):
        k = find_word_covering(tau, word_times)          # 无则取最近词
        if k is not None:
            text_pos[i] = word_feat[k]; text_mask[i] = True
    L_txt = int(np.ceil(K_words / max_words_per_pos))    # 实数由掩码统计
    # --- 音频/视觉（线性插值，np.interp 逐维）---
    audio_pos = interp_at(taus, sample.audio_lld, 100)    # (50, 50)
    vision_pos = interp_at(taus, sample.vision_csv, fps) # (50, 35)
    # --- 统一有效长度与填充 ---
    L = min(L_txt, L_aud, L_vis)
    pad(text_pos, audio_pos, vision_pos, beyond=L, value=0, mask=0)
    return text_pos, audio_pos, vision_pos, L, masks
```

**输出张量形状**：`text (100, 50, 768), audio (100, 50, 50), vision (100, 50, 35)` + `id, lengths, masks, 处理日志`。

### 5.4 特征文件规范

存储为单一 pkl（或 npz 压缩，注意 50MB 附件上限）：

```python
{
  "id": ["video_id$_$clip_id", ...],          # 与 label-100.xlsx 一一对应，100 条
  "text": (100, 50, 768) float32,             # BERT-base 冻结
  "audio": (100, 50, 50) float32,             # eGeMAPSv02 LLD 25 + 一阶差分 25 @100Hz
  "vision": (100, 50, 35) float32,            # 17 AU + 2 gaze + 3 pose + 1 success + 12 几何派生
  "text_lengths": (100,), "audio_lengths": (100,), "vision_lengths": (100,),
  "text_masks/audio_masks/vision_masks": (100, 50) bool,  # 有效位置掩码（附件2 无此字段，为增强可核验性新增）
  "regression_labels": (100,), "classification_labels": (100,),
  "meta": {"tools": {...版本与参数...}, "align_rule": {...}}
}
```

同时输出 CSV 全量汇总表（题面硬性要求）：样本编号、video_id、clip_id、模态类型、原始有效时长、词元数、有效序列位置数、特征维度、对齐粒度、提取状态。

### 5.5 结果校验方法

**同源样本判定（2026-09-23 实测修正）**：`video_id$_$clip_id` 交集仅 18/100 且属编号体系巧合（见 §5.0-B），**不可作为交叉验证基准**。改用**文本匹配**锁同源样本：

1. 归一化：`text` 转小写、非字母数字字符替换为空格、折叠连续空格
2. 完全匹配（严格集 $S_{strict}$，18 条）：归一化后文本与附件2 某条**完全相等**（与 id 精确匹配数一致、零歧义）
3. 相似匹配（宽松集 $S_{loose}$，+1 条 = 19 条）：**token Jaccard ≥ 0.9 且两侧词数 ≥ 3**，容错转写截断/标点差异
   （2026-09-24 由"子串包含"修正而来，修正理由见 §5.0-B）

| 校验项 | 方法 | 通过标准 |
|---|---|---|
| 覆盖完整性 | 样本 id 与 label-100.xlsx 逐条比对 | 100/100 一一对应 |
| 时序可核验性 | 抽 3 样本回看：词元区间/语音时段/关键帧与特征位置对应 | 人工核验+图表呈现 |
| 附件归属核验 | L1 id 精确匹配 / L2 video_id 级 / L3 文本完全匹配 / L4 文本强相似（`t9_a2_membership.py`） | 四级独立计数；L1 与 L3 一致且零歧义（实测 18/18 ✓，L2 = 75/100） |
| 与官方特征一致性 | 在 $S_{strict}$（18 条，主）与 $S_{loose}$（19 条，辅）上，逐样本逐模态计算自生成特征 vs 附件2 官方特征的 RSA 时序结构相关 | 相关系数中位数为正且显著优于随机置换基线（工具不同，不要求高值）；两个样本集结论一致 |
| 同源判定的稳健性 | 报告 $S_{strict}$ 与 $S_{loose}$ 结论差异 | 两集趋势一致；若不一致，以 $S_{strict}$ 为准并说明 |
| 数值健康检查 | NaN/Inf 扫描、零填充位置与 lengths 一致性断言 | 全部通过 |
| 可复现性 | 固定随机种子、锁定工具版本、单命令复跑管线 | 二次运行特征哈希一致 |

### 5.6 算力与资源配置（本机实测）

**实测硬件（2026-09-23）**：Intel Core Ultra 7 255H（16 核 16 线程）｜内存 31.4 GB｜显卡 **Intel Arc 140T 核显（无 NVIDIA CUDA）**｜D 盘可用 247 GB｜`torch` 2.12.0+**cpu**，`torch.cuda.is_available()=False`

| 步骤 | 工具 | GPU 依赖 | 预计 CPU 耗时（100 条） | 备注 |
|---|---|---|---|---|
| 抽轨/抽帧 | imageio-ffmpeg 7.1 | 无 | ~3 min | 已实测自带二进制，不依赖系统 PATH |
| 视觉特征 | OpenFace 2.2.0 `FeatureExtraction` | **无（官方仅 CPU）** | 1~2 h | C++ 实现，官方称实时性能；仓库无 CUDA 支持 |
| 音频特征 | openSMILE 2.6.0 eGeMAPSv02 LLD | 无 | ~10 min | 已实测 2 s 音频 ~0.2 s，100 条 × 平均 10 s 量级 |
| 文本特征 | transformers 5.9.0 + bert-base-uncased（冻结） | 无（CPU 前向） | ~5~10 min | `torch.no_grad()`；魔搭下载权重 |
| 词级对齐 | wav2vec2-base-960h + `ctc_segmentation` | 无（CPU 前向） | ~10~20 min | **不用 torchaudio**（ABI 冲突），纯 Python 实现 |
| 小计 | — | — | **约 1.5~3 h** | 与初稿估计一致 |

**结论：**
- Q1 全流程可在本机 CPU 完成，**无需 GPU，也无需租用云端算力**（本机本身就无 NVIDIA GPU）
- 最耗时的 OpenFace 是纯 CPU 工具，GPU 对其无加速作用
- BERT/wav2vec2 前向只在 100 条样本上做一次，CPU 耗时占比小；若后续需批量重跑，可通过魔搭镜像 + 缓存复用降低开销

**时间预算**：Q1 实现与校验（含环境）**1 天**（用户确认总预算 4~5 天，本阶段只交付 Q1）

### 5.7 论文呈现要点（对应题面第四条(一)2）
1. 整体方案：管线图 + 各模态特征定义表（维度/工具/版本/参数）
2. 全量汇总表（100 条）+ 存储格式说明
3. 典型样本验证：选 1 个正/负各一，复刻题面图1 风格的对齐图（关键帧 + 波形 + 词元区间 + 三模态特征热图）
4. 可复现性：环境清单 + 单命令运行 + 日志

### 5.8 工程实施手册

**项目目录规划**

```text
d:\py_project\GMCM2026_E\
├── code/q1/
│   ├── config.py                      # 常量与路径（工具版本、维度、对齐参数）
│   ├── t1_check_env.py                # 环境与模型自检
│   ├── t2_organize.py                 # 附件1 清单 + 视频元数据（时长/fps/帧数）
│   ├── t3_extract_audio.py            # ffmpeg 抽轨 → openSMILE LLD 25 + Δ 25
│   ├── t4_extract_vision.py           # ffmpeg 抽帧 → OpenFace FeatureExtraction
│   ├── t5_extract_text.py             # BERT 冻结前向 → 词元级 768 维
│   ├── t6_align.py                    # wav2vec2 CTC 对齐 + 统一 50 位置重采样
│   ├── t7_crossval.py                 # 自生成 vs 附件2 官方特征交叉验证
│   └── t8_summary.py                  # 全量汇总表 + 复现说明 + 日志打包
├── tools/OpenFace/                    # OpenFace 2.2.0（二进制 + 模型）
├── models/                            # bert-base-uncased / wav2vec2-base-960h
├── output/q1/
│   ├── features/q1_features.pkl       # 主特征文件（与附件2 aligned 同构）
│   ├── features/q1_features.npz       # zlib 压缩提交版
│   ├── q1_summary_100.csv              # 题面硬性要求的全量汇总表
│   ├── tables/cross_validation.csv    # 交叉验证结果
│   ├── figures/                        # 典型样本对齐图等
│   └── logs/extraction.log             # 处理日志（含逐样本状态与耗时）
```

**手工管线关键参数（`code/q1/config.py` 统一管理）**：
- 音频：`soundfile` 读轨 → 重采样 **16 kHz 单声道**；`opensmile.Smile(eGeMAPSv02, LowLevelDescriptors)` → **25 维 LLD @100 Hz**；Δ 由前向差分得 25 维，拼接为 **50 维**
- 视觉：`FeatureExtraction -f <csv> -2Dfp -3Dfp -pose -gaze -aus`；取 17 AU 强度 + 2 gaze + 3 pose + 1 success + 12 几何派生 = **35 维**
- 文本：`AutoTokenizer/AutoModel('bert-base-uncased')`，`max_length=50, truncation=True`，`torch.no_grad()`，取 last hidden state → **768 维**
- 对齐：`wav2vec2-base-960h` 字符级 CTC logits + `ctc_segmentation` 强制对齐 → 词级 `[t_start, t_end)`
- 输出：统一 **50 位置**序列 + 逐模态有效长度 + 掩码，组织方式与附件2 `aligned_50.pkl` 同构
- 确定性：本管线为确定性前向（无随机种子依赖）；对齐失败样本走确定性兜底规则（见降级预案）

**50MB 附件体积预算（实测估算）**

| 项 | 计算 | 大小 |
|---|---|---|
| text float32 | 100×50×768×4B | 15.36 MB |
| audio float32 | 100×50×**50**×4B | 1.00 MB |
| vision float32 | 100×50×35×4B | 0.70 MB |
| float32 合计 | — | 17.06 MB |
| npz(zlib) 压缩后 | 浮点特征典型压缩率 40~55% | 约 7~10 MB |
| float16 备选 | 精度损失可忽略（特征供展示/校验，非训练） | 约 8.5 MB → 压缩后约 4~6 MB |
| 代码+日志+汇总表+说明 | — | < 2 MB |
| **提交包预估** | npz + 代码 + 文档 | **9~12 MB，满足 ≤50MB** |

**降级预案**（按触发风险排序；"实测状态"列为 2026-09-23 验证结果）

| 风险 | 实测状态 | 预案 |
|---|---|---|
| GitHub release 下载慢或中断 | **已解决**：断点续传 `curl -C -` 实测 **7.19 MB/s**，121.3 MiB 包 16 秒完成 | 备用 `ghfast.top` 代理（实测 497 KB/s，可用但更慢） |
| 魔搭模型下载中断 | **已发生并解决**：残留 `*.incomplete` 文件导致加载时报 `Can't load the model`；改为**逐文件下载 + 尺寸校验**的可重入脚本 `t1_fetch_models.py` | 直接重跑该脚本自动续传并校验 |
| huggingface.co 直连超时 | **实测超时**（直连 HTTP 000；经代理 149 B/s） | 全部预训练模型改走**魔搭社区镜像**（已实测 bert/wav2vec2 均可加载并前向） |
| torchaudio ABI 冲突 | **实测失败**：torchaudio 2.9.1 与 torch 2.12.0 不匹配（`libtorchaudio.pyd` 加载失败） | **弃用**：音频 I/O 用 `soundfile` + `librosa.resample`；CTC 对齐用 `ctc_segmentation` 纯 Python 实现 |
| OpenFace 二进制启动失败（缺 MSVC 运行库等） | 待 T4 验证 | 装 VC++ Redistributable；仍失败则 MediaPipe Face Mesh 兜底（35 维中 17 维 AU 组替换为 landmark 派生几何组，报告中说明差异） |
| CTC 对齐个别样本失败（口音/数字/噪声） | 待 T6 统计 | 记录进日志，按词序**均匀线性分配**时间区间兜底，保证 100/100 覆盖 |
| eGeMAPS 提取异常 | 低 | Librosa MFCC + 韵律特征兜底（维度表相应替换并记录差异） |

**执行顺序与预计耗时**（CPU，Ultra 7 255H）

| 步骤 | 预计 | 通过标准 |
|---|---|---|
| T1 环境安装 | 0.5~1 h | `run_single` 跑通任 1 条附件1 视频 |
| T2 数据组织 | 10 min | `run_dataset` 识别 100 样本 |
| T3 特征提取 | 1~2 h | NaN 扫描 + 100/100 提取状态 |
| T4 对齐重采样 | 10 min | 掩码/长度一致性断言 |
| T5 交叉验证 | 20 min | 相关性表产出 |
| T6 汇总表 | 10 min | 复跑哈希一致 |

### 5.9 实现结果（2026-09-23 实测，全部脚本跑通）

**A. 全流程执行记录（纯 CPU，无 GPU）**

| 步骤 | 脚本 | 结果 | 耗时 |
|---|---|---|---|
| 模型获取 | `t1_fetch_models.py` | bert-base-uncased + wav2vec2-base-960h（魔搭镜像） | ~3 min |
| 数据组织 | `t2_organize.py` | 100/100 覆盖，零缺失文件 | ~10 s |
| 语音提取 | `t3_extract_audio.py` | 100/100，50 维 @100 Hz | 15.1 s |
| 视觉提取 | `t4_extract_vision.py` | 100/100，35 维（8 进程并行） | 75.1 s |
| 文本提取 | `t5_extract_text.py` | 100/100，768 维，**0 条触发截断** | 2 s |
| CTC 对齐 | `t6_align.py` | 100/100 成功，**0 条兜底** | 22.4 s |
| 合并+交叉验证 | `t7_merge_crossval.py` | 特征文件 16.3 MB / npz 6.5 MB | ~10 s |
| 汇总与图 | `t8_summary.py` | 300 行汇总表 + 2 张对齐图 + 复现说明 | ~1 s |

**B. 关键实测事实（对初稿方案的修正）**

1. **附件1 时长实测 2.260~29.290 s**（中位 6.725 s），与题面标称 2.648~34.567 s **不一致，以实测为准**；fps 有 30 / 29.97 / 25 / 23.98 四种；分辨率 320×240 ~ 1280×720 共 8 种；100/100 含音轨。
2. **openSMILE eGeMAPSv02 的 LLD 实为 25 维**（初稿的 88 维是 `Functionals` 口径），主方案据此定为 25 维 LLD + 25 维 Δ = 50 维。
3. **附件2 的 `text`(50,768) 是 token 顺序组织，不是时间轴**。用附件2 自带 `text_bert` 走本管线 BERT，与官方 `text` 逐位置 **Pearson = 1.0000**（n=18）——文本编码管线完全同源。
4. **附件2 的 audio/vision 是时间轴组织，零值密集**（全零行 54.7% / 57.2%，位置 49 为 100% 样本零）；其零值源于 COVAREP/FACET 在静音段、无脸段的输出，**不是零填充**。
5. **4 条样本人脸检测完全失败**（`-NFrJFQijFE$_$1/2`、`-mJ2ud6oKI8$_$1`、`-ri04Z7vwnc$_$0`），抽帧核查确认画面中**本就没有人脸**（动画图标、滑翔伞风景镜头）；按题面规则保留样本、视觉按原始输出记录并以 `vision_success`=0 标记，不删除。
6. **依赖处置**：torchaudio 2.9.1 与 torch 2.12.0 ABI 冲突 → 弃用（音频 I/O 用 `soundfile`）；`ctc-segmentation` 无 Python 3.13 预编译包 → **自实现 Viterbi CTC 强制对齐**（实现中发现并修复一处回溯缺陷：动作编号 0/1/2 被误当作前驱状态索引，导致路径停滞于状态 0）。

**C. 交叉验证结果**

| 证据链 | 指标 | 结果 | 判读 |
|---|---|---|---|
| 文本编码同源性（强） | 有效 token 内逐位置 Pearson | **中位 1.0000，最小 1.0000**（n=18） | 编码管线（模型/层/tokenization）与官方完全一致 |
| 时序结构（弱） | RSA（位置间距离矩阵 Spearman） | audio 中位 −0.034（正比例 26.3%）、vision 中位 **0.143**（正比例 72.2%）（n=19） | 工具不同（eGeMAPS vs COVAREP、OpenFace vs FACET），弱相关属**预期**；视觉呈弱正相关，不足以作为正确性判据 |
| 覆盖完整性 | 样本×模态覆盖 | 300/300 成功 | ✓ |
| CTC 对齐质量 | 词区间单调性、覆盖 | 100/100 成功，词区间单调递增且覆盖全时长 | ✓ |

**D. 交付物清单**（`output/q1/`）

| 文件 | 内容 |
|---|---|
| `features/q1_features.pkl`（16.3 MB） | 主特征文件：`text(100,50,768) audio(100,50,50) vision(100,50,35)` + 三模态掩码 + `vision_success` + `position_times` + `duration_sec` + 有效长度 + 标签 + `meta` |
| `features/q1_features.npz`（6.5 MB） | 压缩提交版（≤50 MB 约束满足） |
| `manifest.csv` | 100 条样本清单与视频元数据（时长/fps/帧数/分辨率/音轨） |
| `q1_summary_100.csv` | **题面硬性要求的全量汇总表**：300 行 = 100 样本 × 3 模态，字段含样本编号、模态类型、原始有效时长、特征维度、序列位置数、有效位置数、对齐粒度、提取工具、提取状态 |
| `q1_summary_wide.csv` | 每样本一行的宽表（含逐模态有效位置、人脸检测率、CTC 方式） |
| `tables/t3~t6_*_status.csv` | 逐样本提取/对齐状态与耗时 |
| `tables/text_encoding_verification.csv` | 文本编码同源性验证逐样本结果 |
| `tables/t9_a2_membership.csv` | **附件1↔附件2 归属核验**（L1 id 精确 18/100、L2 video_id 级 75/100、L3 文本完全 18/100、L4 强相似 19/100） |
| `tables/cross_validation.csv` | 时序结构一致性（RSA）与覆盖统计 |
| `figures/alignment_000_Positive.png` / `alignment_008_Negative.png` | 典型样本三模态时序对齐图（波形 + CTC 词区间 + 50 位置刻度 + 三模态特征热图 + 人脸检测曲线） |
| `README_reproduce.md` | 工具版本 / 核心参数 / 单命令运行流程 / 处理规则 / 已知限制 |

## 6. 问题2：模态信息缺失条件下的鲁棒情感预测

> 本节基于 Q1 阶段登记的 6 条接口约束（§5.9/§6 旧占位，均已实测）设计，于 2026-09-23 补充。

### 6.1 任务定义与数据口径

| 项 | 口径 |
|---|---|
| 训练/验证 | 附件2 `aligned_50.pkl`：train 3395 / valid / test（共 4850），三模态统一 50 位置 |
| 推理 | 附件3 对齐版：30 条无标签样本，字段仅 `text_bert(3,50)/audio(50,74)/vision(50,35)` |
| 文本输入 | **统一 `text_bert` + BERT 编码**（接口约束：附件3 无预计算 `text`，训练/推理接口必须一致） |
| 预测对象 | 情感极性（3 类：label<0 负 / =0 中 / >0 正，0 仅属中性）+ 情感强度（[-3,3] 回归） |
| 评价指标 | 分类：Accuracy / F1（逐类+宏平均）；回归：MAE / Pearson |

### 6.2 缺失的数学定义与检测（本问的建模核心歧义，Q2 实测已裁决，2026-09-24 修正）

**歧义**：题面说"模态缺失指特征值全部为零的随机连续序列区间"，但附件2 基线中 audio/vision 全零行占 54.7%/57.2%（静音段/无脸段的自然输出）——**零值≠缺失**，直接用"整行全零"判缺失会把大量正常静音误判。

**裁决 1（建模层，统一掩码）**：自然静音与注入缺失在特征层同构（都是全零行），模型输入统一使用**"信号存在性"掩码**
$$M_{m,i} = \mathbb{1}[\text{位置 } i \text{ 有信号}], \quad \text{audio/vision 判非全零行，text 取 attention\_mask}$$
两类零值统一交由"缺失嵌入 + 动态门控"机制处理，不再区分来源（区分只影响统计叙事，不影响前向）。

**裁决 2（统计层，判别判据实测标定）**：原拟三判据经 728 条基线 / 30 条附件3 实测（`code/q2/t1b_calibrate_detector.py`，`output/q2/tables/t1b_rule_eval.csv`）：

| 原判据 | 实测基线误检率 (n=728) | 附件3 命中 (n=30) | 结论 |
|---|---|---|---|
| 区段数 > 2 | **0.00%**（基线 P99=2） | 27/30 = 90% | **唯一强判别特征，保留** |
| 跨模态重合（a/v 零区段同期） | **100%**（基线 jaccard 均值已达 0.965，静音与无脸段本就同步） | 100% | **无判别力，实测推翻，降级为描述量** |
| 有效位置 < 基线 P5 | 5.2% | 0% | 弱，改为补充召回判据 |

**双档操作点（验收口径）**：D1 高精度 = 零区段数 > 2（基线误检 0%，召回 90%）；
D2 高召回 = D1 或 有效位置数 ≤ 基线 P5（基线误检 3.71%，召回 96.7%）。

文本缺失由 `text_bert` 的 attention_mask（第 2 行）直接给出，无需上述判据。

**产出**：逐样本建模掩码 $M \in \{0,1\}^{3 \times 50}$ + 缺失区间统计表（`output/q2/tables/t1_missing_detection.csv`），供消融分析与论文"缺失规律"叙事。

### 6.3 模型：缺失感知跨模态 Transformer（MAT，Missing-Aware Transformer）

**结构**（四个组件，Q3 共享前三个）：

1. **模态编码器**：
   - 文本：`text_bert` → BERT-base（冻结档/微调档）→ 位置级 768 维序列
   - 音频/视觉：各自 Linear($d_m \to 256$) + 2 层 TransformerEncoder（自注意力，**注意力掩码置缺失位置**）
   > **实现取值（2026-09-24 落实）**：本机无 GPU，为保证"全流程 6.4 min 可复现 + 多轮消融可跑"，
   > 实现取 **`d_model=128` + 1 层编码器**（总参数 1.36M）。维度与层数为**方案初值 → 实现取值的显式降档**，
   > 其余结构（缺失嵌入、跨模态注意力、门控、多任务头）与下文完全一致。若后续租到 GPU，可把
   > `config.D_MODEL`/`N_ENCODER_LAYERS` 改回 256/2 重训并做"容量档位"对比。
2. **缺失感知注入**（结构层创新）：掩码 $M$ 拼接进输入嵌入（$[x_i; M_i]$）而非仅作注意力掩码——模型可显式"感知"哪里缺失并调整表征
3. **跨模态融合**：MulT 风格 cross-modal attention（text←audio, text←vision, audio←text, ... 双向 4 路）+ **动态模态门控**：
   $$g_m = \sigma\left(W_g \cdot \frac{1}{L}\sum_i M_{m,i}\right), \quad \tilde{h} = \sum_m g_m' h_m$$
   缺失率越高模态权重越低，剩余模态自适应补偿（创新点：缺失感知动态融合）
4. **预测头**（多任务）：回归头（L1 损失，直接优化 MAE）+ 分类头（CE），联合 $L = \lambda_1 L_1 + \lambda_2 L_{CE}$

**训练时缺失增强（数据层创新，"测试驱动的缺失模拟"）**：训练时按附件3 实测形态注入人工缺失——**参数由实测差值标定**（2026-09-24：附加区段数 ~ Poisson(2.77) 截断 max 10、区段长度 ~ Geometric 均值 2.47 位置、等效附加缺失 6.83 位置/样本；由附件3 实测 4.77 段/15.8 有效位置 与基线 2.00 段/22.6 有效位置 的差值给出）、位置均匀、audio/vision **同步**置零（时间段级）。与任意 random erasing 的区别：**注入分布参数来自测试集实测统计**，训练-测试分布一致。

**创新分层**（对应竞赛评审）：
- 数据层：测试驱动的缺失模拟（§6.3 增强）
- 结构层：缺失掩码显式输入 + 动态模态门控
- 消融素材：冻结 vs 微调 BERT（文献依据：AMB/DAF，冻结抗噪更优的可能结论也是素材）

### 6.4 消融实验矩阵（题面硬性要求："分析缺失模态类型、缺失位置、缺失时长对预测性能的影响规律"）

| 维度 | 取值 | 实验数 |
|---|---|---|
| 缺失类型 | T / A / V 单缺，TA / TV / AV 双缺，TAV 段级 | 7 |
| 缺失位置 | 头部 / 中部 / 尾部（各 30% 位置） | 3 |
| 缺失时长 | 10% / 30% / 50% / 70% 有效位置 | 4 |

在验证集上以完整输入为基线，输出**性能退化曲线**（Acc/F1/MAE/Pearson × 缺失条件），预期规律：文本缺失退化最大（MOSEI 文本主导）、audio/vision 互补缓解、段级同步缺失比同量分散缺失更难。

### 6.5 推理与产出

- 附件3 30 条 → `q2_predictions.csv`：`id, pred_polarity(Negative/Neutral/Positive), pred_score[-3,3]`
- 验证集基础性能（Acc/F1/MAE/Pearson）+ 错误归因分析（按缺失严重度分桶的错误率）

### 6.6 算力档位（本机无 GPU，用户确认可租）

| 档 | 配置 | 算力 | 预期 |
|---|---|---|---|
| 基础档（必做） | 冻结 BERT + MAT 融合头（可训参数 <5M） | 本机 CPU（benchmark 后定，预计数小时级） | 保底盘，valid 指标达标 |
| 微调档（消融） | BERT 端到端微调 | 租 RTX 4090 单卡，每 epoch 约 1~2 min，30~60 min/次 | 冲高 + 冻结/微调对比素材 |

**实现结果（2026-09-24，全量档，本机 CPU）**：Q2 已全部完成——
- 全量训练 3395 条 / 早停第 15 轮（最优第 7 轮）/ 全流程含 32 组消融与附件3 推理 **382.4 s**；
- 完整输入验证集 **Acc 0.6484 / 宏 F1 0.6254 / MAE 0.5960 / Pearson 0.6465**（平凡基线 Acc 0.4643 / MAE 0.7808）；
- 32 组消融矩阵实测规律：**文本主导**（含文本的缺失条件退化最明显，音频单缺几乎无影响）、
  退化随时长单调、**头部缺失最伤**（head 0.6099 < mid 0.6387 < tail 0.6470）；
- 补充实验：模态可用性（仅音频 Acc 0.4643 ≈ 多数类；仅视觉 0.4354）+ 线性探针证明**瓶颈在特征层而非融合层**；
  门控随视听可用率下降而正确降权；缺失越重错误率越高；
- 缺失增强对照（无增强主干 Acc 0.6374 / MAE 0.6455）证明**增强不损害反而提升完整输入性能**。
详见 `reports/RESULTS_REPORT.md`。**唯一未做**：BERT 端到端微调对照档（需 GPU，可选加分项）。

## 7. 问题3：可解释性情感预测

### 7.1 任务定义

- 训练/验证：附件2（与 Q2 同）；推理：附件4 对齐版 20 条（字段完整，含 `text` 与 `text_bert`）+ 20 个 mp4
- 输出：极性 + 强度预测 **+ 解释卡**（主要参考模态、模态作用程度、关键证据定位——须可对应至原始文本片段/语音时段/视觉关键帧）

### 7.2 模型：Q2 主干 + 归因头（一个框架回应两问）

共享 §6.3 的编码器与融合结构。**训练策略（2026-09-24 实测：A、B 两者均实现）**：
- 方案 A（主线）：**单主干两问复用**——Q3 直接复用"含缺失增强"的 Q2 主干（`mat_full.pt`），
  其缺失鲁棒性恰好匹配 Q3"留一遮蔽"验证协议（遮蔽即制造局部缺失）；
- 方案 B（对照，已跑）：重新训练完整输入版主干（`mat_q3_noaug.pt`，miss_prob=0），
  实测 **Q2 主干 Acc 0.6484 / MAE 0.5960 优于对照 0.6374 / 0.6455**，
  即"缺失增强不损害完整输入性能"——该对比本身即论文素材，故方案 A 为最终选择。

加归因计算：

**模态级作用程度（已按 Q3 实测修正）**：**逐位置遮蔽敏感度**（因果量）。
原拟"跨模态注意力质量聚合" $I_m=\frac{1}{L}\sum_{i,j}A^{(m)}_{ij}$ 经实测**被推翻**：注意力按行做 softmax，
每行概率和为 1，故"指向某源模态的注意力质量均值"对任意路径恒等于 1，按模态归一化必然得到
$(1/3,1/3,1/3)$——附件4 20 条实测注意力质量**全为 0.3333**，零判别力。
改用 $\Delta_j = |\hat y_{\text{完整}} - \hat y_{\text{遮蔽位置 }j}|$，模态作用程度 $=\sum_{j\in m}\Delta_j$ 的归一化。
单位置遮蔽**不构成分布外输入**（自然缺失即此形态），故该量严格因果且可解释。
实测均值：文本 0.828 / 视觉 0.142 / 语音 0.030，与模态可用性实验（仅文本 0.6181、仅音频 0.4643、仅视觉 0.4354）方向一致。

**时间级关键证据**：attention rollout × gradient（模态内注意力矩阵连乘后，对预测 logits 求梯度加权）——纯注意力有"注意力≠解释"的学术质疑（Jain & Wallace, 2019），乘梯度后对预测敏感的位置才入选，方法学上站得住。该法保留为时间级方法与**独立验证对象**（用因果遮蔽作为验证协议），二者 Spearman 一致性 0.220~0.827。

**证据定位（回看原始素材，题面硬性要求）**：
- 文本：text_bert token 位置 → input_ids 解码 → 原始词片段
- 语音：50 位置 → 时间段 $\big[\frac{j\,d}{50},\frac{(j+1)d}{50}\big)$（$d$ 为实测视频时长；附件4 pkl 无 position_times）
- 视觉：位置 → 帧号 $\mathrm{round}(\frac{(j+0.5)d}{50}\cdot\mathrm{fps})$（附件4 实测 fps 恒为 30）→ 从 mp4 抽取关键帧（top-3，缩略图入解释卡）

### 7.3 解释卡（论文典型样本 + 附件4 全量 CSV）

每样本解释卡字段：`id, pred_polarity, pred_score, 主参考模态, 三模态作用程度(T/A/V 归一化权重), 关键证据[文本词 top-5, 语音时段 top-3, 视觉帧 top-3]`。

**解释质量验证**（防"自说自话"）：
1. 一致性检验：人为遮蔽 top-关键证据后预测置信度应显著下降（留一扰动实验，附件2 验证集上做）
2. 合理性抽样：高权重文本词与情感词典词重合率；视觉关键帧与文本情感词的时间对应

### 7.4 产出（2026-09-24 已全部落实）

- `output/q3/q3_predictions_explanations.csv`：20 行 × 30 字段（预测 + 模态作用程度 + 证据集中度 + 三模态证据定位）
- `output/q3/keyframes/*.jpg`：57 张视觉关键帧（样本 13 视觉整体缺失，无帧）
- 论文图：`fig_q3_explanation_card_09/17.pdf`（典型解释卡）、`fig_q3_modality_contribution.pdf`（模态作用分布）、`fig_q3_perturbation.pdf`（留一遮蔽验证）
- **验证实测**：梯度证据 $|\Delta\hat y|$ 0.291 vs 随机 0.111 vs 最低 0.044（2.6× / 6.6×），
  证据遮蔽使置信度平均下降 0.040、随机遮蔽反而略升；情感词典内容词重合率 6.8%（证据词以话题实词为主，已说明局限）

## 8. 灵敏度分析与检验方案
- Q1：对齐粒度（50 vs 100 位置）、插值方式（线性 vs 最近邻）对特征-官方特征相关性的影响
- 几何派生量的归一化稳健性：瞳距归一化在侧脸/低头姿态下是否稳定（头姿大角度样本抽查）
- Q2：缺失判据阈值（区段数 >2 / >3）对掩码稳定性的影响；增强注入强度 vs 验证性能曲线（防过度增强）
- Q3：rollout 层数、梯度加权 vs 纯注意力归因的稳定性对比

## 9. 代码实现任务清单

### Q1（已完成 2026-09-23，见 §5.9 交付物）

### Q2 实现结果（2026-09-24 完成）

全量档训练 + 32 组消融矩阵 + 附件3 推理全部跑通，验证集完整输入 **Acc 0.6484 / 宏 F1 0.6254 / MAE 0.5960 / Pearson 0.6465**
（平凡基线 Acc 0.4643 / MAE 0.7808）；退化规律三条（文本主导、随时长单调、头部最伤）；详见 §6.6 与 `reports/RESULTS_REPORT.md`。

### Q3 实现结果（2026-09-24 完成）

- **Q3-T1 对照主干**：无缺失增强主干 Acc 0.6374 / MAE 0.6455（vs Q2 主干 0.6484 / 0.5960）→ 缺失增强净收益；
- **Q3-T2 归因与解释卡**：附件4 20 条 → `q3_predictions_explanations.csv`（30 字段）+ 57 张关键帧；
  主导模态文本 20/20；文本证据抽样命中否定词/情感词（`not`/`terrible`/`low`/`simple`）；
- **Q3-T3/T4 验证**：留一遮蔽 n=150 — 梯度证据 |Δŷ| **0.291** vs 随机 0.111 vs 最低 0.044（2.6× 与 6.6×），
  证据遮蔽使置信度平均降 0.040、随机遮蔽反而略升；情感词典内容词重合率 6.8%（话题实词为主，已说明局限）。

### Q2/Q3 任务清单（执行状态）

| 任务 | 输入 | 输出 | 方法 | 校验 | 状态 |
|---|---|---|---|---|---|
| Q2-T0 数据接口 | 附件2/3/4 pkl | 统一 Dataset（text_bert 输入口径） | pkl 解析 + BERT 冻结前向 | 附件2 text 编码 **Pearson=1.000000**（n=32） | ✅ |
| Q2-T1 缺失检测器 | 附件2 基线 + 附件3 | 逐样本缺失掩码 + 区间统计表 | 双档操作点（D1/D2）run-length 实现 | D1 基线误检 **0.00%**、附件3 召回 90%；D2 召回 96.7% | ✅ |
| Q2-T2 MAT 模型 | Q2-T0 | 可训练模型 + 训练循环 | §6.3 结构 + 段级缺失增强 | valid 完整输入 0.6484/0.6254/0.5960/0.6465 | ✅ |
| Q2-T3 消融矩阵 | Q2-T2 | 类型×位置×时长退化曲线表 | 验证集上受控注入（32 组） | 退化单调无反弹；三条规律成图 | ✅ |
| Q2-T4 附件3 推理 | Q2-T2 + 附件3 | `q2_predictions.csv`（30 行） | 掩码检测 + 推理 | 行数/字段/分布校验（13/12/5） | ✅ |
| Q2-T5 补充分析 | Q2-T2 | 模态可用性/门控/严重度/线性探针 | 单双模态屏蔽 + 闭式岭回归探针 | 瓶颈定位在特征层（视听已达线性上限） | ✅ 新增 |
| Q3-T1 完整版重训 | Q2-T0 | 无缺失增强的主干模型 | §7.2 方案 B（结构共享，仅训练策略不同） | 0.6374/0.6103/0.6455/0.6442；**Q2 主干更优** | ✅ |
| Q3-T2 归因与解释卡 | Q3-T1 + 附件4 | `q3_predictions_explanations.csv`（20 行）+ 57 关键帧 | 遮蔽敏感度（模态级）+ rollout×gradient（时间级） | 证据命中否定/情感词；方法 Spearman 0.22~0.83 | ✅ |
| Q3-T3 可视化 | Q3-T2 | 解释卡图 + 模态分布图 + 扰动图 | matplotlib（PDF 矢量） | 论文规格成图（4 张） | ✅ |
| Q3-T4 解释质量验证 | Q3-T2 + 附件2 | 留一遮蔽明细 + 汇总 JSON | 证据/随机/最低/整模态四协议对照 | 0.291 vs 0.111 vs 0.044（2.6×/6.6×） | ✅ 新增 |
| Q2 微调档（可选） | 附件2 | 冻结 vs 微调 BERT 对比 | BERT 端到端微调 | 需 GPU（CPU 约 100 min/次） | ⏸ 待租卡 |

**执行顺序**：Q2-T0 → T1 → T2 → T3/T4 → Q3-T1~T4 → 论文阶段。**GPU 决策点**：Q2-T2 benchmark 后确认主线 CPU 可行（全流程 6.4 min），
故唯一需要租卡的是上表末行的"微调档"（可选加分项），主线已全部完成。

## 参考资源（全部 GitHub 实查，2026-09-23）

| 资源 | 网址 | 实查要点 |
|---|---|---|
| MMSA-FET（Q1 主工具） | https://github.com/thuiar/MMSA-FET | bert.py：`device` 默认 cpu、`torch.no_grad()`；aligner/default.py：espnet2 + ctc_segmentation；`run_dataset(config="aligned")` 输出同构 pkl |
| MMSA 框架（Q2/Q3 baseline 池） | https://github.com/thuiar/MMSA | 15+ 模型（TFN/LMF/MulT/MISA/Self-MM/MAG-BERT/MMIM/ALMT/CENET）；README 公布 MOSEI aligned_50.pkl SHA-256 `45eccfb7...` |
| MissModal（Q2 方法借鉴） | https://github.com/RH-Lin/MissModal | "MissModal: Increasing Robustness to Missing Modality" 官方 PyTorch——缺失鲁棒 MSA 的经典实现（模态翻译思路） |
| TF-Mamba（Q2 方向参考） | https://github.com/codemous/TF-Mamba | Text-enhanced Fusion Mamba with Missing Modalities（2025，Mamba 架构处理缺失） |
| RoME（Q2 方向参考） | https://github.com/atifmallo/RoME | Robust multimodal expert learning with missing modalities（Springer 2026，专家路由思路） |
| ProMMA（Q2 方向参考） | https://github.com/rongfei-chen/ProMMA | "Evaluation Before Generation"缺失鲁棒范式（2026） |
| DERL（Q2 方向参考） | https://github.com/codemous/DERL | Mixture of Disentangled Experts with Missing Modalities（解耦专家，2026） |
| MPLMM（Q2 主线对照，ACL 2024） | https://github.com/zrguo/MPLMM | 多模态提示学习处理缺失（164 星）；主流"缺失重建/提示补偿"路线代表 |
| UniMF（Q2 主线对照） | https://github.com/gw-zhong/UniMF | 统一处理缺失与未对齐序列的框架 |
| TMDC（Q2 主线对照，AAAI 2026） | https://github.com/YetZzzzzz/TMDC | 两阶段"去噪 + 互补"框架 |
| SDUMC（Q2 主线对照，ICASSP 2025） | https://github.com/WarmCongee/SDUMC | 自蒸馏 + 统一模态交叉注意力 |
| CMAD（Q2 主线对照，ICCV 2025） | https://github.com/YetZzzzzz/CMAD | 相关性感知与模态感知蒸馏 |
| HME（Q2 主线对照，NeurIPS 2025） | https://github.com/YetZzzzzz/HME | 超模态增强（Hyper-Modality Enhancement） |
| TATE / EMMR（缺失不确定性路线） | https://github.com/JaydenZeng/TATE ；https://github.com/JaydenZeng/EMMR | SIGIR 2022 / EMNLP 2022，标签辅助与一致性约减 |
| **本项目 MAT 与上述路线的差异（创新定位）** | 本文 §6.3 | 主流为"重建/蒸馏补偿缺失"（依赖生成或教师信号）；本项目为"缺失显式化（mask-as-input）+ 测试分布对齐的缺失模拟 + 可用率门控"，无生成器、可解释、训练-测试分布一致 |
| MulT 原实现（跨模态注意力参考） | 见 MMSA 框架 src/MMSA/models/singleTask/MulT.py | ACL 2019 cross-modal attention 结构——§6.3 融合层的直接参考 |
| OpenFace 2.2.0（视觉模态） | https://github.com/TadasBaltrusaitis/OpenFace | **CMU MultiComp Lab（Morency 实验室）出品，与 MOSEI 数据集同一实验室**，Amir Zadeh（MOSEI 一作）参与 CE-CLM 开发；"实时性能，无需专用硬件" |
| COVAREP（官方 74 维来源，已排除） | https://github.com/covarep/covarep | MATLAB 工具箱，最后 push 2020-07-27，停更 |
| LibreFace（视觉备选） | https://github.com/ihp-lab/LibreFace | WACV 2024 + FG 2026 已出 2.0，深度 AU |
| TalkNet（多脸 ASD） | https://github.com/TaoRuijie/TalkNet-ASD | ACM MM 2021 oral，AVA mAP 92.3，README 明示支持纯 CPU |

**附件2 同源性验证记录**（2026-09-23 实测）：本地 `aligned_50.pkl` SHA-256 = `66E867AA74BC70A844E806E5571E371C9ABB4A35F9E2887CE9B4D97FF2CB8FCD`，与 MMSA 公布值 `45eccfb7...` 不一致（字节级差异，赛题或重新序列化）；但 MMSA README 的字段格式（`video_id$_$clip_id`、`text_bert`、`classification_labels` 0/1/2 定义、`audio_lengths`）与赛题表2 逐字段吻合，**结构级同源确认**。数值级同源性待代码阶段用 `raw_text` 匹配抽样验证。

**进度预算（用户确认 4-5 天）**：Q1 实现与校验 1 天 → Q2 训练+核心消融（缺失类型×时长）1.5-2 天（GPU：4090 单卡）→ Q3 共享主干+解释卡 1 天 → 论文/图（drawio+writing）1-1.5 天（并行推进）。双轨实验否决，只做同构路线。
