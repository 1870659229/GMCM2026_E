# Q2/Q3 云端 GPU 实施方案（恒源云）

> 生成时间：2026-09-24；同日更新：新增 `t8_finetune_mm.py` 多模态联合微调档，并补齐 Q3 脚本打包。
>
> ⚠️ **路径变更（2026-09-24 晚）**：本文提到的云端脚本现已归档——统一运维脚本在
> `code/_archive/cloud/`（`cloud_*.sh`、`cloud_ssh.py`），数据包脚本在
> `code/_archive/q2/t9_pack_for_cloud.py`，云端四变体跑批在 `code/_archive/q2/t17_variant_gpu.py`。
> 执行前把它们移回 `code/` 与 `code/q2/` 即可（归档脚本依赖同级 `config.py`）。
> 全项目脚本索引见 `reports/CODE_OUTPUTS_MANIFEST.md`。

---

## 一、先看结论

| 项 | 结论 |
|---|---|
| 卡选哪个 | **3090-24G 够用但不必需**：多模态联合微调（BERT-base 全参 + MAT）batch 32 显存约 4 至 6 GB，**16G 卡就够**。3090 的优势是显存带宽 936 GB/s（4060 Ti 仅 288 GB/s），训练快约 2 至 2.5×。判据：**4060 Ti-16G 若 ≤ 3090 价格的 45% 就选它**，否则选 3090 |
| 明确不要选 | 1080 Ti / TITAN X / P4（Pascal 太老，PyTorch 2.9 支持差）、T4 / P40（慢）、V100-32G（贵且无必要）、3080 Ti-12G（12G 跑大 batch 偏紧） |
| 真正需要 GPU 的地方 | **只有微调档**（t7 仅文本微调 CPU 20 min；t8 多模态联合微调 CPU 3 至 6 h → GPU 1 至 2 h）。冻特征主干 `t5_full` 在 CPU 上只要 10 分钟 |
| 固定成本 | 上传 1.12 GB，这一步比训练本身更耗时 |
| 必做前置 | ① 代码 GPU 化（**已完成**）② 数据打包（**已完成**）③ t8 脚本（**已完成并本机验证**） |

**本机 CPU 实测**（全量 3395 条）：

| 环节 | CPU 耗时 |
|---|---|
| 主干全量训练 1 轮 | 16 至 19 s |
| 主干 32 组消融矩阵 | 18 s |
| 主干 30 轮全量 + 消融 + 附件3 推理 | **约 10 分钟** |
| t7 仅文本塔微调（BERT-base 全参） | 237 至 366 s/轮，4 轮共 20.1 min |
| t8 多模态联合微调（预估，含音频/视觉编码器 + 6 路跨模态注意力） | 300 至 450 s/轮 |

即：Q2 冻特征主线本地就能跑完，租卡主要买的是**微调档**。

**已实现的关键优化**：t8 评估期先一次性预计算验证集文本表示（`encode_text_hidden`），
32 组消融只重复前向 MAT 主干、不再重跑 BERT —— 本机实测 31 组条件合计仅约 30 s
（若不优化会是 31 × BERT 前向 ≈ 7 分钟）。缺失注入不改 BERT 输入，故该复用完全等价。

---

## 二、租机流程

### 步骤 1：账号与余额
1. 注册 gpushare.com（手机号）+ 完成**实名认证**（国内平台必填，不认证无法开机）
2. 充值：按量计费 ¥1.38/小时，充 20 元够跑十几次

### 步骤 2：选镜像（关键，决定后面要装多少东西）
在租用页面的「镜像」栏选**官方 PyTorch 镜像**：
- 选 `PyTorch 2.9.1 / CUDA 12.8`（恒源云当前提供的最新组合；PyTorch 2.9 官方即有 cu128 轮子）
- **镜像自带 torch 时不要重装**：`setup_cloud.sh` 已改为先探测 `import torch`，能导入就跳过，
  避免白下 2.5 GB 并把镜像的 CUDA 版本降级覆盖
- 若只有裸镜像也不用慌，脚本会走 `cu121` 兜底安装

### 步骤 3：选配置并创建
显卡 3090-24G（或更便宜的 4060 Ti 16G）｜GPU 数量 **1**｜数据盘 50 GB（免费够用）→ 创建。
注意系统盘只有 20 GB 偏紧，建议把解包目录放到数据盘（见步骤 6）。

### 步骤 4：拿到 SSH 登录信息
实例创建后在控制台「我的实例」页，点**复制登录指令**和**复制登录密码**，形如：

```
登录指令: ssh -p <端口> root@<主机>
密码:     <控制台复制的随机密码，仅当次有效>
```

拆解：主机 `<主机>`、端口 `<端口>`、用户 `root`。本地验证：

```powershell
ssh -p <端口> root@<主机>
```

> 建议顺手用 VSCode 的 **Remote-SSH** 插件连上去，改代码、传文件都方便。

### 步骤 5：上传数据包

先在本地生成上传包（约 51 s、约 1.1 GB）：

```powershell
python code\_archive\q2\t9_pack_for_cloud.py            # 生成 output\q2\cloud\q2_cloud.tar.gz
python code\_archive\q2\t9_pack_for_cloud.py --dry-run  # 或只看清单不压缩
```

再上传（端口/主机/路径换成控制台实际值）：

```powershell
scp -P <端口> "d:\py_project\GMCM2026_E\output\q2\cloud\q2_cloud.tar.gz" root@<主机>:/root/
```

包内容（95 个文件 / 原始约 1400 MB / 压缩后约 **1120 MB**）：

```
data/a2_aligned_50.pkl          947.8 MB   附件2 训练特征（唯一必需的大文件）
data/a3/*.pkl                    15.6 MB   附件3 对齐版 30 条（推理）
data/a4/*.pkl + videos/*.mp4     63.5 MB   附件4 对齐版 20 条（Q3）
code/q2/*.py                                Q2 全部脚本（含 t8 多模态联合微调）
code/q3/*.py                                Q3 归因/解释卡/扰动验证脚本
models/bert-base-uncased/       420.1 MB   文本编码 + 微调档必需
env.sh / setup_cloud.sh                     环境变量与依赖安装
```

> 已刻意排除：附件2 `unaligned_50.pkl`（2763 MB，Q2/Q3 用不上）、附件1（Q1 已完成）。

### 步骤 6：云端解包 + 装环境

```bash
mkdir -p ~/gmcm
tar -xzf ~/q2_cloud.tar.gz -C ~/gmcm
cd ~/gmcm
source env.sh
bash setup_cloud.sh
```

`setup_cloud.sh` 先探测镜像是否自带 torch（有则跳过，避免把 CUDA 版本降级覆盖），
再补齐 numpy / pandas / transformers，最后打印 GPU 自检。
看到 `cuda True | NVIDIA GeForce RTX 3090` 即成功。

> 系统盘 20 GB 偏紧时：把解包目录换到数据盘（多为 `/hy-tmp`），并同步改 `env.sh` 里的
> `GMCM_ROOT` —— 其余路径（数据/模型/输出）全部由它派生，无需逐项修改。

### 步骤 7：跑训练（务必用 tmux）

```bash
cd ~/gmcm
source env.sh

# ① 冻特征主干（约 10 分钟，拿基线数值）
tmux new -s q2 && python code/q2/t5_full.py

# ② 多模态联合微调（主推档，1 至 2 小时）—— 另开会话，避免与 ① 抢显存
tmux new -s mm && python code/q2/t8_finetune_mm.py
# Ctrl+B 然后按 D 退出 tmux（进程继续跑）；重新进入：tmux attach -t mm
```

②的首行日志必须出现 `计算设备: cuda` + GPU 型号，**看不到这行说明还在跑 CPU**（白花钱）。
`t8` 默认 5 轮上限 / 早停耐心 2 轮 / bf16 自动混合精度，均可用环境变量临时覆盖：

```bash
GMCM_MM_FT_EPOCHS=3 GMCM_MM_FT_BATCH=64 python code/q2/t8_finetune_mm.py   # 快速试跑
```

### 步骤 8：回传结果 + 关机

```powershell
scp -P <端口> -r root@<主机>:/root/gmcm/output/q2 d:\py_project\GMCM2026_E\output\q2_cloud
```

结果仅几 MB。**确认回传成功后立刻关机**（按量计费不停机就一直扣）。

---

## 三、代码改进清单（已完成，`code/q2/`）

### 1. 设备抽象 —— 最关键
原代码是**纯 CPU 写死**的：没有任何 `.to(device)`，也不读 `torch.cuda.is_available()`。**不改的话，卡租回来照样跑 CPU，钱白花。**

| 文件 | 改动 |
|---|---|
| `config.py` | 新增 `DEVICE`（自动探测 CUDA）+ `_resolve_device()` |
| `t0_data.py` | `load_bert()` / `encode_text_bert()` 支持 device 参数 |
| `t3_smoke.py` | `batch_tensors` / `predict` / `train_epochs` 支持 device；`model.to(C.DEVICE)` |

回归验证：改动后 smoke 档重跑，指标与改动前**逐位一致**（loss 1.3095→1.0625、Acc 0.5893 / F1 0.5061 / MAE 0.6296 / Pearson 0.6010、附件3 分布 24/4/2），确认零副作用。

### 2. 路径环境变量化 —— 端到端零代码改动
`config.py` 路径全部支持环境变量覆盖，云端靠 `env.sh` 切换：

```
GMCM_ROOT / GMCM_DATA_DIR / GMCM_A2 / GMCM_A3 / GMCM_A4 / GMCM_BERT / GMCM_OUT
```

同时 `load_a3_aligned` 的 glob 放宽为 `*.pkl`，兼容云端打包后的英文文件名。

### 3. 新增 `t5_full.py` —— 全量训练 + 完整消融矩阵
smoke 档只训 2048 条 × 2 轮、只预览 4 个缺失条件，**不足以支撑论文结论**。新脚本补齐：

- **全量训练**：3395 条全量、最多 30 轮，逐轮在验证集（完整输入）评估，按 Acc **早停**（耐心 8 轮）并保留最优权重
- **完整消融矩阵 32 组**（对应建模报告 §6.4）：
  - 缺失类型 7 组（T / A / V / TA / TV / AV / TAV）× 缺失时长 4 档（10% / 30% / 50% / 70%）
  - 缺失位置 3 组（head / mid / tail，以文本单缺 30% 为参照）
  - 基线：完整输入
- **附件3 推理**用最优权重，输出三模态门控权重
- 产物：`full_metrics.json`、`mat_full.pt`、`q2_predictions.csv`、`tables/t5_train_history.csv`、`tables/t5_ablation_matrix.csv`

配套：`t1_missing.inject_fraction()` 新增 `span` 参数（head/mid/tail 位置窗口）；`t3_smoke.train_epochs` 拆出 `train_one_epoch` 供复用。

### 4. 新增 `t9_pack_for_cloud.py` —— 打包上传
把附件2/3/4 + BERT + 代码打成单个 tar.gz（包内路径全 ASCII，规避 Windows→Linux 中文文件名乱码），附带 `env.sh` / `setup_cloud.sh`。

```bash
python code/q2/t9_pack_for_cloud.py --dry-run    # 只看清单
python code/q2/t9_pack_for_cloud.py              # 实际打包（51 秒）
```

### 5. 新增 `t8_finetune_mm.py` —— 多模态联合微调

与主干 `t5_full` + `t2_mat.MAT` 的**唯一差别**是 text 特征来源：主干用附件2 预计算的冻结 768 维，
t8 改由可训练 BERT 现场生成 `last_hidden_state (B,50,768)`。编码器 / 缺失嵌入 / 6 路跨模态注意力 /
门控 / 多任务头**逐层复用 MAT**，未做任何结构改动 —— 因此 32 组消融矩阵可直接套用、两模型严格可比，
Q3 归因模块换主干即可重跑。

实现要点：

| 点 | 做法 |
|---|---|
| 文本塔接入 | BERT 输出与官方 text 特征同形，`MultiModalFT.forward` 直接塞进 MAT 的 `feats["text"]` |
| 缺失注入方式 | BERT 前向**始终用原始 attention_mask**，缺失只改 MAT 侧 `masks["text"]` + 置零音频/视觉 |
| 训练 | 双学习率 AdamW（BERT 2e-5 / 其余主干 3e-4）+ warmup 线性衰减 + 按验证 Acc 早停 |
| 显存 | 最优权重存 CPU 副本，不在显存里留第二份 110M 参数 |
| **评估加速** | `encode_text_hidden` 一次性预计算验证集文本表示，32 组消融不再重跑 BERT（31 组从 约 7 min 降到 约 30 s） |
| 混合精度 | CUDA 下 bf16 autocast（3090 Ampere 原生支持，无需 GradScaler），CPU 自动忽略 |

产物：`mat_mm_ft.pt`、`t8_finetune_mm_metrics.json`、`q2_predictions_mmft.csv`、
`tables/t8_finetune_mm_history.csv`、`tables/t8_finetune_mm_ablation.csv`。

**本机 CPU 验证结论**（2026-09-24，128 至 256 条 / 1 轮）：全流程跑通，参数量 110.8M
（BERT 109.5M + MAT 主干 1.4M），注入标定 `n_seg_mean=2.77 / seg_len_mean=2.47` 与主干一致，
32 组消融矩阵的行数与列结构与主干一致，缺失规律方向一致（T 随比例单调退化、A/V 影响极小）。

### 6. 操作细节
- 轮数可临时缩短做验证：`GMCM_FULL_EPOCHS=3` / `GMCM_MM_FT_EPOCHS=3`
- `t5_full.py` / `t8_finetune_mm.py` 日志首行会打印 `计算设备: cuda` + GPU 型号；**看不到这行说明还在跑 CPU**
- t8 小规模自检：`GMCM_MM_FT_TRAIN_N=256 GMCM_MM_FT_EPOCHS=1 GMCM_MM_FT_ABLATION=0`
- 打包实测：1398 MB → **1117 MB**（gz 只压掉 20%，因 pkl 内是 float32 特征、熵高，压缩收益有限）

---

## 四、Q1↔附件2 归属核验（2026-09-24 严格重做）

初版用"子串包含"判据给出的"宽松集 94 条"经复核为**假阳性**，已重做。逐级核验结果（脚本 `code/q1/t9_a2_membership.py`，明细 `output/q1/tables/t9_a2_membership.csv`）：

| 判据 | 命中 | 含义 |
|---|---|---|
| L1 样本 id 精确匹配 | **18/100** | 与附件2 为同一片段，**确凿同源** |
| L2 video_id 级匹配 | **75/100** | 同一原始视频，片段不同 |
| L3 文本完全匹配 | **18/100** | 与 L1 完全吻合、零歧义 |
| L4 文本强相似（Jaccard≥0.9） | **19/100** | 仅比 L3 多 1 条 |

文本模态仍是最强证据：BERT(text_bert) vs 官方 `text` 逐位置 **Pearson = 1.0000**（n=18）。

**修正说明**：附件2 中存在 `'M'`、`'Hi'` 等**超短转写**（raw_text 最短仅 1 字符），子串包含会把数十条互不相关的样本匹配到同一条（实测原 94 条中 **76 条**属此类）。已改为 **token Jaccard ≥ 0.9 且两侧词数 ≥ 3** 的双阈值判据，`t7_merge_crossval.py` 同步修正并重跑，连带修正了 RSA 统计样本：

| 项 | 修正前（n=94，含假阳性） | 修正后（n=19） |
|---|---|---|
| rsa_audio 中位 | −0.016 | −0.034（正比例 26.3%） |
| rsa_vision 中位 | 0.040 | **0.143**（正比例 72.2%） |

### 对 Q2/Q3 的影响
1. **核验已完成并写入 Q1 交付物**：`tables/t9_a2_membership.csv` + `tables/cross_validation.csv` + `tables/text_encoding_verification.csv`，对应题面 Q1 的"覆盖完整性 / 时序可核验性 / 可复现性"三项要求
2. **Q2/Q3 仍不使用 Q1 特征**：附件1 与附件2 是 MOSEI 不同片段子集（确证同源仅 18 条），Q1 自生成特征不参与 Q2/Q3 训练，Q2/Q3 直接用附件2 官方特征
3. 18 条同源样本量太小，不足以支撑"用 Q1 特征训练 Q2"

### 唯一值得补的（加分项，非必需）
若要强化 Q1→Q2 的衔接叙事，可在论文里加一组**小规模替换实验**：把那 18 条严格同源样本的音频特征换成 Q1 管线生成的 eGeMAPS 特征，看性能掉多少 —— 用以论证"官方 COVAREP 特征不可替代"，同时展示 Q1 与 Q2 的接口一致性。**属锦上添花，不影响 Q2/Q3 主线。**

---

## 五、时间与成本预算

| 阶段 | 预计耗时 | 备注 |
|---|---|---|
| 打包（本地） | 51 s | ✅ 已完成 |
| 上传 1117 MB | 3 至 15 分钟 | 取决于家宽上行（10 至 50 Mbps） |
| 云端装环境 | 1 至 3 分钟 | 跳过 torch 重装后只需装 numpy/pandas/transformers |
| Q2 冻特征主干全量 + 32 组消融（GPU） | 3 至 8 分钟 | 本机 CPU 也只要 10 分钟 |
| **Q2 多模态联合微调 t8（GPU）** | **1 至 2 小时** | 租卡的主要目的；含 32 组消融 + 附件3 推理 |
| 结果回传 | <1 分钟 | 结果仅几 MB（ckpt 约 450 MB，可只回传 json/csv） |
| **合计（含微调档）** | **约 1.5 至 2.5 小时** | 按 ¥1.88/h 计 **成本 ≈ ¥3 至 5** |

> 若只想验证微调是否涨点，可用 `GMCM_MM_FT_EPOCHS=2 GMCM_MM_FT_TRAIN_N=1000` 先跑 约 15 分钟看趋势，
> 确认后再开全量，能省一半机时。

## 六、风险与注意事项

| 风险 | 处置 |
|---|---|
| **代码没 GPU 化就跑** | 已解决；日志首行 `计算设备: cuda` + GPU 型号是唯一判据 |
| SSH 断连中断训练 | 一律用 `tmux` |
| 系统盘只有 20 GB | PyTorch 约 2.5 GB + 数据 1.4 GB，够用但偏紧；不足时把 `~/gmcm` 放数据盘（通常挂 `/hy-tmp`）并同步改 `env.sh` |
| 忘了关机持续计费 | 回传完成立即关机 |
| 中文文件名乱码 | 已用 Python tarfile 以 UTF-8 打包，包内路径已 ASCII 化 |
| 提交物泄露队伍信息 | 上传包仅含赛题附件与自研代码，无队伍信息 |

---

## 七、下一步

1. **Q1 / Q2 / Q3 主线均已完成**（本机 CPU），全部数值见 `reports/TECHNICAL_REPORT.md`

2. **本机立刻可做**：`python code/q2/t5_full.py` 约 10 分钟复现 Q2 冻特征档正式结果（不需要租卡）

3. **云端待做（本清单的目的）**：跑 `t8_finetune_mm.py` 拿多模态联合微调指标，与已有两档三方对照：

   | 档位 | Acc-3 | 加权 F1 | MAE | Corr |
   |---|---|---|---|---|
   | 主干（三模态冻特征 MAT） | 0.6484 | 0.6475 | 0.5960 | 0.6465 |
   | t7 仅文本塔微调 | 0.6470 | 0.6356 | 0.5628 | 0.6899 |
   | **t8 多模态联合微调** | 待测 | 待测 | 待测 | 待测 |

4. **随后（同一台机器上顺手做）**：用 t8 主干重跑 Q3 归因 —— 改 `code/q3/t2_attribution.py`
   的主干加载后重跑 t3/t4，验证"模态级遮蔽敏感度"结论是否稳定（该结论在冻特征主干的报告 §7.2）

5. **回传后本机收尾**：更新 `TECHNICAL_REPORT.md` / `LITERATURE_BENCHMARK_SURVEY.md` 的数值，再写论文成稿
