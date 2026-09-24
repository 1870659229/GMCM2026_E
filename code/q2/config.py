"""Q2/Q3 全局常量与路径配置（Q3 复用同一配置）。

所有硬编码数值集中于此，供 t0~t5 各脚本统一引用。

路径可用环境变量覆盖，便于同一套代码在本地与云端 GPU 实例上运行
（云端由 `t9_pack_for_cloud.py` 生成的 `env.sh` 导入）：
  GMCM_ROOT / GMCM_DATA_DIR / GMCM_A2 / GMCM_A3 / GMCM_A4 / GMCM_BERT / GMCM_OUT
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple


def _path(env_key: str, default: Path) -> Path:
    """环境变量优先的路径解析；未设置时回落到本机默认路径。"""
    raw = os.environ.get(env_key)
    return Path(raw) if raw else default


def _int_env(env_key: str, default: int) -> int:
    """环境变量优先的整数配置（便于临时缩短训练做验证）。"""
    raw = os.environ.get(env_key)
    return int(raw) if raw else default


def _float_env(env_key: str, default: float) -> float:
    """环境变量优先的浮点配置（便于云端做学习率搜索）。"""
    raw = os.environ.get(env_key)
    return float(raw) if raw else default


def first_existing(*candidates: Path) -> Path:
    """返回第一个存在的候选路径；全都不存在时返回首个（缺什么由调用方告警）。

    用于"本机重跑产物优先、云端回传副本兜底"的历史产物读取，避免把云端路径写死在各脚本里。
    """
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


# ---------------------------------------------------------------- 路径
ROOT = _path("GMCM_ROOT", Path(r"d:/py_project/GMCM2026_E"))
DATA_DIR = _path("GMCM_DATA_DIR", ROOT / "E题" / "E题数据")
A2_DIR = DATA_DIR / "附件2-数据集特征文件"
A2_ALIGNED = _path("GMCM_A2", A2_DIR / "aligned_50.pkl")
A3_ALIGNED_DIR = _path("GMCM_A3", DATA_DIR / "附件3-模态缺失特征样本" / "对齐版本")
A4_ROOT = DATA_DIR / "附件4-可解释专项视频样本与特征文件" / "附件4-可解释专项视频样本与特征文件"
A4_ALIGNED_DIR = _path("GMCM_A4", A4_ROOT / "对齐版本")

BERT_DIR = _path("GMCM_BERT", ROOT / "models" / "bert-base-uncased")

OUT_DIR = _path("GMCM_OUT", ROOT / "output" / "q2")
TABLE_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"
CACHE_DIR = OUT_DIR / "cache"


# ---------------------------------------------------------------- 计算设备
def _resolve_device() -> str:
    """自动选择计算设备：有 CUDA 用 GPU，否则回落到 CPU。"""
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


DEVICE = _resolve_device()

# ---------------------------------------------------------------- 序列与维度
MAX_POS = 50                 # 统一序列位置数（与附件2 aligned_50 一致）
D_TEXT = 768                 # bert-base-uncased hidden size
D_AUDIO = 74                 # COVAREP 官方维度
D_VISION = 35                # FACET 官方维度
N_CLASSES = 3                # 情感极性：Negative / Neutral / Positive

MODALITIES = ("text", "audio", "vision")
CLASS_NAMES = ["Negative", "Neutral", "Positive"]

# ---------------------------------------------------------------- 模型超参（smoke 档）
D_MODEL = 128
N_HEADS = 4
N_ENCODER_LAYERS = 1
DROPOUT = 0.3

# ---------------------------------------------------------------- 训练（smoke 档）
SEED = _int_env("GMCM_SEED", 42)   # 随机种子（多种子稳定性实验用环境变量切换）
SMOKE_TRAIN_N = 2048         # smoke 训练子集大小（全量为 3395）
SMOKE_EPOCHS = 2
BATCH_SIZE = 64
LR = 3e-4
WEIGHT_DECAY = 0.01
LAMBDA_REG = 1.0             # 回归 L1 损失权重
LAMBDA_CLS = 0.5             # 分类 CE 损失权重
MISS_AUG_PROB = 0.5          # 训练时注入人工缺失的样本比例

# ---------------------------------------------------------------- 训练（全量档，t5_full）
FULL_EPOCHS = _int_env("GMCM_FULL_EPOCHS", 30)   # 全量训练轮数上限
FULL_PATIENCE = _int_env("GMCM_FULL_PATIENCE", 8)  # 验证集早停耐心（监测完整输入 Acc）
EVAL_BATCH_SIZE = 128        # 推理批大小（消融矩阵 31 组复用同一模型）

# ---------------------------------------------------------------- 缺失检测（§6.2 三判据）
ZERO_ATOL = 1e-9             # "全零行"判定容差
SEG_COUNT_BASE_MAX = 2       # 判据1：附件2 基线零区段数上限（实测 mean 2.0 / max 2）
NONZERO_PCTL = 5             # 判据3：有效位置骤减的基线分位数（P5）

# ---------------------------------------------------------------- 缺失注入（测试驱动，运行时以实测标定）
INJECT_SEG_MAX = 10          # 注入区段数上限（附件3 实测 max）
INJECT_GEOM_MEAN_MAX = 8.0   # 单个区段长度（几何分布）均值上限，防止过度增强

# ---------------------------------------------------------------- Q3 路径与常量
# Q3（可解释性情感预测）复用 Q2 全部常量：数据接口、缺失检测、MAT 主干、评估口径。
# 仅新增"无缺失增强对照主干"训练超参与 Q3 专属产物路径。
Q3_OUT_DIR = _path("GMCM_OUT3", ROOT / "output" / "q3")
Q3_TABLE_DIR = Q3_OUT_DIR / "tables"
Q3_FIG_DIR = Q3_OUT_DIR / "figures"
Q3_FRAME_DIR = Q3_OUT_DIR / "keyframes"          # 附件4 关键帧缩略图

Q3_NOAUG_CKPT = Q3_OUT_DIR / "mat_q3_noaug.pt"        # 对照主干（不做缺失增强）
Q3_NOAUG_METRICS = Q3_OUT_DIR / "q3_noaug_metrics.json"
Q3_METRICS = Q3_OUT_DIR / "q3_metrics.json"
Q3_EXPLAIN_CSV = Q3_OUT_DIR / "q3_predictions_explanations.csv"
Q3_A4_VIDEO_META = Q3_TABLE_DIR / "t0_a4_video_meta.csv"
Q3_PERTURB_CSV = Q3_TABLE_DIR / "t4_leave_one_out_perturbation.csv"
Q3_PERTURB_SUMMARY = Q3_OUT_DIR / "q3_perturbation_summary.json"
Q3_PERTURB_N = 150           # 留一扰动检验的验证集抽样数（全量 728 条耗时不必要）
Q3_PERTURB_K = 5             # 遮蔽位置数（证据 top-k 与随机对照同一 k，保证可比）
Q3_RANDOM_REPEAT = 5         # 随机对照重复次数（取均值，降低随机性）

A4_VIDEO_DIR = _path("GMCM_A4_VIDEO", A4_ALIGNED_DIR / "videos")

# t7 文本塔微调试点超参（先在本机 CPU 量出"微调值多少"，再决定是否扩到多模态）
FT_EPOCHS = 4                # 最多轮数（早停优先触发）
FT_LR = _float_env("GMCM_FT_LR", 2e-5)   # BERT 微调标准小学习率（可用环境变量做云端搜索）
FT_HEAD_LR = 1e-3            # 随机初始化分类/回归头用更大学习率
FT_BATCH = 32
FT_WARMUP_RATIO = 0.1
FT_PATIENCE = 1              # 验证 Acc 连续不升则停
FT_MAX_LEN = 50              # 与附件2 text_bert 长度一致
FT_GRAD_CLIP = 1.0

# t8 多模态联合微调（三模态 + 可训练 BERT 文本塔）
# 设计：text 特征改由可训练 BERT 现场生成（替代冻结的官方 768 维特征），
# 其余（缺失感知编码器 / 跨模态融合 / 门控 / 多任务头）与主干 MAT 逐层同构，
# 因此消融矩阵与 Q3 归因代码可原样套用，两模型严格可比。
MM_FT_EPOCHS = _int_env("GMCM_MM_FT_EPOCHS", 10)      # 最多轮数（早停优先触发）
MM_FT_PATIENCE = _int_env("GMCM_MM_FT_PATIENCE", 3)   # 验证 Acc 连续不升则停
MM_FT_BATCH = _int_env("GMCM_MM_FT_BATCH", 32)
MM_FT_TRAIN_N = _int_env("GMCM_MM_FT_TRAIN_N", 0)     # 0=全量；>0 取前 N 条（本机小规模验证）
MM_FT_ABLATION = _int_env("GMCM_MM_FT_ABLATION", 1)   # 0=跳过 32 组消融（本机小规模验证）
MM_FT_LR_HEAD = _float_env("GMCM_MM_FT_LR_HEAD", 1e-4)   # 编码器/融合/门控/头用主干学习率
MM_FT_GRAD_CLIP = 1.0
MM_FT_AMP = True             # CUDA 下启用 bf16 自动混合精度（CPU 自动忽略）
MM_FT_EVAL_BATCH = 128

# ---------------------------------------------------------------- t10 传统基线 / t11 模块级消融
# 统一 4 个测试场景，t10（传统机器学习基线）与 t11（模块级消融）共用，保证逐条件可比。
# (名称, 缺失比例, 模态索引组 {0:text,1:audio,2:vision}, 位置窗口)
SCENARIOS: Tuple[Tuple[str, float, Tuple[int, ...], str], ...] = (
    ("complete", 0.0, (), "random"),
    ("text_30_mid", 0.3, (0,), "mid"),
    ("audio_30_mid", 0.3, (1,), "mid"),
    ("vision_30_mid", 0.3, (2,), "mid"),
)
SCENARIO_SEED_OFFSET = 1     # 与 t5_full.EVAL_SEED_OFFSET 一致，保证与已发布消融同种子

# 传统模型超参（采取默认档 + 少量固定设置。本组定位是"下限基准"，
# 不精细调参：调得越好越会削弱"时序模型更优"的论证力度，且偏离其基线定位）
TREE_N_ESTIMATORS = 300
TREE_MAX_DEPTH = 6
TREE_LEARNING_RATE = 0.1

# t11 模块级消融的模块开关
MODULE_ABLATION_GROUPS = (
    # (组号, 缺失嵌入 E, 动态门控 G, 缺失增强 C, 说明)
    ("G0", False, False, False, "最朴素 Transformer：缺失仅做注意力屏蔽"),
    ("G1", True, False, False, "仅缺失嵌入（结构）"),
    ("G2", True, False, True, "缺失嵌入 + 掩码训练（数据层）"),
    ("G3", True, True, False, "缺失嵌入 + 动态门控（结构层）"),
    ("G4", True, True, True, "完整模型（现有 Q2 主干）"),
)

NOAUG_MISS_PROB = 0.0        # 对照主干训练时的缺失注入比例（0 = 完整输入训练）
Q3_TOPK_TEXT = 5             # 解释卡文本证据 token 数
Q3_TOPK_TIME = 3             # 解释卡语音时段/视觉帧证据数
Q3_PERTURB_SEED_OFFSET = 7   # 留一扰动随机对照的种子偏移

# 可解释性合理性抽样用的小型英文情感词表（仅用于"高权重词与情感词重合率"检验，
# 不含任何训练用途，不构成外部数据源引入）
# 计算"内容词重合率"时过滤的功能词（判断证据是否落在实义词上）
STOPWORDS: Tuple[str, ...] = (
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "at", "for",
    "with", "by", "from", "as", "is", "was", "are", "were", "be", "been", "am", "do",
    "does", "did", "have", "has", "had", "will", "would", "can", "could", "should",
    "this", "that", "these", "those", "it", "its", "i", "you", "he", "she", "they",
    "we", "my", "your", "his", "her", "their", "our", "me", "him", "them", "us",
    "so", "than", "then", "there", "here", "what", "which", "who", "when", "how",
    "just", "very", "too", "also", "not", "no", "up", "out", "about", "into", "over",
)

SENTIMENT_WORDS: Tuple[str, ...] = (
    "good", "great", "amazing", "awesome", "love", "loved", "best", "nice",
    "beautiful", "wonderful", "excellent", "happy", "glad", "fun", "funny",
    "enjoy", "enjoyed", "perfect", "brilliant", "fantastic", "impressive",
    "bad", "terrible", "awful", "hate", "hated", "worst", "boring", "sad",
    "angry", "disappointed", "disappointing", "horrible", "stupid", "ugly",
    "sucks", "poor", "annoying", "unfortunately", "never", "not", "no",
)

# ---------------------------------------------------------------- 运行产物
SMOKE_METRICS = OUT_DIR / "smoke_metrics.json"
Q2_PRED_CSV = OUT_DIR / "q2_smoke_predictions.csv"
FULL_METRICS = OUT_DIR / "full_metrics.json"
FULL_CKPT = OUT_DIR / "mat_full.pt"
Q2_FULL_PRED_CSV = OUT_DIR / "q2_predictions.csv"
TRAIN_LOG_CSV = TABLE_DIR / "t5_train_history.csv"
ABLATION_CSV = TABLE_DIR / "t5_ablation_matrix.csv"
# t7 文本塔微调试点（冻特征 vs 端到端微调 BERT，仅文本）
T7_FT_CKPT = OUT_DIR / "bert_text_ft.pt"
T7_FT_METRICS = OUT_DIR / "t7_finetune_text_metrics.json"
T7_FT_LOG_CSV = TABLE_DIR / "t7_finetune_text_history.csv"
# t8 多模态联合微调（三模态 + 可训练 BERT 文本塔，Q2 指标主推档）
MM_FT_CKPT = OUT_DIR / "mat_mm_ft.pt"
MM_FT_METRICS = OUT_DIR / "t8_finetune_mm_metrics.json"
MM_FT_TRAIN_CSV = TABLE_DIR / "t8_finetune_mm_history.csv"
MM_FT_ABLATION_CSV = TABLE_DIR / "t8_finetune_mm_ablation.csv"
MM_FT_PRED_CSV = OUT_DIR / "q2_predictions_mmft.csv"
# t10 传统机器学习基线 / t11 模块级消融
T10_METRICS = OUT_DIR / "t10_baselines_metrics.json"
T10_SCENARIO_CSV = TABLE_DIR / "t10_baselines_scenarios.csv"
T11_METRICS = OUT_DIR / "t11_module_ablation_metrics.json"
T11_SCENARIO_CSV = TABLE_DIR / "t11_module_scenarios.csv"
T11_MATRIX_CSV = TABLE_DIR / "t11_module_matrix.csv"
T11_VARIANT_DIR = OUT_DIR / "variants"      # 各消融组的权重（G3/G4 复用已定稿权重，不重复存）
# t13 M3S 元采样训练（arXiv:2210.03428）：在现有缺失增强之上补 MAML 双层优化
M3S_CKPT = OUT_DIR / "mat_m3s.pt"
M3S_METRICS = OUT_DIR / "t13_m3s_metrics.json"
M3S_HISTORY_CSV = TABLE_DIR / "t13_m3s_history.csv"
M3S_ABLATION_CSV = TABLE_DIR / "t13_m3s_ablation.csv"
M3S_VS_MAIN_CSV = TABLE_DIR / "t13_m3s_vs_main.csv"
# t14 三档集成（冻特征主干 + t7 仅文本微调 + t8 多模态联合微调）
T14_METRICS = OUT_DIR / "t14_ensemble_metrics.json"
T14_CSV = TABLE_DIR / "t14_ensemble_metrics.csv"
# t17 变体实验（Self-MM 辅助头 / DLFR 重建）× 多种子：
#   t17_variant_gpu.py 逐 run 写入 <T17_OUT_DIR>/<variant>_s<seed>/
#     （metrics.json / history.csv / valid_pred.npz / a3_pred.npz / a3_pred.csv）
#   t17_aggregate.py 汇总该目录；t18_super_ensemble.py 读取其中的预测做种子集成。
# ⚠️ 这三者是同一条链，改目录时务必三处一致（统一由本常量供数）。
T17_OUT_DIR = _path("GMCM_T17_OUT", OUT_DIR / "t17_results_12s")
# t17 **6 种子档**（base/selfmm/dlfr/selfmm_dlfr 各 6 种子，种子 42~47）：
#   t17_significance.py（配对 bootstrap 显著性）与 t17_status.py 的输入/输出目录。
#   与上面的 12 种子档是两个不同数据集，勿混用（否则显著性结论会与已发布口径不一致）。
T17_SIG_OUT_DIR = _path("GMCM_T17_SIG_OUT", OUT_DIR / "t17_results")
T17_VARIANTS: Tuple[str, ...] = ("base", "selfmm", "dlfr", "selfmm_dlfr")
# t8 权重的云端回传兜底位置（本机未重跑 t8 时使用；正式位置见 MM_FT_CKPT）
MM_FT_CKPT_CLOUD = _path("GMCM_MM_FT_CKPT_CLOUD",
                         OUT_DIR / "cloud" / "final" / "q2" / "mat_mm_ft.pt")
# t8 消融矩阵的候选位置（t23 退化规律 / t24 错误归因读它）：
#   第 1 位＝本机重跑 t8 的产物，第 2 位＝云端回传副本（本机未重跑时的历史产物）。
# ⚠️ 读它请用 first_existing(*MM_FT_ABLATION_CANDIDATES)，不要写死云端路径。
MM_FT_ABLATION_CANDIDATES: Tuple[Path, ...] = (
    MM_FT_ABLATION_CSV,
    MM_FT_CKPT_CLOUD.parent / "tables" / "t8_finetune_mm_ablation.csv",
)
# t18 超级集成（t14 三档 + t17 变体种子集成）
T18_METRICS = OUT_DIR / "t18_super_ensemble_metrics.json"
T18_CSV = TABLE_DIR / "t18_super_ensemble_metrics.csv"
T18_FINAL_A3_CSV = OUT_DIR / "t18_final_a3_predictions.csv"
T18_FINAL_NPZ = OUT_DIR / "t18_final_valid_pred.npz"
# t15 M3S 多种子鲁棒性统计（32 组缺失条件 × N 种子 vs 主干）
T15_METRICS = OUT_DIR / "t15_m3s_seed_stats.json"
T15_CSV = TABLE_DIR / "t15_m3s_seed_robustness.csv"
LITERATURE_REF_CSV = TABLE_DIR / "t7_literature_reference.csv"   # 文献基准（只作位置参照）
# t6 补充分析（模态可用性 / 门控分化 / 按缺失严重度的错误率）
AVAILABILITY_CSV = TABLE_DIR / "t6_modality_availability.csv"
GATE_CURVE_CSV = TABLE_DIR / "t6_gate_vs_missing.csv"
SEVERITY_CSV = TABLE_DIR / "t6_error_by_severity.csv"
PROBE_CSV = TABLE_DIR / "t6_linear_probe.csv"
BASELINE_STATS_CSV = TABLE_DIR / "t1_baseline_stats.csv"
DETECT_STATS_CSV = TABLE_DIR / "t1_missing_detection.csv"
TEXT_VERIFY_CSV = TABLE_DIR / "t0_text_encoding_verify.csv"