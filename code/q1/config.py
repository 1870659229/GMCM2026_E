"""Q1 全局常量与路径配置。

所有硬编码数值集中于此，供 t2~t8 各步骤统一引用。

路径可用环境变量覆盖，便于同一套代码在本地与云端 GPU 实例上运行
（与 `code/q2/config.py` 同款机制）：
  GMCM_ROOT / GMCM_DATA_DIR / GMCM_TOOLS / GMCM_MODELS / GMCM_OUT1
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple


def _path(env_key: str, default: Path) -> Path:
    """环境变量优先的路径解析；未设置时回落到本机默认路径。"""
    raw = os.environ.get(env_key)
    return Path(raw) if raw else default


# ---------------------------------------------------------------- 路径
ROOT = _path("GMCM_ROOT", Path(r"d:/py_project/GMCM2026_E"))
DATA_DIR = _path("GMCM_DATA_DIR", ROOT / "E题" / "E题数据")
A1_DIR = DATA_DIR / "附件1-数据集原始多模态样本"
A2_DIR = DATA_DIR / "附件2-数据集特征文件"
# 附件3/附件4 为 Q2（模态缺失）、Q3（可解释）的专项测试集，Q1 不使用，预留
A3_DIR = DATA_DIR / "附件3-模态缺失特征样本"
A4_DIR = DATA_DIR / "附件4-可解释专项视频样本与特征文件" / "附件4-可解释专项视频样本与特征文件"

LABEL_100 = A1_DIR / "MOSEI数据集部分原始视频-100条" / "label-100.xlsx"
A2_LABEL = A2_DIR / "label.xlsx"
A2_ALIGNED = A2_DIR / "aligned_50.pkl"

TOOLS_DIR = _path("GMCM_TOOLS", ROOT / "tools")
MODELS_DIR = _path("GMCM_MODELS", ROOT / "models")
OUT_DIR = _path("GMCM_OUT1", ROOT / "output" / "q1")
FEAT_DIR = OUT_DIR / "features"
TABLE_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"
WORK_DIR = OUT_DIR / "work"          # 中间产物（抽轨/抽帧/OpenFace CSV）

OPENFACE_DIR = TOOLS_DIR / "OpenFace_2.2.0_win_x64"
OPENFACE_EXE = OPENFACE_DIR / "FeatureExtraction.exe"
BERT_DIR = MODELS_DIR / "bert-base-uncased"
WAV2VEC_DIR = MODELS_DIR / "wav2vec2-base-960h"

# ---------------------------------------------------------------- 序列组织
MAX_POS = 50                 # 统一序列位置数（与附件2 aligned_50 一致）
AUDIO_FRAME_RATE = 100       # eGeMAPSv02 LLD 帧率 (Hz)，sma3 = 10ms 帧移
AUDIO_SR = 16000             # 音频重采样目标采样率
TEXT_MAX_TOKENS = 50         # BERT 输入长度（与附件2 text_bert 的 50 位置一致）

# ---------------------------------------------------------------- 维度
TEXT_DIM = 768               # bert-base-uncased hidden size
AUDIO_LLD_DIM = 25           # eGeMAPSv02 LLD 原始维度（实测）
AUDIO_DIM = 2 * AUDIO_LLD_DIM  # LLD 25 + Δ 25 = 50
VISION_AU_DIM = 17
VISION_GAZE_DIM = 2
VISION_POSE_DIM = 3
VISION_SUCCESS_DIM = 1
VISION_GEOM_DIM = 12
VISION_DIM = (VISION_AU_DIM + VISION_GAZE_DIM + VISION_POSE_DIM
              + VISION_SUCCESS_DIM + VISION_GEOM_DIM)      # = 35

# ---------------------------------------------------------------- 特征列定义
# 17 个 AU 强度（OpenFace 输出列名）
AU_COLUMNS: List[str] = [
    "AU01_r", "AU02_r", "AU04_r", "AU05_r", "AU06_r", "AU07_r", "AU09_r",
    "AU10_r", "AU12_r", "AU14_r", "AU15_r", "AU17_r", "AU20_r", "AU23_r",
    "AU25_r", "AU26_r", "AU45_r",
]
GAZE_COLUMNS: List[str] = ["gaze_angle_x", "gaze_angle_y"]
POSE_COLUMNS: List[str] = ["pose_Rx", "pose_Ry", "pose_Rz"]
SUCCESS_COLUMN = "success"

# 12 维几何派生量：由 68 点 2D landmark 派生，均以瞳间距归一化
GEOM_NAMES: List[str] = [
    "eye_open_l", "eye_open_r",                  # 左右眼开度（眼高/眼宽）
    "brow_h_l_in", "brow_h_l_mid", "brow_h_l_out",   # 左眉高（内/中/外）
    "brow_h_r_in", "brow_h_r_mid", "brow_h_r_out",   # 右眉高（内/中/外）
    "mouth_corner_dist",                          # 嘴角间距
    "lip_gap",                                    # 上下唇间距
    "mouth_width",                                # 嘴宽
    "face_ratio",                                 # 面部长宽比
]

def ffmpeg_exe() -> str:
    """返回 imageio-ffmpeg 自带的 ffmpeg 可执行文件路径（t2/t3 共用）。"""
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


# 68 点 landmark 关键索引（iBUG 300-W 标准）
LM_LEFT_EYE: Tuple[int, ...] = (36, 37, 38, 39, 40, 41)
LM_RIGHT_EYE: Tuple[int, ...] = (42, 43, 44, 45, 46, 47)
LM_LEFT_BROW: Tuple[int, ...] = (17, 19, 21, 22, 24, 26)
LM_RIGHT_BROW: Tuple[int, ...] = (18, 20, 23, 25, 27)
LM_MOUTH: Tuple[int, ...] = (48, 54, 51, 57)
LM_NOSE_TIP = 30
LM_CHIN = 8
LM_FACE_LEFT = 0
LM_FACE_RIGHT = 16

# ---------------------------------------------------------------- 工具与版本（论文可复现性要求）
TOOL_VERSIONS: Dict[str, str] = {
    "ffmpeg": "7.1 (imageio-ffmpeg 0.6.0)",
    "opensmile": "2.6.0 / eGeMAPSv02 LLD @100Hz",
    "openface": "2.2.0 (CLNF 模型路线)",
    "bert": "bert-base-uncased (transformers 5.9.0, 冻结前向)",
    "wav2vec2": "wav2vec2-base-960h (CTC 强制对齐)",
    "numpy": "2.4.4",
    "pandas": "2.3.3",
}

# ---------------------------------------------------------------- 处理规则（题面要求显式记录）
PROCESS_RULES: Dict[str, str] = {
    "极短片段": "有效时长 < 1s 或词元数 < 3 的样本保留原样本，特征照常提取，不足 50 位置零填充，处理日志记录",
    "样本完整性": "不增删改任何样本与标签；所有 100 条样本均产出特征，不做丢弃",
    "填充规则": "位置 i >= 有效长度 L 时全零填充，且掩码 mask=0（与附件2 aligned_50 零填充规则一致）",
    "静音段处理": "无词元覆盖的位置取时间最近词元的 BERT 特征，mask=1（静音信息由语音模态表达）",
    "人脸检测失败": "该帧视觉特征按 OpenFace 原始输出保留，success 列如实记录（0 表示检测失败）",
    "有效长度": "统一有效长度 L = min(L_txt, L_aud, L_vis)，各模态掩码独立记录",
    "对齐失败兜底": "CTC 对齐失败样本按词序均匀线性分配时间区间，并在日志中标记",
}
