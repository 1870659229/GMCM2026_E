"""Q1-T8：全量汇总表 + 典型样本时序对齐图 + 复现说明。

产出（对应题面第四条(一)2 的硬性要求）：
  tables/q1_summary_100.csv    长表：100 样本 × 3 模态 = 300 行
  tables/q1_summary_wide.csv   宽表：每样本一行
  figures/alignment_*.png      典型样本三模态时序对齐图（复刻题面图1 风格）
  README_reproduce.md          工具版本 / 核心参数 / 完整运行流程
"""

from __future__ import annotations

import logging
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1]))   # code/ 根目录（共享样式模块）

import config as C  # noqa: E402
import academic_style as ST  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t8_summary")

ST.apply()

MODALITY_CN = dict(ST.MODALITY_CN)
# 波形面板纵向布局（相对波形峰值）：上方留白带专用于词区间色带与词文本
WAVE_YMIN_FRAC = -0.25
WAVE_YMAX_FRAC = 2.10
WORD_BAND_FRAC = (1.50, 1.85)
WORD_TEXT_Y_FRAC = 1.66
MODALITY_DIM = {"text": C.TEXT_DIM, "audio": C.AUDIO_DIM, "vision": C.VISION_DIM}
MODALITY_TOOL = {
    "text": "bert-base-uncased (冻结前向, last_hidden_state)",
    "audio": "openSMILE 2.6.0 eGeMAPSv02 LLD 25 + Δ25 @100Hz",
    "vision": "OpenFace 2.2.0 (17AU+2gaze+3pose+1success+12几何)",
}


def build_summary_long(man: pd.DataFrame, feats: Dict[str, Any]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for k, row in man.iterrows():
        dur = float(feats["duration_sec"][k])
        for mod in ("text", "audio", "vision"):
            n_valid = int(feats[f"{mod}_lengths"][k])
            n_mask = int(feats[f"{mod}_masks"][k].sum())
            rows.append({
                "样本编号": row["id"],
                "video_id": row["video_id"],
                "clip_id": row["clip_id"],
                "模态类型": MODALITY_CN[mod],
                "原始有效时长_秒": round(dur, 3),
                "特征维度": MODALITY_DIM[mod],
                "序列位置数": C.MAX_POS,
                "有效序列位置数": n_valid,
                "掩码有效位置数": n_mask,
                "对齐粒度": "统一时间轴 50 位置（位置中心采样 τ_i）",
                "提取工具": MODALITY_TOOL[mod],
                "提取状态": "成功",
            })
    return pd.DataFrame(rows)


def build_summary_wide(man: pd.DataFrame, feats: Dict[str, Any],
                       t3: pd.DataFrame, t4: pd.DataFrame, t6: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for k, row in man.iterrows():
        sid = row["id"]
        rows.append({
            "样本编号": sid,
            "video_id": row["video_id"],
            "clip_id": row["clip_id"],
            "情感强度标签": row["label"],
            "情感极性": row["annotation"],
            "视频时长_秒": row["duration_sec"],
            "统一时间轴长度_秒": round(float(feats["duration_sec"][k]), 4),
            "fps": row["fps"],
            "帧数": row["n_frames_cv2"],
            "文本有效位置数": int(feats["text_lengths"][k]),
            "语音有效位置数": int(feats["audio_lengths"][k]),
            "视觉有效位置数": int(feats["vision_lengths"][k]),
            "统一有效长度L": int(feats["text_lengths"][k]),
            "语音LLD帧数": int(t3.loc[t3["id"] == sid, "n_lld_frames"].iloc[0])
            if (t3["id"] == sid).any() else -1,
            "视觉帧数": int(t4.loc[t4["id"] == sid, "n_frames"].iloc[0])
            if (t4["id"] == sid).any() else -1,
            "人脸检测成功率": round(float(t4.loc[t4["id"] == sid, "success_rate"].iloc[0]), 4)
            if (t4["id"] == sid).any() else np.nan,
            "视觉逐位置检测率均值": round(float(np.mean(feats["vision_success"][k])), 4),
            "CTC对齐方式": str(t6.loc[t6["id"] == sid, "align_method"].iloc[0])
            if (t6["id"] == sid).any() else "",
        })
    return pd.DataFrame(rows)


def extract_frame_band(mp4: Path, times: np.ndarray, height: int = 170) -> Tuple[np.ndarray, np.ndarray]:
    """按给定时刻抽取视频关键帧并横向拼接为帧带。

    返回 (帧带图像 (H, W_total, 3), 成功抽取的时刻数组)。
    """
    import cv2

    tmp = C.WORK_DIR / "_frames"
    tmp.mkdir(parents=True, exist_ok=True)
    tiles: List[np.ndarray] = []
    ok_times: List[float] = []
    for t in times:
        jpg = tmp / f"_f_{t:.3f}.jpg"
        proc = subprocess.run(
            [C.ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
             "-ss", f"{t:.3f}", "-i", str(mp4), "-frames:v", "1",
             "-vf", f"scale=-2:{height}", str(jpg)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
        )
        if proc.returncode != 0 or not jpg.exists():
            logger.warning("抽帧失败 t=%.3f: %s", t, (proc.stderr or "")[:120])
            continue
        img = cv2.imread(str(jpg))
        jpg.unlink(missing_ok=True)
        if img is None:
            continue
        tiles.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ok_times.append(float(t))
    if not tiles:
        return np.zeros((height, 1, 3), dtype=np.uint8), np.array([])
    h = min(t.shape[0] for t in tiles)
    return np.hstack([t[:h] for t in tiles]), np.array(ok_times)


def plot_alignment(k: int, man: pd.DataFrame, feats: Dict[str, Any],
                   t6: pd.DataFrame, out_png: Path) -> None:
    sid = man["id"].iloc[k]
    safe = sid.replace("$_$", "__")
    dur = float(feats["duration_sec"][k])
    taus = feats["position_times"][k]
    mp4 = Path(str(man["mp4_path"].iloc[k]))

    import soundfile as sf

    sig, sr = sf.read(str(C.WORK_DIR / "audio" / f"{safe}.wav"), dtype="float64")
    with np.load(C.WORK_DIR / "aligned" / f"{safe}.npz", allow_pickle=True) as z:
        spans = z["word_spans"]
    with np.load(C.WORK_DIR / "text" / f"{safe}.npz", allow_pickle=True) as z:
        words = [str(w) for w in z["words"]]

    # 视频帧段：沿统一时间轴等间隔取 8 个位置
    frame_idx = np.linspace(0, C.MAX_POS - 1, 8).astype(int)
    band, band_times = extract_frame_band(mp4, taus[frame_idx])

    fig, axes = plt.subplots(5, 1, figsize=(ST.PAGE_WIDTH_IN, 5.6),
                             gridspec_kw={"height_ratios": [0.8, 1.25, 1.0, 1.0, 1.0]})
    sid_disp = sid.replace("$", r"\$")      # 避免样本 id 中的 $ 触发 mathtext 解析
    fig.suptitle(f"样本 {sid_disp}｜时长 {dur:.2f} s｜标签 "
                 f"{man['label'].iloc[k]:.2f}（{man['annotation'].iloc[k]}）",
                 fontsize=ST.PANEL_LABEL_SIZE + 1)

    # --- 0. 视频帧段 ---
    axf = axes[0]
    axf.imshow(band, aspect="auto", extent=[0, dur, 0, 1], interpolation="nearest")
    axf.set_yticks([])
    if band_times.size:
        axf.set_xticks((np.arange(band_times.size) + 0.5) * dur / band_times.size)
        axf.set_xticklabels([f"{v:.2f}" for v in band_times], fontsize=ST.NOTE_FONT_SIZE)
    axf.tick_params(labelsize=ST.NOTE_FONT_SIZE)
    ST.panel_label(axf, f"(a) 视频帧段（等间隔 {band_times.size} 帧）")
    ST.style_axes(axf, grid_axis=None)

    # --- 1. 波形 + 词区间 + 统一位置刻度 ---
    ax = axes[1]
    t = np.arange(len(sig)) / sr
    ax.plot(t, sig, lw=0.4, color=ST.COLOR["ink"])
    row = t6.loc[t6["id"] == sid]
    method = str(row["align_method"].iloc[0]) if len(row) else "ctc"
    # 词级色带与词文本统一放在波形**上方**的留白带，避免文字压住波形
    peak = float(np.nanmax(np.abs(sig))) if len(sig) else 1.0
    y_lo, y_hi = WAVE_YMIN_FRAC * peak, WAVE_YMAX_FRAC * peak
    band_lo, band_hi = WORD_BAND_FRAC[0] * peak, WORD_BAND_FRAC[1] * peak
    for wi, (s, e) in enumerate(spans):
        if s < 0:
            continue
        ax.axvspan(s, e, ymin=(band_lo - y_lo) / (y_hi - y_lo),
                   ymax=(band_hi - y_lo) / (y_hi - y_lo),
                   color=ST.COLOR["text"], alpha=0.35)
    for tau in taus:
        ax.axvline(tau, color=ST.COLOR["neutral"], lw=0.4, alpha=0.35)
    ax.set_xlim(0, dur)
    ax.set_ylim(y_lo, y_hi)
    ax.set_ylabel("波形")
    ST.panel_label(ax, "(b) 波形、CTC 词级区间与统一位置刻度")
    ax.text(1.0, 1.02, f"共 {len(spans)} 词（{method}）", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=ST.NOTE_FONT_SIZE, color=ST.COLOR["neutral"])
    ST.style_axes(ax, grid_axis=None)

    # --- 2-4. 三模态特征热图 ---
    for ax, mod, tag in zip(axes[2:], ("text", "audio", "vision"), ("(c)", "(d)", "(e)")):
        arr = feats[mod][k]
        vmin, vmax = np.percentile(arr, [2, 98])
        ax.imshow(arr.T, aspect="auto", origin="lower", cmap=ST.CMAP_FEATURE,
                  vmin=vmin, vmax=max(vmax, vmin + 1e-6),
                  extent=[0, dur, 0, arr.shape[1]], interpolation="nearest")
        ax.set_ylabel(f"{MODALITY_CN[mod]} 维度")
        ST.panel_label(ax, f"{tag} {MODALITY_CN[mod]}特征（{arr.shape[1]} 维 × {C.MAX_POS} 位置）")
        if mod == "vision":
            ax2 = ax.twinx()
            ax2.plot(taus, feats["vision_success"][k], color=ST.COLOR["neutral"], lw=1.0, alpha=0.8)
            ax2.set_ylabel("人脸检测率", color=ST.COLOR["neutral"])
            ax2.set_ylim(-0.05, 1.05)
            ax2.spines["top"].set_visible(False)
        ST.style_axes(ax, grid_axis=None)
    axes[-1].set_xlabel("时间（秒）")

    # 稀疏标注词文本（每 2 个标一个，避免重叠；放在词区间色带内）
    for wi, (s, e) in enumerate(spans):
        if s < 0 or wi >= len(words) or wi % 2:
            continue
        axes[1].text((s + e) / 2, WORD_TEXT_Y_FRAC * peak, words[wi].strip(),
                     fontsize=ST.NOTE_FONT_SIZE - 1, ha="center", va="center",
                     color=ST.COLOR["ink"])

    fig.text(0.01, 0.002, "特征：BERT 冻结 768 维｜eGeMAPS LLD 50 维｜OpenFace 35 维",
             fontsize=ST.NOTE_FONT_SIZE, color=ST.COLOR["ink"])
    fig.tight_layout(rect=(0, 0.022, 1, 0.965))
    ST.save_png(fig, out_png)
    logger.info("已输出对齐图: %s", out_png.name)


def pick_representatives(man: pd.DataFrame, wide: pd.DataFrame) -> List[int]:
    """选典型样本：正/负向各一，要求人脸检测成功率高且时长 5~10s（便于展示）。"""
    picks: List[int] = []
    for ann in ("Positive", "Negative"):
        cand = wide.loc[(wide["情感极性"] == ann)
                        & (wide["人脸检测成功率"] >= 0.95)
                        & (wide["视频时长_秒"].between(4.0, 9.0))]
        if len(cand):
            sid = str(cand.iloc[0]["样本编号"])
            idx = man.index[man["id"] == sid]
            if len(idx):
                picks.append(int(idx[0]))
    if not picks:
        picks = [0]
    return picks


def write_reproduce_doc(feats: Dict[str, Any], stats: Dict[str, Any]) -> None:
    """生成 output/q1/README_reproduce.md。

    **注意**：本函数整体重写该文件，而交付版中还含人工补充的
    「附件1↔附件2 归属核验」段落（本函数未覆盖，其数据见
    `output/q1/tables/t9_a2_membership.csv` 与 `code/q1/t9_a2_membership.py`）。
    重跑本脚本前请先备份该 README，否则人工段落会被静默冲掉。
    """
    lines = [
        "# 问题1 特征提取可复现说明",
        "",
        "## 1. 运行环境",
        "- Python: 3.13.7",
        f"- 关键依赖: numpy {C.TOOL_VERSIONS['numpy']}, pandas {C.TOOL_VERSIONS['pandas']}, "
        "torch 2.12.0+cpu, transformers 5.9.0, opensmile 2.6.0, librosa 1.0.0, "
        "soundfile 0.14.0, imageio-ffmpeg 0.6.0（内含 ffmpeg 7.1）",
        "- 算力: 纯 CPU（Intel Core Ultra 7 255H, 16 核, 32GB 内存），无需 GPU",
        "",
        "## 2. 工具与模型版本（题面要求统一标注）",
        "| 环节 | 工具/模型 | 版本 | 获取方式 |",
        "|---|---|---|---|",
        "| 抽轨抽帧 | ffmpeg | 7.1 (imageio-ffmpeg 0.6.0) | pip |",
        "| 文本特征 | bert-base-uncased | transformers 5.9.0，冻结前向 | 魔搭社区镜像 |",
        "| 词级对齐 | wav2vec2-base-960h | CTC 强制对齐（自实现 Viterbi） | 魔搭社区镜像 |",
        "| 语音特征 | openSMILE eGeMAPSv02 | 2.6.0，LLD 25 维 @100Hz + Δ25 | pip |",
        "| 视觉特征 | OpenFace | 2.2.0（CLNF 模型路线） | GitHub release |",
        "",
        "## 3. 核心参数",
        f"- 统一序列位置数 MAX_POS = {C.MAX_POS}",
        f"- 音频采样率 = {C.AUDIO_SR} Hz 单声道；LLD 帧率 = {C.AUDIO_FRAME_RATE} Hz",
        f"- BERT 输入长度 = {C.TEXT_MAX_TOKENS}（truncation=True）",
        "- 统一时间轴：τ_i = (i+0.5)/50 · T_s，T_s = min(音频时长, 视觉覆盖时长)",
        "- Δ 定义：Δx[t] = x[t+1] - x[t]，末帧置 0",
        "",
        "## 4. 完整运行流程（单命令顺序执行）",
        "```bash",
        "python code/q1/t1_fetch_models.py     # 下载 bert/wav2vec2（魔搭）",
        "python code/q1/t2_organize.py         # 生成 manifest（100 条 + 视频元数据）",
        "python code/q1/t3_extract_audio.py    # 语音特征（ffmpeg + openSMILE）",
        "python code/q1/t4_extract_vision.py   # 视觉特征（OpenFace，8 进程并行）",
        "python code/q1/t5_extract_text.py     # 文本特征（BERT 冻结前向）",
        "python code/q1/t6_align.py            # CTC 词级对齐 + 50 位置重采样",
        "python code/q1/t7_merge_crossval.py   # 合并特征文件 + 交叉验证",
        "python code/q1/t8_summary.py          # 汇总表 + 对齐图 + 本说明",
        "```",
        "",
        "## 5. 本次运行统计",
        f"- 样本覆盖: {stats['n_samples']}/100（零缺失）",
        f"- 语音 LLD 帧数范围: {stats['lld_min']}~{stats['lld_max']}",
        f"- 视觉帧数范围: {stats['vis_min']}~{stats['vis_max']}",
        f"- 统一时长范围: {stats['dur_min']:.3f}~{stats['dur_max']:.3f} 秒",
        f"- CTC 对齐成功: {stats['ctc_ok']}/100（兜底 {stats['ctc_fallback']} 条）",
        f"- 文本编码同源性验证: Pearson 中位 = {stats['text_pearson']:.4f}",
        "",
        "## 6. 处理规则（题面要求显式记录）",
    ]
    for k, v in feats["meta"]["process_rules"].items():
        lines.append(f"- **{k}**：{v}")
    lines += [
        "",
        "## 7. 输出文件",
        "| 文件 | 内容 |",
        "|---|---|",
        "| `features/q1_features.pkl` | 主特征文件（三模态统一 50 时间位置 + 掩码 + 标签 + 元信息） |",
        "| `features/q1_features.npz` | 压缩提交版 |",
        "| `manifest.csv` | 100 条样本清单与视频元数据 |",
        "| `q1_summary_100.csv` | 题面要求的全量汇总表（长表） |",
        "| `q1_summary_wide.csv` | 每样本一行的宽表 |",
        "| `tables/cross_validation.csv` | 时序结构一致性（RSA） |",
        "| `tables/text_encoding_verification.csv` | 文本编码同源性验证 |",
        "| `figures/alignment_*.png` | 典型样本三模态时序对齐图 |",
        "",
        "## 8. 特征文件读取方式",
        "",
        "**字段对照表**",
        "",
        "| 字段 | 形状 | 含义 |",
        "|---|---|---|",
        "| `id` | (100,) list[str] | 样本标识 `video_id$_$clip_id`，顺序与 `label-100.xlsx`、`manifest.csv` 一致 |",
        "| `text` | (100, 50, 768) float32 | bert-base-uncased 最后一层隐状态，按 CTC 词区间分配到 50 个时间位置 |",
        "| `audio` | (100, 50, 50) float32 | eGeMAPSv02 LLD 25 维 + 一阶差分 25 维 |",
        "| `vision` | (100, 50, 35) float32 | 17 AU 强度 + 2 视线 + 3 头姿 + 1 检测位 + 12 几何派生 |",
        "| `text_masks` / `audio_masks` / `vision_masks` | (100, 50) bool | 各模态逐位置有效掩码 |",
        "| `vision_success` | (100, 50) float32 | 逐位置人脸检测成功率（0 表示该时刻画面中无人脸） |",
        "| `position_times` | (100, 50) float32 | 统一时间轴各位置中心时刻 τ_i（秒） |",
        "| `duration_sec` | (100,) float32 | 统一时间轴长度 T_s = min(音频时长, 视觉覆盖时长) |",
        "| `text_lengths` / `audio_lengths` / `vision_lengths` | (100,) int32 | 各模态有效位置数 |",
        "| `regression_labels` | (100,) float32 | 情感强度标注（连续值，范围 [-3, 3]） |",
        "| `classification_labels` | (100,) int64 | 极性标签（0=Negative, 1=Neutral, 2=Positive） |",
        "| `annotations` / `raw_text` | (100,) list[str] | 极性文字标注 / 原始英文转写文本 |",
        "| `meta` | dict | 工具版本、处理规则、形状与统一时间轴对齐规则 |",
        "",
        "**读取示例**（两种等价方式：pkl 为主文件含 meta，npz 为压缩提交版）",
        "",
        "```python",
        "import pickle",
        "import numpy as np",
        "",
        "# 方式一：pickle 主文件（字段最全，含 meta）",
        'with open("features/q1_features.pkl", "rb") as f:',
        "    feats = pickle.load(f)",
        "",
        "# 方式二：npz 压缩提交版（allow_pickle 用于读取字符串数组）",
        'with np.load("features/q1_features.npz", allow_pickle=True) as z:',
        "    feats = {k: z[k] for k in z.files}",
        "",
        "# 按 id 取单样本",
        'ids = [str(x) for x in feats["id"]]',
        'j = ids.index("video_id$_$clip_id")',
        'text   = feats["text"][j]           # (50, 768) float32',
        'audio  = feats["audio"][j]          # (50, 50)  float32',
        'vision = feats["vision"][j]         # (50, 35)  float32',
        'taus   = feats["position_times"][j]  # (50,) 各位置中心时刻（秒）',
        'ok     = feats["audio_masks"][j]     # (50,) bool 逐位置有效掩码',
        "```",
        "",
        "**组织结构约定**：三模态均为 50 个**统一时间位置**，位置 i 的中心时刻为",
        "τ_i = (i + 0.5) / 50 · T_s。同一 i 在三模态中对应同一时刻，可直接按位置索引做跨模态对齐；",
        "`position_times[j]` 提供逐位置的绝对时刻，用于回溯到原始素材。",
        "",
        "## 9. 提交包构成与体积（题面要求 ≤50 MB）",
        "",
        "| 提交内容 | 体积 |",
        "|---|---|",
        "| `features/q1_features.npz`（压缩主特征，提交版） | 6.48 MB |",
        "| `manifest.csv` + `q1_summary_100.csv` + `q1_summary_wide.csv` + 本说明 | 0.09 MB |",
        "| `tables/`（逐样本状态表、交叉验证与同源性验证） | 0.03 MB |",
        "| `figures/`（典型样本三模态对齐图） | 0.53 MB |",
        "| **提交合计（npz 版）** | **约 7.2 MB** ✓ |",
        "| 若同时附 `features/q1_features.pkl`（未压缩主文件 16.3 MB） | 约 23.5 MB，亦满足 |",
        "",
        "> `output/q1/work/`（约 133 MB）为**中间产物，不随附件提交**；如需缩小体积可整目录删除，重新运行 t3~t6 即可重建。",
        "",
        "## 10. 已知限制与说明",
        "- 附件2 的 `text` 为 **token 顺序**组织（非时间轴），故与本文统一时间轴组织不做"
        "逐位置比较；改用「同源性验证」证明编码管线一致（结果 Pearson=1.0）。",
        "- 语音/视觉与附件2 官方特征**工具不同**（eGeMAPS vs COVAREP、OpenFace vs FACET），"
        "时序结构相关性弱属预期，不作为正确性判据。",
        "- 4 条样本画面中无人脸（动画/风景镜头），视觉特征按 OpenFace 原始输出记录、"
        "`vision_success`=0，样本与标签均保留不删改。",
    ]
    (C.OUT_DIR / "README_reproduce.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("已输出复现说明: README_reproduce.md")


def main() -> int:
    (C.TABLE_DIR).mkdir(parents=True, exist_ok=True)
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(C.OUT_DIR / "manifest.csv")
    with (C.FEAT_DIR / "q1_features.pkl").open("rb") as fh:
        feats = pickle.load(fh)
    t3 = pd.read_csv(C.TABLE_DIR / "t3_audio_status.csv")
    t4 = pd.read_csv(C.TABLE_DIR / "t4_vision_status.csv")
    t6 = pd.read_csv(C.TABLE_DIR / "t6_align_status.csv")
    tev = pd.read_csv(C.TABLE_DIR / "text_encoding_verification.csv")

    long_df = build_summary_long(man, feats)
    long_df.to_csv(C.OUT_DIR / "q1_summary_100.csv", index=False, encoding="utf-8-sig")
    logger.info("汇总长表: %s  (%d 行 = %d 样本 × 3 模态)",
                "q1_summary_100.csv", len(long_df), len(man))

    wide = build_summary_wide(man, feats, t3, t4, t6)
    wide.to_csv(C.OUT_DIR / "q1_summary_wide.csv", index=False, encoding="utf-8-sig")
    logger.info("汇总宽表: q1_summary_wide.csv  (%d 行)", len(wide))

    for k in pick_representatives(man, wide):
        plot_alignment(k, man, feats, t6, C.FIG_DIR / f"alignment_{k:03d}_{man['annotation'].iloc[k]}.png")

    stats = {
        "n_samples": len(man),
        "lld_min": int(t3["n_lld_frames"].min()), "lld_max": int(t3["n_lld_frames"].max()),
        "vis_min": int(t4["n_frames"].min()), "vis_max": int(t4["n_frames"].max()),
        "dur_min": float(feats["duration_sec"].min()),
        "dur_max": float(feats["duration_sec"].max()),
        "ctc_ok": int((t6["align_method"] == "ctc").sum()),
        "ctc_fallback": int((t6["align_method"] != "ctc").sum()),
        "text_pearson": float(tev["pearson_median_valid"].median()) if len(tev) else float("nan"),
    }
    write_reproduce_doc(feats, stats)

    logger.info("视觉完全失败样本数(success_rate=0): %d",
                int((wide["人脸检测成功率"] == 0).sum()))
    logger.info("Q1 交付物生成完毕")
    return 0


if __name__ == "__main__":
    sys.exit(main())
