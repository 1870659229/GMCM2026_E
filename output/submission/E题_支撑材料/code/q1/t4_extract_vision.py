"""Q1-T4：视觉模态特征提取（OpenFace 2.2.0 CLNF 路线，35 维）。

35 维构成：
  17 AU 强度 + 2 gaze_angle + 3 pose_R + 1 success + 12 几何派生（瞳距归一化）
  其中几何派生量由 68 点 2D landmark 计算，用于补充 AU 之外的表情几何信息。

输出：output/q1/work/vision/<sample>.npz（feats/times/success_rate）
      output/q1/tables/t4_vision_status.csv
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t4_extract_vision")

OPENFACE_TIMEOUT = 600
# OpenFace(CLNF) 为 CPU 单线程计算，按物理核数并行；留 2 核给系统与 I/O
MAX_WORKERS = max(1, min(8, (os.cpu_count() or 4) - 2))


def lm_xy(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """抽取 68 点 2D landmark 坐标，返回 (X, Y)，形状均为 (T, 68)。"""
    xs = np.column_stack([df[f"x_{i}"].to_numpy(dtype=np.float64) for i in range(68)])
    ys = np.column_stack([df[f"y_{i}"].to_numpy(dtype=np.float64) for i in range(68)])
    return xs, ys


def dist(xs: np.ndarray, ys: np.ndarray, i: int, j: int) -> np.ndarray:
    return np.hypot(xs[:, i] - xs[:, j], ys[:, i] - ys[:, j])


def eye_openness(xs: np.ndarray, ys: np.ndarray, idx: Tuple[int, ...]) -> np.ndarray:
    """眼开度 = 上下眼睑平均间距 / 眼角间距（尺度无关）。"""
    vertical = (dist(xs, ys, idx[1], idx[5]) + dist(xs, ys, idx[2], idx[4])) / 2.0
    horizontal = dist(xs, ys, idx[0], idx[3])
    return vertical / np.maximum(horizontal, 1e-6)


def brow_heights(xs: np.ndarray, ys: np.ndarray) -> List[np.ndarray]:
    """眉毛相对眼睛的归一化高度，依次为 内/中/外 三点（左眉 3 项 + 右眉 3 项）。"""
    left_eye_y = ys[:, list(C.LM_LEFT_EYE)].mean(axis=1)
    right_eye_y = ys[:, list(C.LM_RIGHT_EYE)].mean(axis=1)
    scale = dist(xs, ys, C.LM_LEFT_EYE[0], C.LM_RIGHT_EYE[3])
    out = []
    for lm in (C.LM_LEFT_BROW[0], C.LM_LEFT_BROW[2], C.LM_LEFT_BROW[5]):
        out.append((left_eye_y - ys[:, lm]) / np.maximum(scale, 1e-6))
    for lm in (C.LM_RIGHT_BROW[0], C.LM_RIGHT_BROW[2], C.LM_RIGHT_BROW[4]):
        out.append((right_eye_y - ys[:, lm]) / np.maximum(scale, 1e-6))
    return out


def geometry_features(df: pd.DataFrame) -> np.ndarray:
    """12 维几何派生量，均以瞳距归一化以消除尺度/距离影响。"""
    xs, ys = lm_xy(df)
    interocular = np.maximum(dist(xs, ys, C.LM_LEFT_EYE[0], C.LM_RIGHT_EYE[3]), 1e-6)
    cols: List[np.ndarray] = [
        eye_openness(xs, ys, C.LM_LEFT_EYE),
        eye_openness(xs, ys, C.LM_RIGHT_EYE),
    ]
    cols.extend(brow_heights(xs, ys))
    cols.append(dist(xs, ys, C.LM_MOUTH[0], C.LM_MOUTH[1]) / interocular)   # 嘴角间距
    cols.append(dist(xs, ys, C.LM_MOUTH[2], C.LM_MOUTH[3]) / interocular)   # 上下唇间距
    mouth_w = dist(xs, ys, 48, 54)
    cols.append(mouth_w / interocular)                                      # 嘴宽
    face_h = np.hypot(xs[:, C.LM_CHIN] - xs[:, C.LM_NOSE_TIP],
                      ys[:, C.LM_CHIN] - ys[:, C.LM_NOSE_TIP])
    face_w = dist(xs, ys, C.LM_FACE_LEFT, C.LM_FACE_RIGHT)
    cols.append(face_h / np.maximum(face_w, 1e-6))                          # 面部长宽比
    feats = np.column_stack(cols).astype(np.float32)
    if feats.shape[1] != len(C.GEOM_NAMES):
        raise ValueError(f"几何派生维度 {feats.shape[1]} != 命名维度 {len(C.GEOM_NAMES)}")
    return feats


def run_openface(sample: Dict[str, Any]) -> Tuple[Path, float]:
    """调用 FeatureExtraction 输出逐帧 CSV，返回 (csv路径, 耗时秒)。"""
    sid = sample["id"]
    safe = sid.replace("$_$", "__")
    csv_path = C.WORK_DIR / "openface" / f"{safe}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # 限制单个 OpenFace 进程的底层线程数，避免多进程并行时线程超订
    env = dict(os.environ)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[var] = "1"
    proc = subprocess.run(
        [str(C.OPENFACE_EXE),
         "-f", str(sample["mp4_path"]),
         "-mloc", "model/main_clnf_general.txt",
         "-of", str(csv_path),
         "-aus", "-pose", "-gaze", "-2Dfp", "-q"],
        cwd=str(C.OPENFACE_DIR), env=env,
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=OPENFACE_TIMEOUT,
    )
    elapsed = time.time() - t0
    if proc.returncode != 0 or not csv_path.exists():
        raise RuntimeError(
            f"OpenFace 失败 rc={proc.returncode}: {(proc.stderr or '')[-300:]}")
    return csv_path, elapsed


def parse_openface_csv(csv_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CSV → (feats (T,35), times (T,), success (T,))。"""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    need = C.AU_COLUMNS + C.GAZE_COLUMNS + C.POSE_COLUMNS + [C.SUCCESS_COLUMN]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise KeyError(f"OpenFace 输出缺少列: {missing}")
    base = df[need].to_numpy(dtype=np.float64)
    geom = geometry_features(df).astype(np.float64)
    feats = np.column_stack([base, geom])
    if feats.shape[1] != C.VISION_DIM:
        raise ValueError(f"视觉维度 {feats.shape[1]} != {C.VISION_DIM}")
    times = df["timestamp"].to_numpy(dtype=np.float64) if "timestamp" in df.columns else \
        np.arange(len(df), dtype=np.float64)
    success = df[C.SUCCESS_COLUMN].to_numpy(dtype=np.int8)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats.astype(np.float32), times, success


def extract_one(sample: Dict[str, Any]) -> Dict[str, Any]:
    sid = sample["id"]
    safe = sid.replace("$_$", "__")
    rec: Dict[str, Any] = {"id": sid, "status": "ok", "n_frames": -1,
                           "success_rate": np.nan, "fps_eff": np.nan,
                           "openface_sec": np.nan, "error": ""}
    try:
        csv_path, elapsed = run_openface(sample)
        rec["openface_sec"] = round(elapsed, 2)
        feats, times, success = parse_openface_csv(csv_path)
        rec["n_frames"] = int(feats.shape[0])
        rec["success_rate"] = round(float(success.mean()), 4)
        if feats.shape[0] > 1:
            rec["fps_eff"] = round(float(1.0 / np.median(np.diff(times))), 3)
        np.savez_compressed(C.WORK_DIR / "vision" / f"{safe}.npz",
                            feats=feats, times=times, success=success)
    except (RuntimeError, OSError, ValueError, KeyError) as e:
        rec["status"] = "error"
        rec["error"] = f"{type(e).__name__}: {e}"
        logger.error("[失败] %s: %s", sid, rec["error"], exc_info=True)
    return rec


def main() -> int:
    for d in (C.WORK_DIR / "vision", C.TABLE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    if not C.OPENFACE_EXE.exists():
        logger.error("未找到 OpenFace: %s", C.OPENFACE_EXE)
        return 1
    man = pd.read_csv(C.OUT_DIR / "manifest.csv")
    rows = [r for _, r in man.iterrows()]
    logger.info("开始视觉提取: %d 条（OpenFace CLNF 路线，%d 进程并行）", len(rows), MAX_WORKERS)

    records: List[Dict[str, Any]] = []
    t_all = time.time()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for i, rec in enumerate(pool.map(extract_one, rows, chunksize=1), 1):
            records.append(rec)
            if i % 10 == 0 or i == len(rows):
                el = time.time() - t_all
                logger.info("进度 %d/%d  已用 %.1fs  预计剩余 %.1fs",
                            i, len(rows), el, el / i * (len(rows) - i))

    st = pd.DataFrame(records)
    st.to_csv(C.TABLE_DIR / "t4_vision_status.csv", index=False, encoding="utf-8-sig")
    ok = int((st["status"] == "ok").sum())
    logger.info("视觉提取完成 %d/%d，总耗时 %.1fs", ok, len(st), time.time() - t_all)
    if ok:
        s = st.loc[st["status"] == "ok"]
        logger.info("帧数: min=%d 中位=%.0f max=%d", s["n_frames"].min(),
                    s["n_frames"].median(), s["n_frames"].max())
        logger.info("人脸检测成功率: min=%.3f 中位=%.3f",
                    s["success_rate"].min(), s["success_rate"].median())
    if ok < len(st):
        logger.error("失败样本:\n%s", st.loc[st["status"] != "ok", ["id", "error"]].to_string(index=False))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
