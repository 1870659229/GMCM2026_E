"""Q2-T31 容量档位消融：检验 1.36M 参数（d_model=128 + 1 层编码器）是否为瓶颈。

**回答的问题**（`TECHNICAL_REPORT.md` §3.3 的明文开口项，结论见 §3.6）：
"维度与层数为方案初值→实现取值的显式降档"——降档是否损失了性能？
同时回应 `LITERATURE_BENCHMARK_SURVEY.md` 列出的差距之一：MulT/MISA 量级更大且多层。

**三个档位**（全部为 G4 式完整主干：缺失嵌入 + 动态门控 + 掩码训练，同注入标定同超参）：

| 组 | d_model | 编码层数 | heads | 参数量（约） | 说明 |
|---|---|---|---|---|---|
| `CAP_64L1`  | 64  | 1 | 4 | 0.45M | 降档：检验"降容量是否伤性能" |
| `CAP_128L1` | 128 | 1 | 4 | 1.36M | **现役配置**（权重直接复用 G4，不重训） |
| `CAP_256L2` | 256 | 2 | 8 | 5.4M  | 升档：MulT/MISA 量级 |

heads 取 `max(4, d_model // 32)`（每头 32 维），与现役 128/4=32 一致。

**统计口径**：3 种子 × 配对 bootstrap（复用 t29 的机制）；npz/csv 格式与 t28 一致，
`t29` 自动装载并追加两组对照 `cap_up = CAP_256L2 − CAP_128L1`、`cap_down = CAP_128L1 − CAP_64L1`。

产出：output/q2/t31_capacity/<arm>_s<seed>.{npz,csv}、meta_s<seed>.json
运行：GMCM_SEED=42 python code/q2/t31_capacity_ablation.py [--arms CAP_64L1,CAP_256L2] [--smoke]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import t1_missing as M  # noqa: E402
import t3_smoke as S  # noqa: E402
import t5_full as F  # noqa: E402
from t0_data import a2_split_to_arrays, load_a2, load_a3_aligned  # noqa: E402
from t28_module_ablation_seeds import build_conditions, EVAL_SEED_OFFSET, CANONICAL_SEED  # noqa: E402
from t2_mat import MAT, count_params  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t31_capacity")

RESULT_DIR = C.OUT_DIR / "t31_capacity"
# (组名, d_model, n_layers, 说明)
CAP_ARMS: Tuple[Tuple[str, int, int, str], ...] = (
    ("CAP_64L1", 64, 1, "降档：0.45M"),
    ("CAP_128L1", 128, 1, "现役配置：1.36M（=G4）"),
    ("CAP_256L2", 256, 2, "升档：MulT/MISA 量级 5.4M"),
)


def n_heads_for(d_model: int) -> int:
    """每头 32 维，下限 4 头（与现役 128/4 一致）。"""
    return max(4, d_model // 32)


def weight_path(arm: str, seed: int) -> Path:
    """现役档直接复用 G4 权重（mat_full / mat_G4_s<seed>），其余档存本目录。"""
    if arm == "CAP_128L1":
        if seed == CANONICAL_SEED:
            return C.FULL_CKPT
        return C.T11_VARIANT_DIR / f"mat_G4_s{seed}.pt"
    tag = "" if seed == CANONICAL_SEED else f"_s{seed}"
    return RESULT_DIR / f"mat_{arm}{tag}.pt"


def eval_condition(model: MAT, va: Dict[str, np.ndarray], cond: Dict[str, Any]
                   ) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """同 t28 口径：注入 → 前向，返回指标与逐样本预测。"""
    rng = np.random.default_rng(C.SEED + EVAL_SEED_OFFSET)
    audio = va["audio"].copy()
    vision = va["vision"].copy()
    masks = {k: va["masks"][k].copy() for k in C.MODALITIES}
    if cond["ratio"] > 0:
        for j in range(audio.shape[0]):
            M.inject_fraction(audio[j], vision[j],
                              {k: masks[k][j] for k in C.MODALITIES},
                              rng, cond["ratio"], cond["mods"], span=cond["span"])
    feats = {"text": va["text"], "audio": audio, "vision": vision}
    regs: List[np.ndarray] = []
    clss: List[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for i in range(0, feats["text"].shape[0], C.EVAL_BATCH_SIZE):
            b = np.arange(i, min(i + C.EVAL_BATCH_SIZE, feats["text"].shape[0]))
            f, mk = S.batch_tensors(feats, masks, b, C.DEVICE)
            out = model(f, mk)
            regs.append(out["reg"].detach().to("cpu").numpy())
            clss.append(out["cls"].argmax(dim=-1).detach().to("cpu").numpy())
    reg = np.concatenate(regs)
    cls = np.concatenate(clss)
    return S.compute_metrics(reg, cls, va["reg"], va["cls"]), {
        "reg": reg.astype(np.float32), "cls": cls.astype(np.int64)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Q2 容量档位消融（64/128-1层 vs 256-2层）")
    ap.add_argument("--arms", default="", help="只跑指定档位，逗号分隔（默认除现役档外全部）")
    ap.add_argument("--retrain", action="store_true", help="忽略已有权重强制重训")
    ap.add_argument("--smoke", action="store_true",
                    help="冒烟：3 个条件 + 权重不落盘 + 结果写 t31_smoke/")
    args = ap.parse_args()
    default_arms = [a for a, _, _, _ in CAP_ARMS if a != "CAP_128L1"]
    wanted = {a.strip() for a in args.arms.split(",") if a.strip()} or set(default_arms)

    conds = build_conditions()
    out_dir = RESULT_DIR
    if args.smoke:
        keep = {"complete", "T_r70_random", "V_r30_head"}
        conds = [c for c in conds if c["name"] in keep]
        out_dir = C.OUT_DIR / "t31_smoke"
    logger.info("种子=%d｜档位=%s｜条件数=%d｜输出=%s", C.SEED, sorted(wanted), len(conds), out_dir.name)

    a2 = load_a2()
    tr = a2_split_to_arrays(a2["train"])
    va = a2_split_to_arrays(a2["valid"])
    F.build_masks(tr)
    F.build_masks(va)
    base = M.baseline_stats(tr["audio"], tr["vision"])
    inj = M.calibrate_injection(base, M.summarize_a3(load_a3_aligned()))

    metas: List[Dict[str, Any]] = []
    for arm, d_model, n_layers, desc in CAP_ARMS:
        if arm not in wanted:
            continue
        S.set_seed(C.SEED)
        model = MAT(d_model=d_model, n_heads=n_heads_for(d_model),
                    n_layers=n_layers, gate_mode="learned", use_miss_embed=True)
        stem = f"{arm}_s{C.SEED}"
        ckpt = weight_path(arm, C.SEED)
        meta: Dict[str, Any] = {"arm": arm, "d_model": d_model, "n_layers": n_layers,
                                "seed": C.SEED, "params": count_params(model), "desc": desc}
        if ckpt.is_file() and not args.retrain and not args.smoke:
            model.load_state_dict(torch.load(ckpt, map_location=torch.device("cpu")))
            meta.update({"weight_source": "reused", "train_seconds": None})
            logger.info("[%s s%d] 复用权重 %s", arm, C.SEED, ckpt.name)
        else:
            t0 = time.time()
            res = F.train_full(model, tr, va, inj, miss_prob=C.MISS_AUG_PROB)
            meta.update({"weight_source": "trained",
                         "train_seconds": round(time.time() - t0, 1),
                         "best_epoch": res["best"]["epoch"],
                         "full_input_acc": res["best"]["acc"]})
            if not args.smoke:
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), ckpt)
            logger.info("[%s s%d] 训练完成：最优第 %d 轮 acc=%.4f（%.1fs）",
                        arm, C.SEED, res["best"]["epoch"], res["best"]["acc"],
                        meta["train_seconds"])

        rows: List[Dict[str, Any]] = []
        reg_mat = np.zeros((len(conds), va["reg"].size), dtype=np.float32)
        cls_mat = np.zeros((len(conds), va["cls"].size), dtype=np.int64)
        for ci, cond in enumerate(conds):
            met, pred = eval_condition(model, va, cond)
            rows.append({"group": arm, "seed": C.SEED, "condition": cond["name"],
                         "ratio": cond["ratio"], "combo": cond["combo"],
                         "modalities": "+".join(C.MODALITIES[i] for i in cond["mods"]) or "-",
                         "span": cond["span"], **met})
            reg_mat[ci] = pred["reg"]
            cls_mat[ci] = pred["cls"]
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_dir / f"{stem}.csv", index=False, encoding="utf-8-sig")
        np.savez_compressed(out_dir / f"{stem}.npz", reg=reg_mat, cls=cls_mat,
                            cond=np.array([c["name"] for c in conds]),
                            true_cls=va["cls"].astype(np.int64),
                            true_reg=va["reg"].astype(np.float32))
        metas.append(meta)
        logger.info("[%s s%d] 完成 %d 条件 → %s", arm, C.SEED, len(conds), stem)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"meta_s{C.SEED}.json").write_text(json.dumps({
        "seed": C.SEED, "smoke": bool(args.smoke), "arms": metas,
        "injection": inj, "device": C.DEVICE,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
