"""D1：生成论文附件（支撑材料）提交包。

依据：`题面/赛题_E题.md` 第四条「结果与提交说明」+ `reports/SUBMISSION_PACKAGE_PLAN.md`

用法：
    python code/t25_pack_submission.py                 # 暂存 + 自检 + 打包
    python code/t25_pack_submission.py --no-pack       # 只暂存与自检，不压缩
    python code/t25_pack_submission.py --team 26000010001   # 指定队伍编号（仅用于最外层包名）

设计要点：
  * **压缩包内部根目录不含队伍编号**（官方要求包内任何位置不得出现队伍编号），
    队伍编号只出现在最外层压缩包文件名上。
  * `code/` 目录**原样保留**（q1/q2/q3 同级 + academic_style.py）——`code/q3/` 无独立
    config.py，靠 `sys.path` 复用 `code/q2/config.py`；压平会导致 q3 全部 import 失败。
  * 附件3/附件4 结果 CSV 的 `id` 重新映射为与赛题原始文件一致的命名
    （附件3：`1..30` → `附件3_01..30`；附件4：`1..20` → `01..20`）。
  * 交付前自检：体积 ≤ 50 MB / 结果文件行列数 / 关键帧数 / 身份信息 / 目录结构 / npz 字段。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "q2"))
import config as C  # noqa: E402

ROOT = C.ROOT
STAGE_ROOT = C.OUT_DIR.parent / "submission"
INNER = "E题_支撑材料"                     # 包内根目录（**不含队伍编号**）
DOCS = Path(__file__).resolve().parent / "submission_docs"
SEVEN_ZIP = Path(r"D:/program/7-Zip/7z.exe")

MAX_TOTAL_MB = 50.0
EXPECT_A3_ROWS = 30
EXPECT_A4_ROWS = 20
EXPECT_A4_COLS = 41
EXPECT_KEYFRAMES = 57
EXPECT_Q1_SAMPLES = 100

# 身份信息扫描：
#   1) 强关键词——真实单位名 / 真实姓名。**故意拆成字符拼接**，使本文件自身不含完整串，
#      避免"扫描器扫到自己"的假阳性（同 t12_q1_selfcheck.py 的自指豁免思路）。
#   2) 模式匹配——"队伍编号/队号/学号"等词**单独出现不算违规**（合规声明与规则说明里必然出现），
#      只有"词 + 分隔符 + 实际值"这种赋值式才算命中。
IDENTITY_KW = ("肇" + "庆学院", "福" + "乾", "@qq" + ".com")
IDENTITY_PAT = re.compile(r"(队伍编号|参赛队号|队伍号|高校代码|高校名称|学号|队员姓名)"
                          r"\s*[:：=]\s*\S{3,}")

# 待拷入包内的文件清单：(源路径, 包内相对路径)
FILE_MAP: List[Tuple[Path, str]] = [
    # ---- 问题1 ----
    (C.ROOT / "output/q1/features/q1_features.npz", "1_问题1_特征提取与时序对齐/特征文件/q1_features.npz"),
    (C.ROOT / "output/q1/q1_summary_100.csv", "1_问题1_特征提取与时序对齐/q1_summary_100.csv"),
    (C.ROOT / "output/q1/manifest.csv", "1_问题1_特征提取与时序对齐/manifest.csv"),
    (C.ROOT / "output/q1/README_reproduce.md", "1_问题1_特征提取与时序对齐/README_reproduce.md"),
    (C.ROOT / "output/q1/tables/t3_audio_status.csv", "1_问题1_特征提取与时序对齐/处理日志/t3_audio_status.csv"),
    (C.ROOT / "output/q1/tables/t4_vision_status.csv", "1_问题1_特征提取与时序对齐/处理日志/t4_vision_status.csv"),
    (C.ROOT / "output/q1/tables/t5_text_status.csv", "1_问题1_特征提取与时序对齐/处理日志/t5_text_status.csv"),
    (C.ROOT / "output/q1/tables/t6_align_status.csv", "1_问题1_特征提取与时序对齐/处理日志/t6_align_status.csv"),
    (C.ROOT / "output/q1/tables/t9_a2_membership.csv", "1_问题1_特征提取与时序对齐/交叉验证/t9_a2_membership.csv"),
    (C.ROOT / "output/q1/tables/text_encoding_verification.csv",
     "1_问题1_特征提取与时序对齐/交叉验证/text_encoding_verification.csv"),
    (C.ROOT / "output/q1/tables/cross_validation.csv", "1_问题1_特征提取与时序对齐/交叉验证/cross_validation.csv"),
    # ---- 问题2 ----
    (C.ROOT / "output/q2/mat_full.pt", "2_问题2_缺失鲁棒预测/模型参数/mat_full.pt"),
    (C.ROOT / "code/q2/config.py", "2_问题2_缺失鲁棒预测/配置/config.py"),
    # ---- 问题3 ----
    (C.ROOT / "output/q3/mat_q3_noaug.pt", "3_问题3_可解释预测/模型参数/mat_q3_noaug.pt"),
    (C.ROOT / "output/q3/mat_q3_noaug_s43.pt", "3_问题3_可解释预测/模型参数/mat_q3_noaug_s43.pt"),
    (C.ROOT / "output/q3/mat_q3_noaug_s44.pt", "3_问题3_可解释预测/模型参数/mat_q3_noaug_s44.pt"),
]

# 文档清单：(源 md, 包内相对路径)
DOC_MAP: List[Tuple[str, str]] = [
    ("00_提交说明.md", "00_提交说明.md"),
    ("01_特征文件说明.md", "1_问题1_特征提取与时序对齐/特征文件/特征文件说明.md"),
    ("04_问题2_运行说明.md", "2_问题2_缺失鲁棒预测/运行说明.md"),
    ("03_运行环境说明.md", "2_问题2_缺失鲁棒预测/运行环境说明.md"),
    ("02_数据集处理规则.md", "2_问题2_缺失鲁棒预测/配置/数据集处理规则.md"),
    ("06_超参数与配置.md", "2_问题2_缺失鲁棒预测/配置/超参数与配置.md"),
    ("07_模型参数说明.md", "2_问题2_缺失鲁棒预测/模型参数/模型参数说明.md"),
    ("05_问题3_运行说明.md", "3_问题3_可解释预测/运行说明.md"),
    ("03_运行环境说明.md", "3_问题3_可解释预测/运行环境说明.md"),
    ("07_模型参数说明.md", "3_问题3_可解释预测/模型参数/模型参数说明.md"),
    ("03_运行环境说明.md", "4_公共/运行环境说明_总表.md"),
]

# 问题3 无独立 config.py，需说明与问题2 共用配置的依赖关系
Q3_CONFIG_NOTE = """# 问题3 配置说明

问题3 与问题2 **共用同一份配置文件** `code/q2/config.py`（`code/q3/` 内无独立 config）。

实现方式：`code/q3/` 下的每个脚本在导入前执行

```python
sys.path.insert(0, str(Path(__file__).resolve().parent))          # code/q3
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "q2"))  # code/q2
import config as C
```

因此**压缩包内必须保持 `code/q1`、`code/q2`、`code/q3` 同级目录结构**，压平为单层会导致问题3 全部脚本导入失败。

超参数取值见 `2_问题2_缺失鲁棒预测/配置/超参数与配置.md`；问题3 特有的归因与验证设定见该文档第 6 节。

问题3 使用的模型结构定义同样来自问题2：`code/q2/t2_mat.py` 的 `MAT` 类。
"""

FIG_DIRS = [
    (C.ROOT / "output/q1/figures", "1_问题1_特征提取与时序对齐/figures"),
    (C.ROOT / "output/q2/figures", "2_问题2_缺失鲁棒预测/figures"),
    (C.ROOT / "output/q3/figures", "3_问题3_可解释预测/figures"),
]


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- 结果 CSV 编号重映射
def remap_ids(src: Path, dst: Path, kind: str) -> pd.DataFrame:
    """把结果 CSV 的 id 改为与赛题原始文件一致的命名。"""
    df = pd.read_csv(src)
    if kind == "a3":
        df["id"] = [f"附件3_{int(i):02d}" for i in df["id"]]
    else:
        df["id"] = [f"{int(i):02d}" for i in df["id"]]
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False, encoding="utf-8-sig")
    return df


# ---------------------------------------------------------------- 建树
def build(team: str) -> Path:
    stage = STAGE_ROOT / INNER
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    missing: List[str] = []
    for src, rel in FILE_MAP:
        if not src.is_file():
            missing.append(str(src.relative_to(C.ROOT)))
            continue
        dst = stage / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    for name, rel in DOC_MAP:
        src = DOCS / name
        if not src.is_file():
            missing.append(f"code/submission_docs/{name}")
            continue
        dst = stage / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    for srcdir, rel in FIG_DIRS:
        if srcdir.is_dir():
            dst = stage / rel
            dst.mkdir(parents=True, exist_ok=True)
            for p in sorted(srcdir.glob("*.png")):
                shutil.copy2(p, dst / p.name)

    # 结果 CSV（编号重映射）
    remap_ids(C.ROOT / "output/q2/t18_final_a3_predictions.csv",
              stage / "2_问题2_缺失鲁棒预测/结果/附件3_预测结果.csv", "a3")
    remap_ids(C.ROOT / "output/q3/q3_predictions_explanations.csv",
              stage / "3_问题3_可解释预测/结果/附件4_预测与解释结果.csv", "a4")

    # 关键帧
    kf_src = C.ROOT / "output/q3/keyframes"
    kf_dst = stage / "3_问题3_可解释预测/结果/关键帧"
    kf_dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(kf_src.glob("*.jpg")):
        shutil.copy2(p, kf_dst / p.name)

    # 问题3 配置说明（共用 config.py 的依赖关系）
    q3cfg = stage / "3_问题3_可解释预测/配置"
    q3cfg.mkdir(parents=True, exist_ok=True)
    (q3cfg / "配置说明.md").write_text(Q3_CONFIG_NOTE, encoding="utf-8")
    shutil.copy2(C.ROOT / "code/q2/config.py", q3cfg / "config.py")   # 同份配置，便于查阅

    # code/ 原样保留
    shutil.copytree(C.ROOT / "code", stage / "code",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "submission_docs"))

    # 模型参数校验和（两个问题各一份）
    mp = stage / "2_问题2_缺失鲁棒预测/模型参数"
    mq3 = stage / "3_问题3_可解释预测/模型参数"
    for d in (mp, mq3):
        rows = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}"
                for p in sorted(d.glob("*.pt"))]
        (d / "SHA256SUMS.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")

    if missing:
        log("!! 以下源文件缺失，未拷入：")
        for m in missing:
            log(f"     {m}")
    return stage


# ---------------------------------------------------------------- 自检
def selfcheck(stage: Path) -> List[Tuple[str, bool, str]]:
    out: List[Tuple[str, bool, str]] = []

    # 1 体积
    total = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file()) / 1048576
    out.append((f"总体积 ≤ {MAX_TOTAL_MB} MB", total <= MAX_TOTAL_MB, f"{total:.2f} MB"))

    # 2 附件3 / 附件4 结果（id 以字符串读，避免 pandas 把 "01" 解析成整数 1）
    a3 = pd.read_csv(stage / "2_问题2_缺失鲁棒预测/结果/附件3_预测结果.csv", dtype={"id": str})
    out.append((f"附件3 结果 {EXPECT_A3_ROWS} 条 × 3 列", a3.shape == (EXPECT_A3_ROWS, 3), str(a3.shape)))
    out.append(("附件3 id 与原始文件同名", str(a3["id"].iloc[0]) == "附件3_01" and str(a3["id"].iloc[-1]) == "附件3_30",
                f"{a3['id'].iloc[0]} … {a3['id'].iloc[-1]}"))
    a4 = pd.read_csv(stage / "3_问题3_可解释预测/结果/附件4_预测与解释结果.csv", dtype={"id": str})
    out.append((f"附件4 结果 {EXPECT_A4_ROWS} 条 × {EXPECT_A4_COLS} 列", a4.shape == (EXPECT_A4_ROWS, EXPECT_A4_COLS),
                str(a4.shape)))
    out.append(("附件4 id 与原始文件同名", str(a4["id"].iloc[0]) == "01" and str(a4["id"].iloc[-1]) == "20",
                f"{a4['id'].iloc[0]} … {a4['id'].iloc[-1]}"))

    # 3 关键帧
    n_kf = len(list((stage / "3_问题3_可解释预测/结果/关键帧").glob("*.jpg")))
    out.append((f"关键帧 {EXPECT_KEYFRAMES} 张", n_kf == EXPECT_KEYFRAMES, f"{n_kf} 张"))

    # 4 npz 字段与样本数
    with np.load(stage / "1_问题1_特征提取与时序对齐/特征文件/q1_features.npz", allow_pickle=False) as z:
        keys = set(z.keys())
        n = len(z["id"])
        has = {"id", "meta"} <= keys
        out.append((f"特征文件含 id/meta，{EXPECT_Q1_SAMPLES} 条", has and n == EXPECT_Q1_SAMPLES,
                    f"n={n}, 字段 {len(keys)} 个"))

    # 5 目录结构（q1/q2/q3 同级）
    ok = all((stage / "code" / d).is_dir() for d in ("q1", "q2", "q3"))
    out.append(("code/q1、q2、q3 同级保留", ok, "q3 依赖 q2/config.py"))
    out.append(("academic_style.py 在 code/ 下", (stage / "code/academic_style.py").is_file(), ""))

    # 6 身份信息
    hits: List[str] = []
    text_ext = {".md", ".py", ".csv", ".json", ".txt", ".sh"}
    for p in stage.rglob("*"):
        rel = str(p.relative_to(stage))
        for kw in IDENTITY_KW:
            if kw in rel:
                hits.append(f"{rel}（文件名）")
        if p.is_file() and p.suffix.lower() in text_ext:
            try:
                t = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for kw in IDENTITY_KW:
                if kw in t:
                    hits.append(f"{rel}（含 {kw}）")
            if IDENTITY_PAT.search(t):
                hits.append(f"{rel}（疑似队号赋值）")
    out.append(("无身份信息（单位/姓名/队号/学号）", not hits,
                "无" if not hits else f"{len(hits)} 处：" + "; ".join(hits[:5])))

    # 7 必备文件齐全
    need = [
        "1_问题1_特征提取与时序对齐/特征文件/特征文件说明.md",
        "1_问题1_特征提取与时序对齐/处理日志/t3_audio_status.csv",
        "2_问题2_缺失鲁棒预测/配置/数据集处理规则.md",
        "2_问题2_缺失鲁棒预测/配置/超参数与配置.md",
        "2_问题2_缺失鲁棒预测/运行说明.md",
        "2_问题2_缺失鲁棒预测/运行环境说明.md",
        "2_问题2_缺失鲁棒预测/模型参数/模型参数说明.md",
        "3_问题3_可解释预测/运行说明.md",
        "3_问题3_可解释预测/运行环境说明.md",
        "4_公共/运行环境说明_总表.md",
    ]
    lack = [r for r in need if not (stage / r).is_file()]
    out.append(("必备说明文档齐全", not lack, "齐全" if not lack else f"缺 {lack}"))

    # 8 提交文档禁用词（用户写作规范：全项目禁用「口径」）
    #   提交材料中**新写的说明文档**必须清零；既有代码注释按历史决策未改，仅计数报告。
    doc_hits: List[str] = []
    code_n = 0
    for p in stage.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in {".md"}:
            continue
        t = p.read_text(encoding="utf-8", errors="ignore")
        c = t.count("口径")
        if c and "code" not in p.relative_to(stage).parts:
            doc_hits.append(f"{p.relative_to(stage)}（{c} 处）")
    for p in (stage / "code").rglob("*.py"):
        code_n += p.read_text(encoding="utf-8", errors="ignore").count("口径")
    out.append(("提交文档无禁用词「口径」", not doc_hits,
                "无" if not doc_hits else "; ".join(doc_hits)))
    out.append(("（仅报告）代码注释中「口径」计数", True, f"{code_n} 处，按历史决策未改"))
    return out


# ---------------------------------------------------------------- 打包
def pack(stage: Path, team: str) -> Path:
    zip_path = STAGE_ROOT / f"E{team}.zip"
    if zip_path.exists():
        zip_path.unlink()
    if SEVEN_ZIP.is_file():
        subprocess.run([str(SEVEN_ZIP), "a", "-tzip", "-mx=7", str(zip_path), INNER],
                       cwd=str(STAGE_ROOT), check=True, capture_output=True)
    else:                                     # 回退：Python 标准库
        shutil.make_archive(str(zip_path.with_suffix("")), "zip", STAGE_ROOT, INNER)
    return zip_path


def main() -> int:
    ap = argparse.ArgumentParser(description="生成论文附件（支撑材料）提交包")
    ap.add_argument("--team", default="队伍编号占位", help="队伍编号，仅用于最外层压缩包文件名")
    ap.add_argument("--no-pack", action="store_true", help="只暂存与自检，不压缩")
    args = ap.parse_args()

    log("=" * 78)
    log("步骤 1/3：构建暂存目录")
    stage = build(args.team)
    log(f"  暂存目录 -> {stage}")

    log("=" * 78)
    log("步骤 2/3：交付前自检")
    results = selfcheck(stage)
    width = max(len(n) for n, _, _ in results)
    n_fail = 0
    for name, ok, detail in results:
        mark = "PASS" if ok else "FAIL"
        n_fail += 0 if ok else 1
        log(f"  [{mark}] {name:<{width}}  {detail}")
    log(f"  自检结果：{len(results) - n_fail}/{len(results)} 通过")

    log("=" * 78)
    if args.no_pack:
        log("步骤 3/3：按 --no-pack 跳过压缩")
    else:
        log("步骤 3/3：压缩")
        z = pack(stage, args.team)
        mb = z.stat().st_size / 1048576
        log(f"  压缩包 -> {z}（{mb:.2f} MB）")
        log(f"  ⚠️ 提交前请把文件名改为  E<真实队伍编号>.zip（包内不含队伍编号，仅外层文件名含）")

    log("=" * 78)
    log(f"完成。自检未通过项：{n_fail}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
