"""论文插图统一样式（学术风、低装饰、灰度可分、按版心反推尺寸）。

**为什么需要**：Q1/Q2/Q3 的插图原先分散在 5 个脚本里各自设置 rcParams，
导致同一含义（如"文本"）在不同图中颜色不同、网格与字号不一致。
本模块把字体、字号、配色、尺寸模型与坐标轴规范集中一处。

**关键尺寸模型（参考 figure-draw-template / physrev-style 的投稿经验）**

    印刷字号 = 画布字号 × (版心宽 / 画布宽)

画布一旦宽于版心，插图插入论文后被整体缩小，字就跟着变小——12 英寸画布上的
17pt 标签缩进 3.3 英寸栏宽后只有 5pt。因此本模块**直接把画布宽度锁定为版心宽**
（A4 − 左右 3.17cm ≈ 5.77 in），字号 8.5pt 印刷出来就是 8.5pt。

**用法**：

    import academic_style as ST

    ST.apply()                                        # 脚本开头调一次
    fig, axes = plt.subplots(1, 2, figsize=ST.strip(2))    # 1×2 面板，锁版心宽
    ST.panel_label(axes[0], "(a) 缺失率与 Accuracy")       # 面板短标签
    ST.style_axes(axes[0])                                # 去上右边框 + 浅色网格
    ST.legend_below(fig, *axes[0].get_legend_handles_labels())   # 图例下移共享
    ST.save_png(fig, out_path)                            # 自检 + 300dpi PNG + 72dpi 预览

**边界**：本模块只负责"怎么画"与"画完自检"，不参与任何数值计算。
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.container import BarContainer  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.legend import Legend  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

logger = logging.getLogger("academic_style")

# ------------------------------------------------------------------ 字体与字号
FONT_STACK: List[str] = ["Times New Roman", "SimSun", "SimHei", "DejaVu Sans"]
BASE_FONT_SIZE: float = 8.5
AXIS_LABEL_SIZE: float = 8.5
TICK_LABEL_SIZE: float = 8.0
LEGEND_FONT_SIZE: float = 8.0
PANEL_LABEL_SIZE: float = 9.0
NOTE_FONT_SIZE: float = 7.5
LEGEND_GAP_PT: float = 4.0           # 图例顶边与最下方轴文字之间的固定间距（pt）

# ------------------------------------------------------------------ 版心尺寸模型
PAGE_WIDTH_IN: float = 5.77          # A4 版心宽：21 − 2×3.17 cm
HALF_WIDTH_IN: float = 2.80          # 半宽（并排两图用）
TARGET_PT: float = BASE_FONT_SIZE    # 目标印刷字号
PANEL_ASPECT: float = 4.0 / 3.0      # 单面板宽高比
WSPACE_FRAC: float = 0.20            # 面板间水平留白 / 单面板宽
HSPACE_FRAC: float = 0.45            # 面板间竖直留白 / 单面板高
MIN_READABLE_PT: float = 7.0         # 印刷可读下限

FIGURE_DPI: int = 300
PREVIEW_DPI: int = 72
PREVIEW_DIRNAME: str = "_preview"

# ------------------------------------------------------------------ 线宽 / 网格
AXIS_LINEWIDTH: float = 0.8
GRID_LINEWIDTH: float = 0.5
GRID_ALPHA: float = 0.35
LINE_WIDTH: float = 1.3
MARKER_SIZE: float = 3.6
BAR_WIDTH: float = 0.62
FRAME_COLOR: str = "#4D4D4D"
OVERLAP_TOL_PX: float = 1.0          # 自检时盒子相交判定容差，避免相邻边界误报

# ------------------------------------------------------------------ 配色（全文语义固定）
COLOR: Dict[str, str] = {
    "text": "#C44E52",       # 文本
    "audio": "#4C72B0",      # 语音
    "vision": "#55A868",     # 视觉
    "neutral": "#6E6E6E",    # 基线 / 参照 / 随机
    "accent": "#8172B3",     # 次要强调
    "sand": "#CCB974",
    "cyan": "#64B5CD",
    "brown": "#937860",
    "ink": "#333333",        # 正文注释
    "faint": "#BFBFBF",      # 网格 / 辅助线
}

GRID_KW: Dict[str, object] = {
    "color": COLOR["faint"], "alpha": GRID_ALPHA,
    "linestyle": "--", "linewidth": GRID_LINEWIDTH,
}

MODALITY_COLOR: Dict[str, str] = {
    "text": COLOR["text"], "audio": COLOR["audio"], "vision": COLOR["vision"],
}
MODALITY_CN: Dict[str, str] = {"text": "文本", "audio": "语音", "vision": "视觉"}

COMBO_COLOR: Dict[str, str] = {
    "T": COLOR["text"], "A": COLOR["audio"], "V": COLOR["vision"],
    "TA": COLOR["accent"], "TV": COLOR["sand"], "AV": COLOR["cyan"], "TAV": COLOR["brown"],
}
COMBO_CN: Dict[str, str] = {
    "T": "文本缺失", "A": "音频缺失", "V": "视觉缺失",
    "TA": "文本+音频缺失", "TV": "文本+视觉缺失",
    "AV": "音频+视觉缺失", "TAV": "三模态段级缺失",
}
# 灰度可分：颜色之外再绑线型与标记，黑白打印仍能区分
COMBO_MARKER: Dict[str, str] = {
    "T": "o", "A": "s", "V": "^", "TA": "D", "TV": "v", "AV": "P", "TAV": "X",
}
COMBO_LINESTYLE: Dict[str, str] = {
    "T": "-", "A": "--", "V": "-.", "TA": ":", "TV": "-", "AV": "--", "TAV": "-.",
}

POSITION_CN: Dict[str, str] = {"head": "头部", "mid": "中部", "tail": "尾部", "random": "随机"}
POSITION_COLOR: Tuple[str, ...] = (COLOR["accent"], COLOR["cyan"], COLOR["brown"])

CLASS_CN: Dict[str, str] = {"Negative": "负向", "Neutral": "中性", "Positive": "正向"}

SERIES_COLOR: Tuple[str, ...] = (
    COLOR["text"], COLOR["audio"], COLOR["vision"], COLOR["accent"],
    COLOR["sand"], COLOR["cyan"], COLOR["brown"], COLOR["neutral"],
)
SERIES_MARKER: Tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "*")
SERIES_LINESTYLE: Tuple[str, ...] = ("-", "--", "-.", ":", "-", "--", "-.", ":")

CMAP_SEQUENTIAL: str = "Blues"
CMAP_FEATURE: str = "viridis"


# ------------------------------------------------------------------ 样式应用
def apply() -> None:
    """应用全局 rcParams。每个出图脚本开头调用一次。"""
    plt.rcParams.update({
        "font.family": FONT_STACK,
        "font.size": BASE_FONT_SIZE,
        "axes.unicode_minus": False,
        "axes.labelsize": AXIS_LABEL_SIZE,
        "axes.titlesize": PANEL_LABEL_SIZE,
        "axes.edgecolor": FRAME_COLOR,
        "axes.linewidth": AXIS_LINEWIDTH,
        "xtick.labelsize": TICK_LABEL_SIZE,
        "ytick.labelsize": TICK_LABEL_SIZE,
        "legend.fontsize": LEGEND_FONT_SIZE,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": FIGURE_DPI,
        "savefig.bbox": "tight",
        "figure.autolayout": False,
        "axes.grid": False,
    })


def panel_label(ax: Axes, text: str, pad: float = 5.0) -> None:
    """左对齐的面板短标签，如 `(a) 缺失率与 Accuracy`。

    规范要求图内不写长标题，叙述性文字交给论文 caption。
    """
    ax.set_title(text, loc="left", fontsize=PANEL_LABEL_SIZE, pad=pad)


def corner_note(ax: Axes, text: str) -> None:
    """面板右上角的方法说明，与左对齐的面板标签同行，避免图内长标题。"""
    ax.text(1.0, 1.02, text, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=NOTE_FONT_SIZE, color=COLOR["neutral"])


def inside_note(ax: Axes, text: str, x: float = 0.98, y: float = 0.03,
                ha: str = "right", va: str = "bottom") -> None:
    """面板内空白角的说明文字（角标位置与面板标签冲突时改用这个）。"""
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va,
            fontsize=NOTE_FONT_SIZE, color=COLOR["neutral"])


def style_axes(ax: Axes, grid_axis: Optional[str] = "y") -> None:
    """去上/右边框，加浅色网格；`grid_axis=None` 时完全不加网格（图像面板）。"""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis is not None:
        ax.grid(axis=grid_axis, **GRID_KW)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)


def _southmost_text_bottom(fig: Figure, renderer) -> Optional[float]:
    """所有轴文字中最低的底边显示坐标（原点左下）；无文字时返回 None。

    取 x 轴标题、x 刻度标签与轴内注释的并集下沿，作为"图内容下边界"。
    """
    lowest: Optional[float] = None
    for ax in fig.axes:
        cands: List[Any] = [ax.xaxis.label, *ax.get_xticklabels(), *ax.texts]
        for t in cands:
            if t is None or not t.get_visible() or not t.get_text():
                continue
            box = t.get_window_extent(renderer)
            if box.height <= 0 or box.width <= 0:
                continue
            lowest = box.y0 if lowest is None else min(lowest, box.y0)
    return lowest


def legend_below(fig: Figure, handles: Sequence, labels: Sequence[str],
                 ncol: int = 4, gap_pt: float = LEGEND_GAP_PT,
                 y: Optional[float] = None) -> Legend:
    """整图共享图例，放在图下方一行，腾出面板空间并避免遮挡数据。

    须在 `fig.tight_layout()` **之后**调用：tight_layout 会下推 x 轴标题，
    若先放图例则两者会叠在一起。

    **间距语义**：默认以 `gap_pt` 给出图例顶边与**最下方轴文字**之间的固定间距，
    因此不随画布高度漂移（以整图高度为分母的归一化偏移会让 1.5 in 与 4.8 in 的
    画布产生 3 倍以上的视觉差异）。`y` 是旧接口的归一化偏移，仅当显式传入时
    生效，新代码不要使用。
    """
    lg = fig.legend(handles, labels, loc="upper center", ncol=ncol,
                    bbox_to_anchor=(0.5, 0.0), frameon=False,
                    fontsize=LEGEND_FONT_SIZE)
    if y is not None:
        lg.set_bbox_to_anchor((0.5, y), transform=fig.transFigure)
        return lg
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    gap_px = gap_pt / 72.0 * fig.dpi
    bottom = _southmost_text_bottom(fig, renderer)
    top_px = gap_px if bottom is None else bottom - gap_px
    lg.set_bbox_to_anchor((0.5, top_px / fig.bbox.height), transform=fig.transFigure)
    return lg


def proxy(color: str, ls: str = "-", marker: str = "", label: str = "") -> Line2D:
    """图例代理句柄：用于把面板内线条移出到整图共享图例。"""
    return Line2D([], [], color=color, linestyle=ls, marker=marker or None,
                  markersize=MARKER_SIZE, linewidth=LINE_WIDTH, label=label)


# ------------------------------------------------------------------ 尺寸模型
def _panel_width(ncols: int, width: float) -> float:
    return width / (ncols + (ncols - 1) * WSPACE_FRAC)


def strip(ncols: int, width: float = PAGE_WIDTH_IN,
          aspect: float = PANEL_ASPECT) -> Tuple[float, float]:
    """`ncols` 个横排面板的整图尺寸：宽度锁版心，高度由面板宽高比推出。"""
    panel_w = _panel_width(ncols, width)
    return (round(width, 2), round(panel_w / aspect, 2))


def grid(nrows: int, ncols: int, width: float = PAGE_WIDTH_IN,
         aspect: float = PANEL_ASPECT) -> Tuple[float, float]:
    """`nrows × ncols` 面板网格的整图尺寸（宽度锁版心）。"""
    panel_w = _panel_width(ncols, width)
    panel_h = panel_w / aspect
    return (round(width, 2), round(panel_h * (nrows + (nrows - 1) * HSPACE_FRAC), 2))


def effective_pt(font_size: float, width_in: float,
                 page_width: float = PAGE_WIDTH_IN) -> float:
    """画布 `width_in` 宽、字号 `font_size` 的图，插入版心后的印刷字号。"""
    if width_in <= 0:
        return float("nan")
    return font_size * (page_width / width_in)


def readability(font_size: float, width_in: float) -> str:
    """一行可读性判定，供出图时打印。"""
    pt = effective_pt(font_size, width_in)
    verdict = "OK" if pt >= MIN_READABLE_PT else "偏小"
    return (f"画布 {width_in:.2f} in｜印刷字号≈{pt:.1f} pt（版心 {PAGE_WIDTH_IN:.2f} in）｜{verdict}")


def series_style(index: int) -> Dict[str, str]:
    """第 `index` 条系列的「颜色+标记+线型」，超出表长则循环取用。"""
    i = index % len(SERIES_COLOR)
    return {"color": SERIES_COLOR[i], "marker": SERIES_MARKER[i],
            "linestyle": SERIES_LINESTYLE[i]}


# ------------------------------------------------------------------ 导出前自检
def _overlap(a, b, tol: float = OVERLAP_TOL_PX) -> bool:
    """两个显示坐标盒子是否实质相交（收缩 `tol` 像素以忽略相邻边界）。"""
    return not (a.x1 - tol < b.x0 or b.x1 - tol < a.x0
                or a.y1 - tol < b.y0 or b.y1 - tol < a.y0)


def _lint_text_vs_data(ax: Axes, renderer, idx: int) -> List[str]:
    """注释是否压在柱条上。

    **只检查柱形**（BarContainer 的 patches 是逐柱几何，判定确定、无误报）。
    两类元素刻意排除：
      - 连续曲线（折线、波形）：包围盒几乎覆盖整幅轴，纳入会产生大量误报；
      - 误差棒：`ax.bar(..., yerr=...)` 把整组误差棒放进同一 LineCollection，
        其包围盒横跨全部柱，纳入会把"柱顶标签"整体误判为重叠。
    误差棒与曲线的压字问题需目视复核（本项目已逐张核对）。
    """
    boxes = []
    for cont in ax.containers:
        if isinstance(cont, BarContainer):
            boxes += [p.get_window_extent(renderer) for p in cont.patches if p.get_visible()]
    issues: List[str] = []
    for t in ax.texts:
        if not (t.get_visible() and t.get_text()):
            continue
        tb = t.get_window_extent(renderer)
        if any(_overlap(tb, b) for b in boxes):
            issues.append(f"轴{idx} 注释压在柱条上：{t.get_text()[:16]!r}")
    return issues


def _in_range_ticklabels(axis, lo: float, hi: float) -> List[Any]:
    """只保留落在数据范围内的刻度标签。

    自动刻度器会给出视窗之外的刻度（如 xlim 为 0 至 70 时仍有 `-20`、`80`），
    它们**不渲染**，但 bbox 存在，纳入重叠判定会产生假警报。
    """
    locs = list(axis.get_ticklocs())
    labels = list(axis.get_ticklabels())
    if len(locs) != len(labels):
        return labels
    return [t for loc, t in zip(locs, labels) if lo - 1e-9 <= loc <= hi + 1e-9]


def _text_boxes(ax: Axes, renderer) -> List[Tuple[str, Any]]:
    """轴上参与重叠判定的文字：轴标题、面板标签、刻度标签、面板注释。"""
    cands: List[Any] = [ax.xaxis.label, ax.yaxis.label, ax.title,
                        getattr(ax, "_left_title", None)]
    # 轴整体隐藏时（`twinx()` 的对称轴）其刻度标签不渲染，须排除
    if ax.xaxis.get_visible():
        cands += _in_range_ticklabels(ax.xaxis, *ax.get_xlim())
    if ax.yaxis.get_visible():
        cands += _in_range_ticklabels(ax.yaxis, *ax.get_ylim())
    cands += list(ax.texts)
    return [(t.get_text(), t.get_window_extent(renderer))
            for t in cands if t is not None and t.get_visible() and t.get_text()]


def _lint_legend(fig: Figure, legends: Sequence[Legend], renderer) -> List[str]:
    """图例是否遮挡任何文字（含轴标题/刻度标签）或与另一图例重叠。

    注：整图级图例（`fig.legend`）不挂在轴上，必须单独收集后再比对。
    """
    issues: List[str] = []
    for k, lg in enumerate(legends):
        box = lg.get_window_extent(renderer)
        for ax in fig.axes:
            for txt, tbox in _text_boxes(ax, renderer):
                if _overlap(box, tbox):
                    issues.append(f"图例{k} 遮挡文字：{txt[:16]!r}")
        for j, other in enumerate(legends):
            if j != k and _overlap(box, other.get_window_extent(renderer)):
                issues.append(f"图例{k} 与图例{j} 重叠")
    return issues


def _lint_cross_axes(fig: Figure, renderer) -> List[str]:
    """不同轴之间的文字重叠（同一轴内部已由逐轴检查覆盖）。

    典型漏检场景：双 y 轴面板的**右轴标题**与相邻面板的**左轴标题**共处一条
    窄缝，逐轴检查看不见彼此。`twinx()` 会新增一个轴，必须跨轴比较。
    """
    per_ax = [(i, _text_boxes(ax, renderer)) for i, ax in enumerate(fig.axes)]
    issues: List[str] = []
    for ia in range(len(per_ax)):
        for ib in range(ia + 1, len(per_ax)):
            idx_a, boxes_a = per_ax[ia]
            idx_b, boxes_b = per_ax[ib]
            for ta, box_a in boxes_a:
                for tb, box_b in boxes_b:
                    if _overlap(box_a, box_b):
                        issues.append(f"轴{idx_a} 与轴{idx_b} 文字重叠："
                                      f"{ta[:14]!r} ↔ {tb[:14]!r}")
    return issues


def lint(fig: Figure) -> List[str]:
    """导出前自检：文字重叠、图例遮挡、缺失面板标签。"""
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
    except (AttributeError, RuntimeError, ValueError) as e:
        logger.warning("自检跳过（无法获取渲染器）：%s", e)
        return []
    issues: List[str] = []
    for idx, ax in enumerate(fig.axes):
        boxes = _text_boxes(ax, renderer)
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if _overlap(boxes[i][1], boxes[j][1]):
                    issues.append(f"轴{idx} 文字重叠：{boxes[i][0][:16]!r} "
                                  f"↔ {boxes[j][0][:16]!r}")
        issues += _lint_text_vs_data(ax, renderer, idx)
    issues += _lint_cross_axes(fig, renderer)
    legends = [lg for lg in list(fig.legends) + [a.get_legend() for a in fig.axes]
               if lg is not None and lg.get_visible()]
    issues += _lint_legend(fig, legends, renderer)
    if fig.axes and not any(ax.get_title(loc="left") for ax in fig.axes):
        issues.append("整图没有任何面板标签（规范要求多面板图标注 (a)(b)…）")
    return issues


def save_png(fig: Figure, path: Path, dpi: int = FIGURE_DPI,
             preview: bool = True, verbose: bool = True) -> Path:
    """自检 → 300dpi PNG 落盘 → 72dpi 预览（供快速目视复核）。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    issues = lint(fig) if verbose else []
    try:
        tight_w = fig.get_tightbbox(fig.canvas.get_renderer()).width
    except (AttributeError, RuntimeError, ValueError):
        tight_w = fig.get_size_inches()[0]
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
    if preview:
        pv = out.parent / PREVIEW_DIRNAME / f"{out.stem}_preview.png"
        pv.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(pv, dpi=PREVIEW_DPI, facecolor="white")
    plt.close(fig)
    if verbose:
        print(f"[figure] {out.name}｜{readability(BASE_FONT_SIZE, float(tight_w))}")
        for it in issues:
            print(f"[lint]   {it}")
    return out


def self_check() -> int:
    """自检：确认样式模块可独立运行、字体回退与版心尺寸模型生效。"""
    apply()
    fig, axes = plt.subplots(1, 2, figsize=strip(2))
    for i, ax in enumerate(axes):
        ax.plot([0, 1], [0, 1], **series_style(i))
        panel_label(ax, f"({chr(97 + i)}) 样式自检 ABC 123")
        style_axes(ax)
    legend_below(fig, *axes[0].get_legend_handles_labels(), ncol=2)
    out = save_png(fig, Path("output/_style_selfcheck.png"))
    print(f"样式模块可用 → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(self_check())
