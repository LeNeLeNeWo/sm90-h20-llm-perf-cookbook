#!/usr/bin/env python3
"""Generate 9 publication-grade figures (300 DPI PNG + vector SVG) for
`sm90-h20-llm-perf-cookbook` Parts 1, 2 & 3.

Aesthetic: restrained pastel-paired academic / DistServe / Nature palette
(zero neon, despined axes, crisp typography, generous whitespace).
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "assets" / "figures"
DATA_JSON = ROOT_DIR / "benchmarks" / "data" / "h20_part3_results.json"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Unified restrained publication palette (paired pastel fill + crisp edge/line)
C = {
    "blue_line": "#1D4ED8",
    "blue_fill": "#93C5FD",
    "blue_bg": "#EFF6FF",
    "orange_line": "#C2410C",
    "orange_fill": "#FDBA74",
    "orange_bg": "#FFF7ED",
    "green_line": "#047857",
    "green_fill": "#A7F3D0",
    "green_bg": "#ECFDF5",
    "purple_line": "#6D28D9",
    "purple_fill": "#DDD6FE",
    "purple_bg": "#F5F3FF",
    "rose_line": "#BE123C",
    "rose_fill": "#FECDD3",
    "rose_bg": "#FFF1F2",
    "gray_line": "#475569",
    "gray_fill": "#CBD5E1",
    "gray_bg": "#F8FAFC",
    "ink": "#0F172A",
    "muted": "#475569",
    "grid": "#E2E8F0",
    "white": "#FFFFFF",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Hiragino Sans GB", "Helvetica Neue", "Arial Unicode MS", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": C["white"],
        "axes.facecolor": C["white"],
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.9,
        "axes.labelcolor": C["ink"],
        "text.color": C["ink"],
        "xtick.color": C["muted"],
        "ytick.color": C["muted"],
        "grid.color": C["grid"],
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "svg.fonttype": "path",
    }
)


def despine(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_fig(fig: plt.Figure, stem: str) -> None:
    png_path = OUT_DIR / f"{stem}.png"
    svg_path = OUT_DIR / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.14, facecolor=C["white"])
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.14, facecolor=C["white"])
    plt.close(fig)
    print(f"Saved {png_path.name} + {svg_path.name}")


def rounded_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str,
    ec: str,
    lw: float = 1.2,
    r: float = 0.02,
    ls: str = "-",
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.008,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


# =============================================================================
# FIG 1: H100 vs H20 Theoretical Roofline + Real 14-Point H20 BF16 GEMM Measurements
# =============================================================================
def make_fig1_roofline() -> None:
    raw = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    exp_c = raw["experiments"]["C"]["rows"]
    flushed = [r for r in exp_c if r["l2_flush_mib"] == 256]
    unflushed = {r["m"]: r for r in exp_c if r["l2_flush_mib"] == 0}

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.4, 5.4), gridspec_kw={"width_ratios": [1.32, 1.12]}
    )
    fig.subplots_adjust(wspace=0.34)

    # --- Left panel: Log-Log Roofline + 12 real H20 L2-flushed scatter points ---
    ai = np.logspace(-0.15, 3.35, 600)
    h100_roof = np.minimum(989.0, ai * 3.35)
    h20_theo = np.minimum(148.0, ai * 4.00)
    h20_emp = np.minimum(135.23, ai * 2.869)

    ax1.axvspan(37.0, 295.2, color=C["orange_bg"], alpha=0.92, zorder=0)
    ax1.axvline(37.0, color=C["blue_line"], ls=":", lw=1.1, alpha=0.75)
    ax1.axvline(47.1, color=C["green_line"], ls="-.", lw=1.15, alpha=0.85)
    ax1.axvline(295.2, color=C["orange_line"], ls=":", lw=1.1, alpha=0.80)

    ax1.loglog(ai, h100_roof, color=C["orange_line"], lw=2.4, label="H100 SXM 理论 (989 TF, 3.35 TB/s)", zorder=3)
    ax1.loglog(ai, h20_theo, color=C["blue_line"], lw=2.0, ls="--", label="H20 SXM 理论 (148 TF, 4.00 TB/s)", zorder=4)
    ax1.loglog(ai, h20_emp, color=C["green_line"], lw=2.2, label="H20 实测包络 (135.2 TF, 2.87 TB/s)", zorder=5)

    # Real measured scatter points (Exp C, 256 MiB L2 flush)
    meas_ai = [r["arithmetic_intensity_flop_per_byte"] for r in flushed]
    meas_tf = [r["effective_tflops"] for r in flushed]
    ax1.scatter(
        meas_ai,
        meas_tf,
        color=C["blue_fill"],
        edgecolors=C["blue_line"],
        s=58,
        lw=1.35,
        zorder=7,
        label="H20 BF16 GEMM 实测点 (M=1–2048, 清 L2)",
    )

    # Ridge markers
    ax1.scatter([37.0], [148.0], color=C["blue_line"], s=56, marker="s", zorder=6, edgecolors=C["white"], lw=1.1)
    ax1.scatter([47.1], [135.23], color=C["green_line"], s=60, marker="D", zorder=8, edgecolors=C["white"], lw=1.1)
    ax1.scatter([295.2], [989.0], color=C["orange_line"], s=56, marker="s", zorder=6, edgecolors=C["white"], lw=1.1)

    # Clean annotations
    ax1.text(
        118.0,
        520.0,
        "瓶颈转移区间 (37–295 FLOP/B)\nH100: Memory-bound\nH20: Compute-bound",
        fontsize=8.3,
        fontweight="bold",
        color=C["orange_line"],
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.32", fc=C["white"], ec=C["orange_fill"], lw=1.1),
        zorder=9,
    )
    ax1.annotate(
        "理论拐点 37.0\n实测拐点 ~47.1 F/B",
        xy=(47.1, 135.2),
        xytext=(8.2, 340.0),
        fontsize=8.2,
        fontweight="bold",
        color=C["green_line"],
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc=C["green_bg"], ec=C["green_fill"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C["green_line"], lw=1.1, connectionstyle="arc3,rad=-0.12"),
        zorder=9,
    )
    ax1.annotate(
        "H100 拐点\n295.2 F/B",
        xy=(295.2, 989.0),
        xytext=(780.0, 1480.0),
        fontsize=8.2,
        fontweight="bold",
        color=C["orange_line"],
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C["orange_line"], lw=1.1),
        zorder=9,
    )
    ax1.annotate(
        "M=16 (44.5 TF)",
        xy=(15.92, 44.47),
        xytext=(3.2, 72.0),
        fontsize=7.8,
        color=C["ink"],
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C["muted"], lw=0.9),
        zorder=9,
    )
    ax1.annotate(
        "M=64 (117.3 TF)\n已进入算力饱和区",
        xy=(62.74, 117.29),
        xytext=(155.0, 38.0),
        fontsize=7.8,
        color=C["ink"],
        ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc=C["white"], ec="#CBD5E1", lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C["muted"], lw=0.9, connectionstyle="arc3,rad=-0.12"),
        zorder=9,
    )
    ax1.annotate(
        "M=2048\n135.2 TF (91% 峰值)",
        xy=(1246.61, 135.23),
        xytext=(860.0, 310.0),
        fontsize=7.8,
        fontweight="bold",
        color=C["blue_line"],
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C["blue_line"], lw=0.95),
        zorder=9,
    )

    ax1.set_xlim(0.75, 2200)
    ax1.set_ylim(2.0, 2500)
    ax1.set_xlabel("算术强度 Arithmetic Intensity (FLOP / Byte, BF16)", fontsize=9.8, fontweight="bold", labelpad=6)
    ax1.set_ylabel("算力吞吐 Performance (TFLOPS)", fontsize=9.8, fontweight="bold", labelpad=6)
    ax1.set_title("(a) SM90 理论 Roofline 与 H20 真机 BF16 GEMM 实测散点", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(True, which="major", alpha=0.75)
    ax1.legend(loc="lower right", frameon=True, facecolor=C["white"], edgecolor="#CBD5E1", fontsize=7.6)
    despine(ax1)

    # --- Right panel: Measured H20 TFLOPS & Effective HBM Bandwidth across M + L2 Flush Effect ---
    ms = [r["m"] for r in flushed]
    x = np.arange(len(ms))
    tfs = [r["effective_tflops"] for r in flushed]
    bws = [r["effective_io_gbps"] / 1000.0 for r in flushed]  # TB/s

    ax2_r = ax2.twinx()
    ax2.axvspan(-0.45, 5.5, color=C["blue_bg"], alpha=0.55, zorder=0)
    ax2.axvspan(5.5, len(ms) - 0.55, color=C["orange_bg"], alpha=0.55, zorder=0)
    ax2.axvline(5.5, color=C["gray_line"], ls="--", lw=1.15, zorder=2)

    l1 = ax2.plot(
        x,
        tfs,
        color=C["blue_line"],
        marker="o",
        ms=5.8,
        mfc=C["blue_fill"],
        mec=C["blue_line"],
        mew=1.3,
        lw=2.2,
        label="有效算力 (TFLOPS, 左轴)",
        zorder=5,
    )
    l2 = ax2_r.plot(
        x,
        bws,
        color=C["green_line"],
        marker="s",
        ms=5.4,
        mfc=C["green_fill"],
        mec=C["green_line"],
        mew=1.3,
        lw=2.1,
        ls="-",
        label="有效 I/O 带宽 (TB/s, 右轴)",
        zorder=4,
    )

    ax2.text(2.4, 145.5, "访存受限区 (M ≤ 32)\n带宽 2.73–2.87 TB/s", fontsize=8.0, fontweight="bold",
             color=C["blue_line"], ha="center", va="top")
    ax2.text(8.5, 145.5, "算力受限区 (M ≥ 64)\n算力 117–135 TFLOPS", fontsize=8.0, fontweight="bold",
             color=C["orange_line"], ha="center", va="top")

    # Callout box with exact L2 flush comparison (M=16 vs M=64)
    m16_f = next(r for r in flushed if r["m"] == 16)
    m16_u = unflushed[16]
    m64_f = next(r for r in flushed if r["m"] == 64)
    m64_u = unflushed[64]
    pct16 = (m16_f["p50_us"] / m16_u["p50_us"] - 1.0) * 100.0
    pct64 = abs(m64_f["p50_us"] / m64_u["p50_us"] - 1.0) * 100.0
    l2_note = (
        f"L2 清空对照 (256 MiB):\n"
        f"M=16: {m16_u['p50_us']:.2f}→{m16_f['p50_us']:.2f} μs (+{pct16:.2f}%)\n"
        f"M=64: {m64_u['p50_us']:.2f}→{m64_f['p50_us']:.2f} μs (差{pct64:.2f}%)"
    )
    ax2.text(
        0.98,
        0.60,
        l2_note,
        transform=ax2.transAxes,
        fontsize=7.2,
        color=C["ink"],
        ha="right",
        va="center",
        linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.30", fc=C["white"], ec=C["gray_fill"], lw=1.0),
        zorder=8,
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels([str(m) for m in ms], fontsize=8.0, rotation=28)
    ax2.set_ylim(0, 155)
    ax2_r.set_ylim(0, 3.35)
    ax2.set_xlabel("批量大小 M（BF16 GEMM, K=4096, N=14336, 96 次采样）", fontsize=9.5, fontweight="bold", labelpad=5)
    ax2.set_ylabel("有效算力 Effective TFLOPS", fontsize=9.6, fontweight="bold", color=C["blue_line"])
    ax2_r.set_ylabel("有效 I/O 带宽 Effective TB/s", fontsize=9.6, fontweight="bold", color=C["green_line"])
    ax2.tick_params(axis="y", colors=C["blue_line"])
    ax2_r.tick_params(axis="y", colors=C["green_line"])
    ax2.set_title("(b) H20 算力/带宽实测拐点与 L2 清空敏感度", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(True, axis="y", alpha=0.7)
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color(C["green_line"])

    lines = l1 + l2
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="center left", bbox_to_anchor=(0.01, 0.50),
               frameon=True, facecolor=C["white"], edgecolor="#CBD5E1", fontsize=7.6)

    fig.suptitle(
        "图 1  NVIDIA H20 与 H100 的 BF16 Roofline 及真机 14 组 GEMM 实测验证",
        fontsize=12.4,
        fontweight="bold",
        y=1.01,
    )
    save_fig(fig, "fig1_h100_vs_h20_roofline")


# =============================================================================
# FIG 2: Naive Sequential Timing vs Paired ABBAAB + L2 Flush + Accuracy Gate
# =============================================================================
def make_fig2_abbaab() -> None:
    fig, ax = plt.subplots(figsize=(12.6, 4.8))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Top Zone: Naive Benchmark (Problematic)
    rounded_box(ax, 0.02, 0.62, 0.96, 0.30, fc=C["rose_bg"], ec=C["rose_fill"], lw=1.3, r=0.018)
    ax.text(0.04, 0.875, "常规串行测试：AAAA → BBBB（无 L2 清空 · 单一执行模式 · 缺少数值门禁）",
            fontsize=10.0, fontweight="bold", color=C["rose_line"], va="center")

    naive_blocks = [
        (0.04, "A 组 (Baseline)\n冷缓存 + 温控未稳", C["gray_fill"], C["gray_line"]),
        (0.24, "A 组继续\nBoost 频率开始回落", C["gray_fill"], C["gray_line"]),
        (0.45, "B 组 (Candidate)\n热 L2 Cache 命中失真", C["orange_fill"], C["orange_line"]),
        (0.65, "B 组继续\n含 Python Launch 抖动", C["orange_fill"], C["orange_line"]),
    ]
    for bx, label, fc, ec in naive_blocks:
        rounded_box(ax, bx, 0.66, 0.18, 0.16, fc=fc, ec=ec, lw=1.1, r=0.012)
        ax.text(bx + 0.09, 0.74, label, fontsize=8.4, ha="center", va="center", color=C["ink"])

    rounded_box(ax, 0.85, 0.66, 0.115, 0.16, fc=C["white"], ec=C["rose_line"], lw=1.2, ls="--", r=0.012)
    ax.text(0.9075, 0.74, "潜在偏差\n温漂/缓存混杂\n误差可达 ±15%", fontsize=8.0, fontweight="bold",
            color=C["rose_line"], ha="center", va="center")

    # Bottom Zone: Strict Paired ABBAAB Pipeline
    rounded_box(ax, 0.02, 0.04, 0.96, 0.53, fc=C["blue_bg"], ec=C["blue_fill"], lw=1.4, r=0.018)
    ax.text(0.04, 0.530, "本文评测流程：前置精度校验 + 对称配对 ABBAAB + 256 MiB L2 清空 + Eager / CUDA Graph 双模式",
            fontsize=10.0, fontweight="bold", color=C["blue_line"], va="center")

    # Stage 1: Accuracy Gate
    rounded_box(ax, 0.04, 0.145, 0.18, 0.34, fc=C["green_bg"], ec=C["green_line"], lw=1.3, r=0.014)
    ax.text(0.13, 0.445, "1. 精度门禁前置", fontsize=9.3, fontweight="bold", color=C["green_line"], ha="center")
    ax.text(0.13, 0.295, "FP32/FP64 参考对比\n• 零 NaN / Inf\n• cos ≥ 0.9999\n• Bitwise / Rel-L2\n• 覆盖非对齐尾块",
            fontsize=8.1, color=C["ink"], ha="center", va="center", linespacing=1.45)

    # Arrow 1->2
    ax.annotate("", xy=(0.248, 0.315), xytext=(0.225, 0.315),
                arrowprops=dict(arrowstyle="->", color=C["blue_line"], lw=1.6))

    # Stage 2: Symmetric ABBAAB Timeline
    rounded_box(ax, 0.25, 0.145, 0.49, 0.34, fc=C["white"], ec=C["blue_line"], lw=1.3, r=0.014)
    ax.text(0.495, 0.445, "2. 对称交替配对执行（抵消温漂、频漂与后台噪声）",
            fontsize=9.1, fontweight="bold", color=C["blue_line"], ha="center")

    seq = [("A", C["gray_fill"], C["gray_line"]),
           ("B", C["blue_fill"], C["blue_line"]),
           ("B", C["blue_fill"], C["blue_line"]),
           ("A", C["gray_fill"], C["gray_line"]),
           ("A", C["gray_fill"], C["gray_line"]),
           ("B", C["blue_fill"], C["blue_line"])]
    start_x = 0.27
    step_w = 0.075
    for idx, (tag, fc, ec) in enumerate(seq):
        sx = start_x + idx * step_w
        rounded_box(ax, sx, 0.335, 0.062, 0.062, fc=C["orange_bg"], ec=C["orange_fill"], lw=0.9, r=0.008)
        ax.text(sx + 0.031, 0.366, "L2 清空", fontsize=7.0, color=C["orange_line"], ha="center", va="center", fontweight="bold")
        rounded_box(ax, sx, 0.195, 0.062, 0.115, fc=fc, ec=ec, lw=1.2, r=0.01)
        ax.text(sx + 0.031, 0.252, f"Block {tag}", fontsize=8.3, color=C["ink"], ha="center", va="center", fontweight="bold")

    # Arrow 2->3
    ax.annotate("", xy=(0.768, 0.315), xytext=(0.745, 0.315),
                arrowprops=dict(arrowstyle="->", color=C["blue_line"], lw=1.6))

    # Stage 3: Statistical Verdict
    rounded_box(ax, 0.77, 0.145, 0.19, 0.34, fc=C["purple_bg"], ec=C["purple_line"], lw=1.3, r=0.014)
    ax.text(0.865, 0.445, "3. 统计验收输出", fontsize=9.3, fontweight="bold", color=C["purple_line"], ha="center")
    ax.text(0.865, 0.295, "输出三项硬指标:\n• Median / P90 (μs)\n• 配对中位加速比\n• 95% Bootstrap CI\n• 大批次防回退对照",
            fontsize=8.1, color=C["ink"], ha="center", va="center", linespacing=1.45)

    # Clean bottom caption spanning full blue container
    ax.text(0.50, 0.085, "双模式实测：Eager（含 Python / Host 调度开销）+ CUDA Graph Replay（纯 GPU 核耗时），L2 Flush Buffer = 256 MiB（远超 Hopper 50 MiB L2）",
            fontsize=8.2, color=C["muted"], ha="center", va="center", fontweight="bold")

    fig.suptitle(
        "图 2  串行基准测试与对称配对 ABBAAB 评测流程对比",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )
    save_fig(fig, "fig2_abbaab_methodology")


# =============================================================================
# FIG 3: SGLang #54712 (Merged) — SM90 MXFP4 TP=4 Sharding & Marlin Speedup
# =============================================================================
def make_fig3_sglang_54712() -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.4, 5.2), gridspec_kw={"width_ratios": [1.05, 1.35]}
    )
    fig.subplots_adjust(wspace=0.26)

    # --- Left panel: Visual diagram of TP=4 Sharding Fix & SM90 Routing ---
    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(0, 1.0)
    ax1.axis("off")
    ax1.set_title("(a) SGLang #54712：非均匀整块分片修复与 SM90 路由", fontsize=11.0, fontweight="bold", pad=10)

    # Buggy check box
    rounded_box(ax1, 0.03, 0.72, 0.94, 0.23, fc=C["rose_bg"], ec=C["rose_fill"], lw=1.2, r=0.018)
    ax1.text(0.06, 0.90, "修复前（Issue #54537）：按名义均分校验失败 + SM90 回退慢路径",
             fontsize=8.9, fontweight="bold", color=C["rose_line"], va="center")
    ax1.text(0.06, 0.79, "intermediate_size = 2880, TP = 4 → 名义宽度 2880 // 4 = 720\n720 % 32 = 16 ≠ 0 → Marlin 校验报错！默认回退 CUTLASS W4A16",
             fontsize=8.3, color=C["ink"], va="center", linespacing=1.45)

    # Fixed sharding diagram
    rounded_box(ax1, 0.03, 0.34, 0.94, 0.32, fc=C["green_bg"], ec=C["green_fill"], lw=1.3, r=0.018)
    ax1.text(0.06, 0.615, "修复后：按单卡实际加载宽度 loaded_intermediate_size 校验",
             fontsize=8.9, fontweight="bold", color=C["green_line"], va="center")

    ranks = [
        ("Rank 0", "736 ch\n(23 × 32)", C["blue_fill"], C["blue_line"]),
        ("Rank 1", "736 ch\n(23 × 32)", C["blue_fill"], C["blue_line"]),
        ("Rank 2", "736 ch\n(23 × 32)", C["blue_fill"], C["blue_line"]),
        ("Rank 3", "672 ch\n(21 × 32)", C["purple_fill"], C["purple_line"]),
    ]
    for i, (rk, txt, fc, ec) in enumerate(ranks):
        rx = 0.06 + i * 0.225
        rounded_box(ax1, rx, 0.42, 0.195, 0.155, fc=fc, ec=ec, lw=1.2, r=0.012)
        ax1.text(rx + 0.0975, 0.535, rk, fontsize=8.3, fontweight="bold", color=ec, ha="center")
        ax1.text(rx + 0.0975, 0.462, txt, fontsize=7.9, color=C["ink"], ha="center", va="center")
    ax1.text(0.50, 0.372, "总宽度 = 736×3 + 672 = 2880，每卡均严格整除 group_size=32（校验通过）",
             fontsize=7.6, fontweight="bold", color=C["green_line"], ha="center")

    # Arch Dispatch Box
    rounded_box(ax1, 0.03, 0.04, 0.94, 0.24, fc=C["blue_bg"], ec=C["blue_fill"], lw=1.2, r=0.018)
    ax1.text(0.06, 0.235, "auto 后端按硬件代际精准路由（保留用户手动覆盖）",
             fontsize=8.9, fontweight="bold", color=C["blue_line"], va="center")
    rounded_box(ax1, 0.06, 0.075, 0.42, 0.12, fc=C["white"], ec=C["blue_line"], lw=1.1, r=0.012)
    ax1.text(0.27, 0.135, "Hopper SM90 (H20 / H100)\n→ marlin (W4A16 解码最优)", fontsize=8.1,
             fontweight="bold", color=C["blue_line"], ha="center", va="center")
    rounded_box(ax1, 0.52, 0.075, 0.42, 0.12, fc=C["white"], ec=C["orange_line"], lw=1.1, r=0.012)
    ax1.text(0.73, 0.135, "Blackwell SM100 / SM120\n→ flashinfer_mxfp4 (原生 FP4)", fontsize=8.1,
             fontweight="bold", color=C["orange_line"], ha="center", va="center")

    # --- Right panel: Real 4x H20 (TP=4) Benchmark Speedup ---
    tokens = ["1", "2", "4", "32", "64", "128", "512*", "1024*"]
    x = np.arange(len(tokens))
    tp4_speedup = [1.24, 1.28, 1.27, 1.08, 1.14, 1.14, 0.86, 0.96]
    kern_speedup = [1.43, 1.47, 1.41, 1.34, 1.36, 1.31, 0.85, 0.96]

    # Shade decode win zone vs prefill crossover zone
    ax2.axvspan(-0.5, 5.5, color=C["green_bg"], alpha=0.6, zorder=0)
    ax2.axvspan(5.5, 7.5, color=C["orange_bg"], alpha=0.65, zorder=0)
    ax2.axhline(1.0, color=C["gray_line"], ls="--", lw=1.2, zorder=2)

    w = 0.36
    b1 = ax2.bar(x - w / 2, tp4_speedup, width=w, color=C["blue_fill"], edgecolor=C["blue_line"], lw=1.3,
                 label="TP4 + AllReduce 端到端提速", zorder=3)
    b2 = ax2.bar(x + w / 2, kern_speedup, width=w, color=C["green_fill"], edgecolor=C["green_line"], lw=1.3,
                 label="纯 MoE Kernel 提速", zorder=3)

    for idx_b, (bar, val) in enumerate(zip(b1, tp4_speedup)):
        dx = -0.05 if idx_b >= 6 else 0.0
        dy = 0.025 if idx_b < 6 else 0.042
        ax2.text(bar.get_x() + bar.get_width() / 2 + dx, val + dy, f"{val:.2f}×",
                 ha="center", va="bottom", fontsize=7.4, fontweight="bold",
                 color=C["blue_line"] if val >= 1.0 else C["orange_line"])
    for idx_b, (bar, val) in enumerate(zip(b2, kern_speedup)):
        dx = 0.06 if idx_b >= 6 else 0.0
        dy = 0.025 if idx_b < 6 else -0.065
        ax2.text(bar.get_x() + bar.get_width() / 2 + dx, val + dy, f"{val:.2f}×",
                 ha="center", va="bottom", fontsize=7.4, fontweight="bold",
                 color=C["green_line"] if val >= 1.0 else C["ink"])

    ax2.text(2.4, 1.62, "Decode 优势区间 (M ≤ 128, CUDA Graph)\nTP4 提速 1.08×–1.28× | Kernel 提速 1.31×–1.47×",
             fontsize=8.5, fontweight="bold", color=C["green_line"], ha="center",
             bbox=dict(boxstyle="round,pad=0.3", fc=C["white"], ec=C["green_fill"], lw=1.0))
    ax2.text(6.5, 1.30, "Prefill 交叉区间\n(M ≥ 512, Eager)\n可显式回退后端",
             fontsize=8.1, fontweight="bold", color=C["orange_line"], ha="center",
             bbox=dict(boxstyle="round,pad=0.25", fc=C["white"], ec=C["orange_fill"], lw=1.0))

    ax2.set_xticks(x)
    ax2.set_xticklabels(tokens, fontsize=9.2)
    ax2.set_ylim(0.55, 1.76)
    ax2.set_xlabel("Token 批量 M（* 标示 Eager 模式，其余为 CUDA Graph Replay）", fontsize=9.8, fontweight="bold", labelpad=6)
    ax2.set_ylabel("相对 flashinfer_mxfp4 (CUTLASS SM90) 加速比", fontsize=9.8, fontweight="bold", labelpad=6)
    ax2.set_title("(b) 4×H20 (TP=4) gpt-oss-120b 实测加速与边界（cos=0.999990）", fontsize=11.0, fontweight="bold", pad=10)
    ax2.grid(True, axis="y", alpha=0.8)
    ax2.legend(loc="lower left", frameon=True, facecolor=C["white"], edgecolor="#CBD5E1", fontsize=8.4)
    despine(ax2)

    fig.suptitle(
        "图 3  SGLang PR #54712（已合入）：4×H20（TP=4）整块分片校验修复与 Marlin 路由实测",
        fontsize=12.4,
        fontweight="bold",
        y=1.01,
    )
    save_fig(fig, "fig3_sglang_54712_marlin_sm90")


# =============================================================================
# FIG 4: Four Decode Hot-Path Anti-Patterns on H20 (2x2 Schematic)
# =============================================================================
def make_fig4_antipatterns() -> None:
    fig, ax = plt.subplots(figsize=(13.0, 6.2))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    cards = [
        (
            0.02, 0.52, C["blue_bg"], C["blue_line"], C["blue_fill"],
            "类型 1 · 隐式连续化与转置拷贝",
            "旧路径：视图切片 → .contiguous() / .reshape() 整张量搬运 → Kernel",
            "新路径：把 (stride_b, stride_h, stride_s, stride_d) 传入 Kernel 原位直读",
            "代表 PR：vLLM #72208 (1.97×) · Triton #13196 (2.49×) · FlagGems #11108",
            "消除冗余 HBM 读写，降低访存受限算子延迟",
        ),
        (
            0.52, 0.52, C["green_bg"], C["green_line"], C["green_fill"],
            "类型 2 · 小批量元数据与调度多核启动碎片",
            "旧路径：memset + (E × B) 稀疏空转 Grid / 多步 PyTorch cumsum 同步",
            "新路径：单核融合扫描（block_size_num+1 CTA / cub::BlockScan）一次产出",
            "代表 PR：Triton #13143 (1.83×–2.03×) · FlashInfer #10444 (2.18×–2.35×)",
            "减少多核 Launch 气泡与稀疏路由空转 CTA",
        ),
        (
            0.02, 0.04, C["orange_bg"], C["orange_line"], C["orange_fill"],
            "类型 3 · 冗余零初始化与通用多槽归约",
            "旧路径：torch.zeros() 全缓冲区 memset + Top-K 通用多槽排序网络",
            "新路径：全覆盖写改 torch.empty() + K==1 编译期 tl.constexpr 特化单次归约",
            "代表 PR：vLLM #73278 (1.06×–1.15×) · SGLang #55711 (1.42×–1.82×)",
            "消除冗余全局清零与高频 K=1 场景的排序开销",
        ),
        (
            0.52, 0.04, C["purple_bg"], C["purple_line"], C["purple_fill"],
            "类型 4 · SM90 Eager Dispatch 重复布局枚举",
            "旧路径：对每个 (cluster_m, cluster_n) 重复校验 swizzle/stage 并评估无效多播",
            "新路径：1×1 校验复用 + 单波次 (num_blocks ≤ SMs) 剪枝 cluster > 1 多播",
            "代表 PR：DeepGEMM #560 (1.12×–1.31×，M=4096 大批对照 1.00× 零回退)",
            "降低 Host 侧选核延迟，改善小批量 Eager 响应",
        ),
    ]

    for x, y, bg, edge, mid, title, before, after, prs, takeaway in cards:
        rounded_box(ax, x, y, 0.46, 0.42, fc=bg, ec=edge, lw=1.4, r=0.018)
        # Title ribbon
        rounded_box(ax, x + 0.018, y + 0.335, 0.424, 0.065, fc=mid, ec=edge, lw=1.0, r=0.012)
        ax.text(x + 0.032, y + 0.367, title, fontsize=9.6, fontweight="bold", color=C["ink"], va="center")

        # Before box
        rounded_box(ax, x + 0.018, y + 0.228, 0.424, 0.082, fc=C["white"], ec=C["rose_fill"], lw=1.1, r=0.01)
        ax.text(x + 0.030, y + 0.269, before, fontsize=8.1, color=C["rose_line"], va="center")

        # Arrow down
        ax.annotate("", xy=(x + 0.23, y + 0.200), xytext=(x + 0.23, y + 0.225),
                    arrowprops=dict(arrowstyle="->", color=edge, lw=1.5))

        # After box
        rounded_box(ax, x + 0.018, y + 0.115, 0.424, 0.082, fc=C["white"], ec=edge, lw=1.2, r=0.01)
        ax.text(x + 0.030, y + 0.156, after, fontsize=7.8, fontweight="bold", color=C["ink"], va="center")

        # PRs + takeaway
        ax.text(x + 0.025, y + 0.072, prs, fontsize=7.6, fontweight="bold", color=edge, va="center")
        ax.text(x + 0.025, y + 0.032, f"核心收益：{takeaway}", fontsize=8.0, color=C["muted"], va="center")

    fig.suptitle(
        "图 4  NVIDIA H20 Decode 热路径的四类典型开销与优化模式",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    save_fig(fig, "fig4_decode_four_antipatterns")


# =============================================================================
# FIG 5: Zero-Copy H20 Benchmarks (vLLM #72208 & Triton #13196)
# =============================================================================
def make_fig5_zero_copy() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.1))
    fig.subplots_adjust(wspace=0.25)

    # --- Left: vLLM #72208 Bailing Linear Decode (CUDA Graph vs Eager) ---
    labels_v = ["4×8\nStrided V", "17×8\nStrided V+Pad", "17×8\nPacked QKV", "64×8\nStrided V"]
    x1 = np.arange(len(labels_v))
    cg_base = [3.62, 5.35, 8.14, 13.30]
    cg_pr = [2.46, 4.13, 4.14, 12.16]
    cg_sp = [b / p for b, p in zip(cg_base, cg_pr)]

    w = 0.34
    b_a = ax1.bar(x1 - w / 2, cg_base, width=w, color=C["gray_fill"], edgecolor=C["gray_line"], lw=1.2, label="Baseline (含 .contiguous() / rearrange)", zorder=3)
    b_b = ax1.bar(x1 + w / 2, cg_pr, width=w, color=C["blue_fill"], edgecolor=C["blue_line"], lw=1.3, label="PR #72208 (Strided Kernel 直读直写)", zorder=3)

    for i, (ba, bb, sp) in enumerate(zip(b_a, b_b, cg_sp)):
        ax1.text(ba.get_x() + ba.get_width() / 2, ba.get_height() + 0.25, f"{cg_base[i]:.2f}", ha="center", va="bottom", fontsize=8.0, color=C["muted"])
        ax1.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.25, f"{cg_pr[i]:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C["blue_line"])
        top_y = max(cg_base[i], cg_pr[i]) + 1.15
        ax1.text(x1[i], top_y, f"{sp:.2f}×", ha="center", va="bottom", fontsize=8.8, fontweight="bold",
                 color=C["green_line"], bbox=dict(boxstyle="round,pad=0.2", fc=C["green_bg"], ec=C["green_fill"], lw=0.9))

    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels_v, fontsize=8.9)
    ax1.set_ylim(0, 16.5)
    ax1.set_ylabel("中位延迟 Median Latency (μs, 越低越好)", fontsize=9.8, fontweight="bold")
    ax1.set_title("(a) vLLM #72208：Bailing 线性解码零拷贝（CUDA Graph）", fontsize=10.8, fontweight="bold", pad=10)
    ax1.text(0.02, 0.96, "Eager 同步提速 1.47×–1.94× | 输出与隐状态 Bitwise 一致",
             transform=ax1.transAxes, fontsize=8.2, color=C["muted"], va="top")
    ax1.grid(True, axis="y", alpha=0.8)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), frameon=True, facecolor=C["white"], edgecolor="#CBD5E1", fontsize=8.2)
    despine(ax1)

    # --- Right: Triton #13196 Batched MXFP Expert Weight Quantization ---
    labels_t = ["GPT-OSS-20B\ngate/up (MXFP4)", "GPT-OSS-20B\ndown (MXFP4)", "Mixtral-8x7B\ndown (MXFP4)", "GPT-OSS-20B\ndown (MXFP8)"]
    x2 = np.arange(len(labels_t))
    t_base = [764.05, 385.62, 1297.63, 297.38]
    t_pr = [377.70, 193.25, 652.61, 119.55]
    t_sp = [b / p for b, p in zip(t_base, t_pr)]

    b_c = ax2.bar(x2 - w / 2, t_base, width=w, color=C["gray_fill"], edgecolor=C["gray_line"], lw=1.2, label="Baseline (transpose + reshape 整权拷贝)", zorder=3)
    b_d = ax2.bar(x2 + w / 2, t_pr, width=w, color=C["green_fill"], edgecolor=C["green_line"], lw=1.3, label="PR #13196 (3D program_id(2) 步长直量化)", zorder=3)

    for i, (bc, bd, sp) in enumerate(zip(b_c, b_d, t_sp)):
        ax2.text(bc.get_x() + bc.get_width() / 2, bc.get_height() + 20, f"{t_base[i]:.0f}", ha="center", va="bottom", fontsize=8.0, color=C["muted"])
        ax2.text(bd.get_x() + bd.get_width() / 2, bd.get_height() + 20, f"{t_pr[i]:.0f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C["green_line"])
        top_y = max(t_base[i], t_pr[i]) + 105
        ax2.text(x2[i], top_y, f"{sp:.2f}×", ha="center", va="bottom", fontsize=8.8, fontweight="bold",
                 color=C["blue_line"], bbox=dict(boxstyle="round,pad=0.2", fc=C["blue_bg"], ec=C["blue_fill"], lw=0.9))

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_t, fontsize=8.6)
    ax2.set_ylim(0, 1920)
    ax2.set_ylabel("中位延迟 Median Latency (μs, 越低越好)", fontsize=9.8, fontweight="bold")
    ax2.set_title("(b) Triton #13196：MoE 专家权重量化零拷贝（CUDA Graph）", fontsize=10.8, fontweight="bold", pad=10)
    ax2.text(0.02, 0.96, "Eager 同步提速 1.63×–1.86× | y_value / y_scale 布局完全一致",
             transform=ax2.transAxes, fontsize=8.2, color=C["muted"], va="top")
    ax2.grid(True, axis="y", alpha=0.8)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), frameon=True, facecolor=C["white"], edgecolor="#CBD5E1", fontsize=8.2)
    despine(ax2)

    fig.suptitle(
        "图 5  步长感知零拷贝优化在 NVIDIA H20 上的延迟对比（vLLM #72208 & Triton #13196）",
        fontsize=12.4,
        fontweight="bold",
        y=1.01,
    )
    save_fig(fig, "fig5_zero_copy_speedup_h20")


# =============================================================================
# FIG 6: 3-Panel Small-Batch Fusion, Specialized Reduction & Dispatch Pruning
# =============================================================================
def make_fig6_fusion_dispatch() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.0), gridspec_kw={"width_ratios": [1.05, 1.05, 1.15]})
    fig.subplots_adjust(wspace=0.46)

    # Panel A: Triton #13143 Ragged MoE Metadata (CUDA Graph)
    ax = axes[0]
    lbl_a = ["Mixtral\n32t / 8E", "GPT-OSS\n17t / 32E", "GPT-OSS\n64t / 32E", "DS-V3\n32t / 256E", "Skewed\nAll-in-1"]
    xa = np.arange(len(lbl_a))
    ba = [2.31, 2.31, 2.33, 2.58, 2.50]
    pa = [1.14, 1.26, 1.23, 1.41, 1.92]
    w = 0.35
    ax.bar(xa - w / 2, ba, width=w, color=C["gray_fill"], edgecolor=C["gray_line"], lw=1.1, label="Baseline (双核)", zorder=3)
    ax.bar(xa + w / 2, pa, width=w, color=C["green_fill"], edgecolor=C["green_line"], lw=1.2, label="PR #13143 (单核融合)", zorder=3)
    for i in range(len(xa)):
        ax.text(xa[i], max(ba[i], pa[i]) + 0.12, f"{ba[i]/pa[i]:.2f}×", ha="center", va="bottom",
                fontsize=8.3, fontweight="bold", color=C["green_line"])
    ax.set_xticks(xa)
    ax.set_xticklabels(lbl_a, fontsize=7.5)
    ax.set_ylim(0, 3.25)
    ax.set_ylabel("CUDA Graph 延迟 (μs)", fontsize=9.5, fontweight="bold")
    ax.set_title("(a) Triton #13143\nMoE Ragged 调度单核融合", fontsize=10.3, fontweight="bold", pad=8)
    ax.grid(True, axis="y", alpha=0.8)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor=C["white"], edgecolor="#CBD5E1")
    despine(ax)

    # Panel B: SGLang #55711 Fused Top-1 Logprob (CUDA Graph w/ L2 Flush)
    ax = axes[1]
    lbl_b = ["8×128k\nBF16 k=1", "64×152k\nBF16 k=1", "64×152k\nFP32 k=1", "256×152k\nBF16 k=1", "64×152k\nk=2 对照"]
    xb = np.arange(len(lbl_b))
    bb = [36.43, 53.34, 56.86, 132.61, 58.40]
    pb = [28.74, 37.49, 39.33, 74.38, 58.43]
    ax.bar(xb - w / 2, bb, width=w, color=C["gray_fill"], edgecolor=C["gray_line"], lw=1.1, label="Baseline (通用 Top-K)", zorder=3)
    ax.bar(xb + w / 2, pb, width=w, color=C["blue_fill"], edgecolor=C["blue_line"], lw=1.2, label="PR #55711 (K==1 特化)", zorder=3)
    for i in range(len(xb)):
        sp = bb[i] / pb[i]
        clr = C["blue_line"] if sp > 1.05 else C["muted"]
        ax.text(xb[i], max(bb[i], pb[i]) + 4.0, f"{sp:.2f}×", ha="center", va="bottom",
                fontsize=8.3, fontweight="bold", color=clr)
    ax.set_xticks(xb)
    ax.set_xticklabels(lbl_b, fontsize=7.4)
    ax.set_ylim(0, 162)
    ax.set_ylabel("Graph + L2 清空延迟 (μs)", fontsize=9.5, fontweight="bold")
    ax.set_title("(b) SGLang #55711\nFused Top-1 Logprob 特化", fontsize=10.3, fontweight="bold", pad=8)
    ax.grid(True, axis="y", alpha=0.8)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor=C["white"], edgecolor="#CBD5E1")
    despine(ax)

    # Panel C: DeepGEMM #560 + FlashInfer #10444 + vLLM #73278 Speedup Highlights
    ax = axes[2]
    lbl_c = [
        "FlashInfer #10444\npackbits (32 seg)",
        "FlashInfer #10444\nFA2 plan+run (B32)",
        "DeepGEMM #560\nFP8 1×512×7168",
        "DeepGEMM #560\nFP8 16×2048",
        "vLLM #73278\nAWQ Split-K 消零",
        "DeepGEMM #560\n4096×2048 对照",
    ]
    sp_c = [2.35, 1.33, 1.31, 1.19, 1.15, 1.00]
    fc_c = [C["green_fill"], C["green_fill"], C["purple_fill"], C["purple_fill"], C["orange_fill"], C["gray_fill"]]
    ec_c = [C["green_line"], C["green_line"], C["purple_line"], C["purple_line"], C["orange_line"], C["gray_line"]]

    yc = np.arange(len(lbl_c))[::-1]
    bars = ax.barh(yc, sp_c, height=0.58, color=fc_c, edgecolor=ec_c, lw=1.2, zorder=3)
    ax.axvline(1.0, color=C["gray_line"], ls="--", lw=1.1, zorder=2)
    for bar, val, ec in zip(bars, sp_c, ec_c):
        ax.text(val + 0.05, bar.get_y() + bar.get_height() / 2, f"{val:.2f}×",
                va="center", ha="left", fontsize=8.4, fontweight="bold", color=ec)
    ax.set_yticks(yc)
    ax.set_yticklabels(lbl_c, fontsize=7.9)
    ax.set_xlim(0, 2.85)
    ax.set_xlabel("实测加速比 Speedup (×)", fontsize=9.5, fontweight="bold")
    ax.set_title("(c) FlashInfer / DeepGEMM / vLLM\n单核扫描、剪枝与消零实测", fontsize=10.3, fontweight="bold", pad=8)
    ax.grid(True, axis="x", alpha=0.8)
    despine(ax)

    fig.suptitle(
        "图 6  小批量调度融合、Top-1 特化归约、清零消除与 Eager Dispatch 剪枝实测（NVIDIA H20）",
        fontsize=12.4,
        fontweight="bold",
        y=1.02,
    )
    save_fig(fig, "fig6_small_batch_launch_fusion")


# =============================================================================
# FIG 7: Cookbook Master Summary Panorama (All 8 Real H20 PRs)
# =============================================================================
def make_fig7_overview() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 5.6))

    items = [
        ("FlagGems #11108", "2D 行填充 ReGLU 跳过冗余拷贝", "零拷贝", 3.41, "1.38×–3.41× (Graph+L2)", "审稿中"),
        ("Triton #13196", "MoE MXFP 专家权重量化消除转置拷贝", "零拷贝", 2.49, "1.99×–2.49× (Graph)", "审稿中"),
        ("FlashInfer #10444", "segment_packbits 单核 BlockScan 融合", "调度融合", 2.35, "2.18×–2.35× (Eager)", "审稿中"),
        ("Triton #13143", "小 Batch MoE Ragged 调度单核融合", "调度融合", 2.03, "1.83×–2.03× (Graph)", "审稿中"),
        ("vLLM #72208", "Bailing 线性注意力解码步长直读零拷贝", "零拷贝", 1.97, "1.47×–1.97× (Graph/Eager)", "审稿中"),
        ("SGLang #55711", "Fused Top-1 Logprob 特化单次归约", "特化/消零", 1.82, "1.42×–1.82× (Graph/Eager)", "审稿中"),
        ("DeepGEMM #560", "SM90 Eager Dispatch 单波次布局剪枝", "架构路由", 1.31, "1.12×–1.31× (Eager)", "审稿中"),
        ("SGLang #54712", "SM90 MXFP4 → Marlin 路由 + TP4 非均匀对齐", "架构路由", 1.28, "1.24×–1.28× TP4 (Kernel 1.47×)", "已合入"),
        ("vLLM #73278", "AWQ Split-K 消除 workspace 冗余 zeros()", "特化/消零", 1.15, "1.06×–1.15× (Graph/Eager)", "审稿中"),
    ]

    cat_colors = {
        "零拷贝": (C["blue_fill"], C["blue_line"]),
        "调度融合": (C["green_fill"], C["green_line"]),
        "特化/消零": (C["orange_fill"], C["orange_line"]),
        "架构路由": (C["purple_fill"], C["purple_line"]),
    }

    y = np.arange(len(items))[::-1]
    ax.axvline(1.0, color=C["gray_line"], ls="--", lw=1.2, zorder=2)

    for idx, (pr_id, desc, cat, peak, rng, status) in enumerate(items):
        yi = y[idx]
        fc, ec = cat_colors[cat]
        ax.barh(yi, peak, height=0.58, color=fc, edgecolor=ec, lw=1.35, zorder=3)
        status_tag = "★ 已合入 main" if status == "已合入" else "社区审稿中"
        tag_clr = C["green_line"] if status == "已合入" else C["muted"]
        ax.text(
            peak + 0.06,
            yi,
            f"{rng}   [{status_tag}]",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold" if status == "已合入" else "normal",
            color=tag_clr,
        )

    ylabels = [f"{pr_id}  |  {desc}" for pr_id, desc, *_ in items]
    ax.set_yticks(y)
    ax.set_yticklabels(ylabels, fontsize=8.8)
    ax.set_xlim(0, 5.25)
    ax.set_ylim(-0.65, len(items) - 0.35)
    ax.set_xlabel("NVIDIA H20 单项代表性最高实测加速比 Peak Verified Speedup (×)", fontsize=10.0, fontweight="bold", labelpad=6)
    ax.grid(True, axis="x", alpha=0.8)

    handles = [
        mpatches.Patch(facecolor=fc, edgecolor=ec, lw=1.2, label=cat)
        for cat, (fc, ec) in cat_colors.items()
    ]
    ax.legend(handles=handles, loc="lower right", title="优化范式分类", title_fontsize=8.8,
              fontsize=8.5, frameon=True, facecolor=C["white"], edgecolor="#CBD5E1")
    despine(ax)

    fig.suptitle(
        "图 7  NVIDIA H20 实测汇总：9 项推理引擎与算子库 PR 加速比一览",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    save_fig(fig, "fig7_h20_cookbook_overview_summary")


# =============================================================================
# FIG 8: Multi-Tier KV Cache on H20 (TTFT Drop & Prefill-Decode TPOT Relief)
# =============================================================================
def make_fig8_kv_cache_multitier() -> None:
    raw = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    rows = raw["experiments"]["B"]["rows"]
    by_key = {(r["cache"], r["isl"]): r for r in rows}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2))
    fig.subplots_adjust(wspace=0.28)

    isls = [4096, 8192]
    x = np.arange(len(isls))
    w = 0.24
    configs = [
        ("baseline", "无缓存 Baseline (0% 命中)", C["gray_fill"], C["gray_line"], -w),
        ("gpu_only", "仅 GPU KV (0% 命中, LRU 抖动)", C["orange_fill"], C["orange_line"], 0.0),
        ("gpu_host", "GPU + 8 GiB Host (99.2%/99.6% 命中)", C["blue_fill"], C["blue_line"], +w),
    ]

    # --- Left Panel: TTFT p50 (bars) + p95 (diamond whisker) ---
    for key, lbl, fc, ec, dx in configs:
        p50 = [by_key[(key, isl)]["ttft_p50_ms"] for isl in isls]
        p95 = [by_key[(key, isl)]["ttft_p95_ms"] for isl in isls]
        bars = ax1.bar(x + dx, p50, width=w * 0.90, color=fc, edgecolor=ec, lw=1.3, label=lbl, zorder=3)
        for xi, v50, v95 in zip(x + dx, p50, p95):
            ax1.plot([xi, xi], [v50, v95], color=ec, lw=1.25, ls="-", zorder=4)
            ax1.scatter([xi], [v95], color=C["white"], edgecolors=ec, marker="D", s=34, lw=1.3, zorder=5)
            ax1.text(xi, v50 * 0.50, f"{v50:.0f}", ha="center", va="center", fontsize=8.0,
                     fontweight="bold", color=C["ink"], zorder=6)
            ax1.text(xi, v95 + 65, f"p95\n{v95:.0f}", ha="center", va="bottom", fontsize=7.0,
                     color=ec, fontweight="bold" if key == "gpu_host" else "normal")

    # Reduction badges
    r4 = (1.0 - by_key[("gpu_host", 4096)]["ttft_p50_ms"] / by_key[("baseline", 4096)]["ttft_p50_ms"]) * 100.0
    r8 = (1.0 - by_key[("gpu_host", 8192)]["ttft_p50_ms"] / by_key[("baseline", 8192)]["ttft_p50_ms"]) * 100.0
    ax1.annotate(
        f"TTFT p50 -{r4:.1f}%\n(p95 -71.2%)",
        xy=(0 + w, by_key[("gpu_host", 4096)]["ttft_p95_ms"] + 340),
        xytext=(0 + w + 0.02, 1880),
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color=C["green_line"],
        bbox=dict(boxstyle="round,pad=0.28", fc=C["green_bg"], ec=C["green_fill"], lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C["green_line"], lw=1.1),
        zorder=8,
    )
    ax1.annotate(
        f"TTFT p50 -{r8:.1f}%\n(p95 -74.1%)",
        xy=(1 + w, by_key[("gpu_host", 8192)]["ttft_p95_ms"] + 340),
        xytext=(1 + w - 0.02, 2380),
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color=C["green_line"],
        bbox=dict(boxstyle="round,pad=0.28", fc=C["green_bg"], ec=C["green_fill"], lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C["green_line"], lw=1.1),
        zorder=8,
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(["ISL = 4,096 tokens\n(工作集 48.8K > GPU 24.6K)", "ISL = 8,192 tokens\n(工作集 65.3K > GPU 24.6K)"], fontsize=8.9)
    ax1.set_ylim(0, 3700)
    ax1.set_ylabel("首字延迟 TTFT (ms，柱=p50，菱形=p95)", fontsize=9.6, fontweight="bold")
    ax1.set_title("(a) 超 GPU 容量回放：Host DRAM 消除 LRU 抖动", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(True, axis="y", alpha=0.8)
    ax1.legend(loc="upper left", frameon=True, facecolor=C["white"], edgecolor="#CBD5E1", fontsize=7.9)
    despine(ax1)

    # --- Right Panel: TPOT p50 & p95 showing Prefill-Decode Interference Elimination ---
    x2 = np.arange(4)
    labels_2 = ["4K\nTPOT p50", "4K\nTPOT p95", "8K\nTPOT p50", "8K\nTPOT p95"]
    for key, lbl, fc, ec, dx in configs:
        vals = [
            by_key[(key, 4096)]["tpot_p50_ms"],
            by_key[(key, 4096)]["tpot_p95_ms"],
            by_key[(key, 8192)]["tpot_p50_ms"],
            by_key[(key, 8192)]["tpot_p95_ms"],
        ]
        bars = ax2.bar(x2 + dx, vals, width=w * 0.90, color=fc, edgecolor=ec, lw=1.3, label=lbl, zorder=3)
        for xi, v in zip(x2 + dx, vals):
            ax2.text(xi, v + 0.75, f"{v:.1f}", ha="center", va="bottom", fontsize=7.3,
                     fontweight="bold" if key == "gpu_host" else "normal", color=ec)

    ax2.axhline(5.85, color=C["green_line"], ls="--", lw=1.1, alpha=0.85, zorder=2)
    ax2.annotate(
        "无干扰 Decode 基线 ~5.8 ms",
        xy=(1.52, 5.85),
        xytext=(2.0, 15.5),
        fontsize=7.8,
        fontweight="bold",
        color=C["green_line"],
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.24", fc=C["green_bg"], ec=C["green_fill"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C["green_line"], lw=1.0, connectionstyle="arc3,rad=0.12"),
        zorder=8,
    )

    ax2.text(
        1.5,
        42.6,
        "并发 3 请求波次中，缓存未命中触发完整 4K/8K Chunked Prefill，\n"
        "在 H20（148 TFLOPS）上将同卡 Decode TPOT p95 拖慢至 34-37 ms（~6×）；\n"
        "命中 Host DRAM 缓存后 TPOT p95 降至 5.87 / 5.94 ms（-82.7% / -83.8%）",
        fontsize=7.9,
        color=C["ink"],
        ha="center",
        va="center",
        linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.35", fc=C["purple_bg"], ec=C["purple_fill"], lw=1.0),
        zorder=8,
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_2, fontsize=8.8)
    ax2.set_ylim(0, 48.5)
    ax2.set_ylabel("单字生成延迟 TPOT (ms/token, 越低越好)", fontsize=9.6, fontweight="bold")
    ax2.set_title("(b) 缓存命中顺带消除 H20 同卡 Prefill-Decode 干扰", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(True, axis="y", alpha=0.8)
    despine(ax2)

    fig.suptitle(
        "图 8  单卡 NVIDIA H20（Qwen2.5-7B-Instruct BF16）多级 KV Cache 实测：TTFT 降幅与 TPOT 干扰消除",
        fontsize=12.1,
        fontweight="bold",
        y=1.01,
    )
    save_fig(fig, "fig8_h20_kv_cache_multitier")


# =============================================================================
# FIG 9: Page Alignment Sensitivity, Host RSS Watermark & H20 P:D Sizing Model
# =============================================================================
def make_fig9_page_rss_and_pd_sizing() -> None:
    raw = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    align = raw["experiments"]["B"]["alignment"]
    rss_rows = raw["experiments"]["B"]["host_rss_startups"]

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.0), gridspec_kw={"width_ratios": [1.0, 1.0, 1.15]})
    fig.subplots_adjust(wspace=0.32)

    # --- Panel (a): Off-by-one token hit-rate drop (page_size 16 vs 64) ---
    ax = axes[0]
    a_map = {(r["page_size"], r["nominal"], r["prefix_tokens"]): r["prefix_token_hit_rate"] * 100.0 for r in align}
    noms = [512, 2048, 4096]
    loss16 = [a_map[(16, n, n)] - a_map[(16, n, n - 1)] for n in noms]
    loss64 = [a_map[(64, n, n)] - a_map[(64, n, n - 1)] for n in noms]

    xa = np.arange(len(noms))
    w = 0.34
    b1 = ax.bar(xa - w / 2, loss16, width=w, color=C["blue_fill"], edgecolor=C["blue_line"], lw=1.2, label="page_size = 16 (最多失 15 tok)", zorder=3)
    b2 = ax.bar(xa + w / 2, loss64, width=w, color=C["orange_fill"], edgecolor=C["orange_line"], lw=1.2, label="page_size = 64 (最多失 63 tok)", zorder=3)
    for bar, v in zip(b1, loss16):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.25, f"-{v:.2f}pp", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color=C["blue_line"])
    for bar, v in zip(b2, loss64):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.25, f"-{v:.2f}pp", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color=C["orange_line"])

    ax.text(1.45, 9.2, "page_size=64 的\n边界失配损失\n恒为 16 的 4.2×", fontsize=8.0, fontweight="bold",
            color=C["orange_line"], ha="center",
            bbox=dict(boxstyle="round,pad=0.28", fc=C["orange_bg"], ec=C["orange_fill"], lw=0.95))
    ax.set_xticks(xa)
    ax.set_xticklabels(["512 → 511", "2048 → 2047", "4096 → 4095"], fontsize=8.5)
    ax.set_ylim(0, 14.5)
    ax.set_xlabel("前缀长度少 1 Token（+32 未共享尾）", fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Token 命中率折损 (百分点 pp)", fontsize=9.2, fontweight="bold")
    ax.set_title("(a) 分页边界对齐敏感度实测", fontsize=10.4, fontweight="bold", pad=8)
    ax.grid(True, axis="y", alpha=0.8)
    ax.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor=C["white"], edgecolor="#CBD5E1")
    despine(ax)

    # --- Panel (b): Host DRAM Quota vs Cold-Start / Peak RSS ---
    ax = axes[1]
    rss_map = {r["cache"]: r for r in rss_rows}
    order = [
        ("gpu_only", "0 GiB\n(gpu_only)"),
        ("gpu_host", "8 GiB\n(page=16)"),
        ("layout64", "8 GiB\n(page=64)"),
        ("rss_more", "16 GiB\n(page=16)"),
    ]
    xb = np.arange(len(order))
    cold = [rss_map[k]["startup_rss_peak_gib"] for k, _ in order]
    peak = [rss_map[k]["total_rss_peak_gib"] for k, _ in order]

    ax.bar(xb - w / 2, cold, width=w, color=C["green_fill"], edgecolor=C["green_line"], lw=1.2, label="冷启动 RSS 峰值", zorder=3)
    ax.bar(xb + w / 2, peak, width=w, color=C["purple_fill"], edgecolor=C["purple_line"], lw=1.2, label="全程运行 RSS 峰值*", zorder=3)
    for xi, c_v, p_v in zip(xb, cold, peak):
        ax.text(xi - w / 2, c_v + 0.45, f"{c_v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C["green_line"])
        ax.text(xi + w / 2, p_v + 0.45, f"{p_v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C["purple_line"])

    ax.text(
        0.98,
        0.96,
        "* rss_more 仅测冷启动水位\n8→16 GiB 冷启动 +7.5 GiB",
        transform=ax.transAxes,
        fontsize=7.2,
        color=C["muted"],
        ha="right",
        va="top",
        linespacing=1.35,
    )
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=8.1)
    ax.set_ylim(0, 31.5)
    ax.set_xlabel("Host KV 缓存配额与页大小", fontsize=9.0, fontweight="bold")
    ax.set_ylabel("进程树主机内存 RSS (GiB)", fontsize=9.2, fontweight="bold")
    ax.set_title("(b) 主机缓存配额与冷启动内存水位", fontsize=10.4, fontweight="bold", pad=8)
    ax.grid(True, axis="y", alpha=0.8)
    ax.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor=C["white"], edgecolor="#CBD5E1")
    despine(ax)

    # --- Panel (c): H20 vs H100 First-Order P:D Node Ratio Model (grounded in Exp B timings) ---
    ax = axes[2]
    # Grounded in Exp B single-H20 Qwen2.5-7B BF16 measurements:
    # Prefill rate on H20 ~ 9.1k tok/s (4K in ~445ms); Decode capacity per card at B=32 (TPOT ~10ms) ~ 3.2k tok/s
    # H100: ~6.0x faster compute-bound Prefill (~54k tok/s), ~0.84x HBM-bound Decode (~2.7k tok/s)
    isl_osl = np.linspace(4, 32, 200)
    h20_pd = isl_osl * (3200.0 / 9100.0) * 0.55   # conservative effective batch utilization factor
    h100_pd = isl_osl * (2700.0 / 54000.0) * 0.55

    ax.axhspan(1.0, 6.8, color=C["blue_bg"], alpha=0.55, zorder=0)
    ax.axhspan(0.0, 1.0, color=C["orange_bg"], alpha=0.55, zorder=0)
    ax.axhline(1.0, color=C["gray_line"], ls="--", lw=1.1, zorder=2)

    ax.plot(isl_osl, h20_pd, color=C["blue_line"], lw=2.5, label="NVIDIA H20（实测 4K Prefill ~445 ms）", zorder=4)
    ax.plot(isl_osl, h100_pd, color=C["orange_line"], lw=2.3, ls="-.", label="NVIDIA H100（算力 6.7× / 带宽 0.84×）", zorder=4)

    # Highlight operating workloads
    for ratio, name in [(8, "4K/512\n(1.5P:1D)"), (16, "4K/256\n(3.1P:1D)"), (32, "8K/256\n(6.2P:1D)")]:
        y_val = ratio * (3200.0 / 9100.0) * 0.55
        ax.scatter([ratio], [y_val], color=C["blue_fill"], edgecolors=C["blue_line"], s=46, lw=1.3, zorder=6)
        if ratio == 32:
            ax.text(ratio - 3.0, y_val - 0.15, name, fontsize=7.5, fontweight="bold",
                    color=C["blue_line"], ha="right", va="center")
        else:
            ax.text(ratio - 0.6, y_val + 0.45, name, fontsize=7.5, fontweight="bold",
                    color=C["blue_line"], ha="center")

    ax.text(29.5, 1.18, "Prefill 偏重区 (N_P > N_D，如 2P1D / 3P1D)", fontsize=7.4, fontweight="bold",
            color=C["blue_line"], ha="right")
    ax.text(29.5, 0.22, "Decode 偏重区 (N_P < N_D)", fontsize=7.4, fontweight="bold",
            color=C["orange_line"], ha="right")

    ax.set_xlim(3, 34)
    ax.set_ylim(0, 6.8)
    ax.set_xlabel("输入/输出长度比 ISL / OSL（一阶容量模型）", fontsize=9.0, fontweight="bold")
    ax.set_ylabel("均衡吞吐所需节点比 N_P / N_D", fontsize=9.2, fontweight="bold")
    ax.set_title("(c) H20 vs H100 的 PD 分离配比偏移", fontsize=10.4, fontweight="bold", pad=8)
    ax.grid(True, alpha=0.75)
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor=C["white"], edgecolor="#CBD5E1")
    despine(ax)

    fig.suptitle(
        "图 9  分页对齐损失、主机内存水位实测与 H20 集群 PD 分离配比推导",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    save_fig(fig, "fig9_h20_page_rss_and_pd_sizing")


if __name__ == "__main__":
    make_fig1_roofline()
    make_fig2_abbaab()
    make_fig3_sglang_54712()
    make_fig4_antipatterns()
    make_fig5_zero_copy()
    make_fig6_fusion_dispatch()
    make_fig7_overview()
    make_fig8_kv_cache_multitier()
    make_fig9_page_rss_and_pd_sizing()
    print(f"All 9 publication figures generated in {OUT_DIR}")
