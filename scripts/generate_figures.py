#!/usr/bin/env python3
"""Generate 9 publication-grade figures (300 DPI PNG + vector SVG) for
`sm90-h20-llm-perf-cookbook` Parts 1, 2 & 3.

Unified editorial palette harmonized directly with the conceptual diagrams
(`concept_*.png`): deep slate-navy ink, steel blue, warm amber/sand,
muted eucalyptus teal, and calm slate-indigo on crisp white surfaces.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_JSON = ROOT_DIR / "benchmarks" / "data" / "h20_part3_results.json"

# Unified editorial palette harmonized with concept_*.png illustrations
C: Dict[str, str] = {
    # Primary Steel Blue (H20 / Optimized / Decode / Zero-Copy)
    "blue_line": "#1E5B8C",
    "blue_fill": "#7DB0D6",
    "blue_soft": "#C8DCEA",
    "blue_bg": "#F0F6FB",
    # Warm Amber / Sand (H100 / Prefill / GPU-only Contention / Page=64)
    "amber_line": "#B65F1A",
    "amber_fill": "#F0C382",
    "amber_soft": "#F8E3C0",
    "amber_bg": "#FDF6EB",
    # Muted Eucalyptus Teal (Empirical H20 / Speedup Badges / Fusion / Cold RSS)
    "teal_line": "#1E6F62",
    "teal_fill": "#82C2B6",
    "teal_soft": "#CAE6E0",
    "teal_bg": "#EDF7F5",
    # Calm Slate-Indigo (Arch Routing / Peak RSS / DeepGEMM)
    "indigo_line": "#4A568C",
    "indigo_fill": "#A7B0D9",
    "indigo_soft": "#D7DCF0",
    "indigo_bg": "#F2F4FA",
    # Editorial Brick-Rose (Pre-fix Bug / Anti-pattern Warning)
    "rose_line": "#A63340",
    "rose_fill": "#E8ABB3",
    "rose_bg": "#FDF2F3",
    # Cool Slate Gray (Baseline / Control)
    "gray_line": "#526478",
    "gray_fill": "#D4DEE7",
    "gray_bg": "#F6F8FA",
    # Structural Neutrals
    "navy": "#0F243C",
    "ink": "#1E2E42",
    "muted": "#526478",
    "spine": "#708499",
    "grid": "#E4ECF3",
    "border": "#CBD5E1",
    "white": "#FFFFFF",
}


def configure_style(lang: str) -> None:
    fonts = (
        ["Hiragino Sans GB", "Helvetica Neue", "Arial Unicode MS", "DejaVu Sans"]
        if lang == "zh"
        else ["Helvetica Neue", "Arial", "DejaVu Sans"]
    )
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": fonts,
            "mathtext.fontset": "dejavusans",
            "axes.unicode_minus": False,
            "figure.facecolor": C["white"],
            "axes.facecolor": C["white"],
            "axes.edgecolor": C["spine"],
            "axes.linewidth": 0.85,
            "axes.labelcolor": C["ink"],
            "axes.titlecolor": C["navy"],
            "text.color": C["ink"],
            "xtick.color": C["muted"],
            "ytick.color": C["muted"],
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "grid.color": C["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "legend.frameon": True,
            "legend.facecolor": C["white"],
            "legend.edgecolor": C["border"],
            "legend.framealpha": 0.96,
            "svg.fonttype": "path",
        }
    )


def despine(ax, *, keep_right: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    if not keep_right:
        ax.spines["right"].set_visible(False)


def save_fig(fig: plt.Figure, out_dir: Path, stem: str, prefix: str = "") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.16, facecolor=C["white"])
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.16, facecolor=C["white"])
    plt.close(fig)
    print(f"Saved {prefix}{png_path.name} + {prefix}{svg_path.name}")


def rounded_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str,
    ec: str,
    lw: float = 1.15,
    r: float = 0.018,
    ls: str = "-",
    zorder: int = 2,
    pad: float = 0.006,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size={r}",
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
def make_fig1_roofline(lang: str, out_dir: Path, prefix: str) -> None:
    zh = lang == "zh"
    raw = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    exp_c = raw["experiments"]["C"]["rows"]
    flushed = [r for r in exp_c if r["l2_flush_mib"] == 256]
    unflushed = {r["m"]: r for r in exp_c if r["l2_flush_mib"] == 0}

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.8, 5.55), gridspec_kw={"width_ratios": [1.28, 1.15]}
    )
    fig.subplots_adjust(wspace=0.31)

    # --- Panel (a): Log-Log Roofline + 12 L2-flushed real H20 GEMM points ---
    ai = np.logspace(-0.15, 3.38, 600)
    h100_roof = np.minimum(989.0, ai * 3.35)
    h20_theo = np.minimum(148.0, ai * 4.00)
    h20_emp = np.minimum(135.23, ai * 2.869)

    ax1.axvspan(37.0, 295.2, color=C["amber_bg"], alpha=0.92, zorder=0)
    ax1.axvline(37.0, color=C["blue_line"], ls=":", lw=1.0, alpha=0.72, zorder=1)
    ax1.axvline(47.1, color=C["teal_line"], ls="-.", lw=1.05, alpha=0.80, zorder=1)
    ax1.axvline(295.2, color=C["amber_line"], ls=":", lw=1.0, alpha=0.78, zorder=1)

    ax1.loglog(
        ai, h100_roof, color=C["amber_line"], lw=2.2, zorder=3,
        label="H100 SXM 理论 (989 TF, 3.35 TB/s)" if zh else "H100 SXM Theoretical (989 TF, 3.35 TB/s)",
    )
    ax1.loglog(
        ai, h20_theo, color=C["blue_line"], lw=1.85, ls="--", zorder=4,
        label="H20 SXM 理论 (148 TF, 4.00 TB/s)" if zh else "H20 SXM Theoretical (148 TF, 4.00 TB/s)",
    )
    ax1.loglog(
        ai, h20_emp, color=C["teal_line"], lw=2.15, zorder=5,
        label="H20 实测包络 (135.2 TF, 2.87 TB/s)" if zh else "H20 Empirical Envelope (135.2 TF, 2.87 TB/s)",
    )

    meas_ai = [r["arithmetic_intensity_flop_per_byte"] for r in flushed]
    meas_tf = [r["effective_tflops"] for r in flushed]
    ax1.scatter(
        meas_ai, meas_tf,
        color=C["blue_fill"], edgecolors=C["blue_line"],
        s=54, lw=1.25, zorder=7,
        label="H20 BF16 GEMM 实测 (M=1-2048, 清 L2)" if zh else "H20 BF16 GEMM Measured (M=1-2048, L2 flushed)",
    )

    # Ridge markers
    ax1.scatter([37.0], [148.0], color=C["blue_line"], s=48, marker="s", zorder=6, edgecolors=C["white"], lw=1.0)
    ax1.scatter([47.1], [135.23], color=C["teal_line"], s=56, marker="D", zorder=8, edgecolors=C["white"], lw=1.0)
    ax1.scatter([295.2], [989.0], color=C["amber_line"], s=48, marker="s", zorder=6, edgecolors=C["white"], lw=1.0)

    # Zero-collision callouts placed purely in open regions
    # 1) Top banner strictly ABOVE the H100 roof inside the shaded interval
    ax1.text(
        104.0, 2220.0,
        "瓶颈转移区间 (37-295 FLOP/B)\nH100: Memory-bound | H20: Compute-bound"
        if zh
        else "Bottleneck Inversion (37-295 FLOP/B)\nH100: Memory-bound | H20: Compute-bound",
        fontsize=7.9, fontweight="bold", color=C["amber_line"],
        ha="center", va="center", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.34", fc=C["white"], ec=C["amber_fill"], lw=1.05),
        zorder=9,
    )

    # 2) H20 theoretical vs empirical ridge (clean open area upper-left)
    ax1.annotate(
        "H20 理论拐点 37.0\n实测拐点 ~47.1 F/B" if zh else "H20 Theo Ridge: 37.0\nEmpirical: ~47.1 F/B",
        xy=(46.0, 142.0), xytext=(5.6, 520.0),
        fontsize=7.8, fontweight="bold", color=C["teal_line"],
        ha="center", va="center", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.28", fc=C["teal_bg"], ec=C["teal_fill"], lw=0.95),
        arrowprops=dict(arrowstyle="->", color=C["teal_line"], lw=1.05, connectionstyle="arc3,rad=-0.15"),
        zorder=9,
    )

    # 3) H100 ridge (clean open area right of H100 corner, between 148 and 989)
    ax1.annotate(
        "H100 拐点\n295.2 F/B" if zh else "H100 Ridge\n295.2 F/B",
        xy=(302.0, 965.0), xytext=(620.0, 560.0),
        fontsize=7.9, fontweight="bold", color=C["amber_line"],
        ha="center", va="center", linespacing=1.3,
        bbox=dict(boxstyle="round,pad=0.24", fc=C["amber_bg"], ec=C["amber_fill"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C["amber_line"], lw=1.05, connectionstyle="arc3,rad=0.12"),
        zorder=9,
    )

    # 4) M=16 point (open left space)
    ax1.annotate(
        "M=16 (44.5 TF)",
        xy=(15.4, 44.5), xytext=(2.8, 86.0),
        fontsize=7.6, color=C["ink"], ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=C["muted"], lw=0.9),
        zorder=9,
    )

    # 5) M=64 saturation knee (open area below knee, clear of bottom-right legend)
    ax1.annotate(
        "M=64 (117.3 TF)\n进入算力饱和区" if zh else "M=64 (117.3 TF)\nCompute-saturated",
        xy=(62.74, 112.0), xytext=(125.0, 36.0),
        fontsize=7.6, color=C["ink"], ha="center", va="center", linespacing=1.3,
        bbox=dict(boxstyle="round,pad=0.24", fc=C["white"], ec=C["border"], lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C["muted"], lw=0.9, connectionstyle="arc3,rad=-0.12"),
        zorder=9,
    )

    # 6) M=2048 peak point (far right, cleanly below H100 ridge annotation)
    ax1.annotate(
        "M=2048\n135.2 TF (91% 峰值)" if zh else "M=2048\n135.2 TF (91% peak)",
        xy=(1246.61, 143.0), xytext=(1180.0, 315.0),
        fontsize=7.7, fontweight="bold", color=C["blue_line"],
        ha="center", va="center", linespacing=1.3,
        arrowprops=dict(arrowstyle="->", color=C["blue_line"], lw=1.0),
        zorder=9,
    )

    ax1.set_xlim(0.75, 2500)
    ax1.set_ylim(2.0, 4200)
    ax1.set_xlabel(
        "算术强度 Arithmetic Intensity (FLOP / Byte, BF16)" if zh else "Arithmetic Intensity (FLOP / Byte, BF16)",
        fontsize=9.3, fontweight="bold", labelpad=6,
    )
    ax1.set_ylabel(
        "算力吞吐 Performance (TFLOPS)" if zh else "Throughput (TFLOPS)",
        fontsize=9.3, fontweight="bold", labelpad=6,
    )
    ax1.set_title(
        "(a) SM90 理论 Roofline 与 H20 真机 BF16 GEMM 实测" if zh else "(a) SM90 Roofline & H20 BF16 GEMM Measurements",
        fontsize=10.5, fontweight="bold", pad=10,
    )
    ax1.grid(True, which="major", alpha=0.85, zorder=1)
    ax1.legend(loc="lower right", fontsize=7.4, borderpad=0.45)
    despine(ax1)

    # --- Panel (b): Effective TFLOPS & Bandwidth vs Batch M + L2 Flush Sensitivity ---
    ms = [r["m"] for r in flushed]
    x = np.arange(len(ms))
    tfs = [r["effective_tflops"] for r in flushed]
    bws = [r["effective_io_gbps"] / 1000.0 for r in flushed]

    ax2_r = ax2.twinx()
    ax2.axvspan(-0.48, 5.5, color=C["blue_bg"], alpha=0.65, zorder=0)
    ax2.axvspan(5.5, len(ms) - 0.52, color=C["amber_bg"], alpha=0.65, zorder=0)
    ax2.axvline(5.5, color=C["spine"], ls="--", lw=1.05, zorder=2)

    l1 = ax2.plot(
        x, tfs, color=C["blue_line"], marker="o", ms=5.6,
        mfc=C["blue_fill"], mec=C["blue_line"], mew=1.25, lw=2.15, zorder=5,
        label="有效算力 (TFLOPS, 左轴)" if zh else "Effective Compute (TFLOPS, Left)",
    )
    l2 = ax2_r.plot(
        x, bws, color=C["teal_line"], marker="s", ms=5.2,
        mfc=C["teal_fill"], mec=C["teal_line"], mew=1.25, lw=2.05, zorder=4,
        label="有效 I/O 带宽 (TB/s, 右轴)" if zh else "Effective I/O BW (TB/s, Right)",
    )

    # Clean top zone banners well above curves (ylim=168 vs max 135.2)
    ax2.text(
        2.5, 160.5,
        "访存受限区 (M ≤ 32)\n带宽 2.73-2.87 TB/s" if zh else "Memory-bound (M ≤ 32)\n2.73-2.87 TB/s",
        fontsize=7.9, fontweight="bold", color=C["blue_line"],
        ha="center", va="top", linespacing=1.3,
    )
    ax2.text(
        8.5, 160.5,
        "算力受限区 (M ≥ 64)\n算力 117-135 TFLOPS" if zh else "Compute-bound (M ≥ 64)\n117-135 TFLOPS",
        fontsize=7.9, fontweight="bold", color=C["amber_line"],
        ha="center", va="top", linespacing=1.3,
    )

    # L2 flush sensitivity box in clean empty right-middle ocean (x=7.5..11, y=45..100)
    m16_f = next(r for r in flushed if r["m"] == 16)
    m16_u = unflushed[16]
    m64_f = next(r for r in flushed if r["m"] == 64)
    m64_u = unflushed[64]
    pct16 = (m16_f["p50_us"] / m16_u["p50_us"] - 1.0) * 100.0
    pct64 = abs(m64_f["p50_us"] / m64_u["p50_us"] - 1.0) * 100.0
    l2_note = (
        f"L2 清空对照 (256 MiB)\n"
        f"M=16: {m16_u['p50_us']:.2f} → {m16_f['p50_us']:.2f} μs (+{pct16:.2f}%)\n"
        f"M=64: {m64_u['p50_us']:.2f} → {m64_f['p50_us']:.2f} μs (差 {pct64:.2f}%)"
        if zh
        else f"256 MiB L2 Flush Effect\n"
        f"M=16: {m16_u['p50_us']:.2f} -> {m16_f['p50_us']:.2f} μs (+{pct16:.2f}%)\n"
        f"M=64: {m64_u['p50_us']:.2f} -> {m64_f['p50_us']:.2f} μs (Δ {pct64:.2f}%)"
    )
    ax2.text(
        0.98, 0.58, l2_note,
        transform=ax2.transAxes, fontsize=7.1, color=C["ink"],
        ha="right", va="center", linespacing=1.40,
        bbox=dict(boxstyle="round,pad=0.30", fc=C["white"], ec=C["border"], lw=0.95),
        zorder=8,
    )

    x_labels = [str(m) if m < 1024 else f"{m // 1024}K" for m in ms]
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=8.3)
    ax2.set_xlim(-0.48, len(ms) - 0.52)
    ax2.set_ylim(0, 168)
    ax2_r.set_ylim(0, 3.62)
    ax2.set_xlabel(
        "批量大小 M（BF16 GEMM, K=4096, N=14336, 96 次采样）"
        if zh
        else "Batch Size M (BF16 GEMM, K=4096, N=14336, 96 samples)",
        fontsize=9.2, fontweight="bold", labelpad=6,
    )
    ax2.set_ylabel(
        "有效算力 Effective TFLOPS" if zh else "Effective Compute (TFLOPS)",
        fontsize=9.3, fontweight="bold", color=C["blue_line"], labelpad=6,
    )
    ax2_r.set_ylabel(
        "有效 I/O 带宽 Effective TB/s" if zh else "Effective I/O Bandwidth (TB/s)",
        fontsize=9.3, fontweight="bold", color=C["teal_line"], labelpad=6,
    )
    ax2.tick_params(axis="y", colors=C["blue_line"])
    ax2_r.tick_params(axis="y", colors=C["teal_line"])
    ax2.set_title(
        "(b) H20 算力/带宽实测拐点与 L2 清空敏感度" if zh else "(b) H20 Compute/BW Crossover & L2 Flush Sensitivity",
        fontsize=10.5, fontweight="bold", pad=10,
    )
    ax2.grid(True, axis="y", alpha=0.8, zorder=1)
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)
    ax2.spines["left"].set_color(C["blue_line"])
    ax2_r.spines["right"].set_color(C["teal_line"])

    lines = l1 + l2
    ax2.legend(
        lines, [ln.get_label() for ln in lines],
        loc="center left", bbox_to_anchor=(0.015, 0.52),
        fontsize=7.4, borderpad=0.42,
    )

    fig.suptitle(
        "图 1  NVIDIA H20 与 H100 的 BF16 Roofline 及真机 14 组 GEMM 实测验证"
        if zh
        else "Figure 1. NVIDIA H20 vs H100 BF16 Roofline and 14-Point Hardware GEMM Verification",
        fontsize=12.4, fontweight="bold", color=C["navy"], y=1.01,
    )
    save_fig(fig, out_dir, "fig1_h100_vs_h20_roofline", prefix)


# =============================================================================
# FIG 2: Naive Sequential Timing vs Paired ABBAAB + L2 Flush + Accuracy Gate
# =============================================================================
def make_fig2_abbaab(lang: str, out_dir: Path, prefix: str) -> None:
    zh = lang == "zh"
    fig, ax = plt.subplots(figsize=(13.2, 4.9))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Top Zone: Naive Benchmark
    rounded_box(ax, 0.02, 0.62, 0.96, 0.31, fc=C["rose_bg"], ec=C["rose_fill"], lw=1.2, r=0.016)
    ax.text(
        0.04, 0.885,
        "常规串行测试：AAAA → BBBB（无 L2 清空 · 单一执行模式 · 缺少数值门禁）"
        if zh
        else "Naive Sequential Timing: AAAA -> BBBB (No L2 Flush · Single Mode · No Accuracy Gate)",
        fontsize=9.8, fontweight="bold", color=C["rose_line"], va="center",
    )

    naive_blocks = (
        [
            (0.04, "A 组 (Baseline)\n冷缓存 + 温控未稳", C["gray_fill"], C["gray_line"]),
            (0.24, "A 组继续\nBoost 频率开始回落", C["gray_fill"], C["gray_line"]),
            (0.45, "B 组 (Candidate)\n热 L2 Cache 命中失真", C["amber_fill"], C["amber_line"]),
            (0.65, "B 组继续\n含 Python Launch 抖动", C["amber_fill"], C["amber_line"]),
        ]
        if zh
        else [
            (0.04, "Group A (Baseline)\nCold L2 + ramp-up", C["gray_fill"], C["gray_line"]),
            (0.24, "Group A (cont.)\nBoost clocks drop", C["gray_fill"], C["gray_line"]),
            (0.45, "Group B (Candidate)\nWarm L2 hit bias", C["amber_fill"], C["amber_line"]),
            (0.65, "Group B (cont.)\nHost launch jitter", C["amber_fill"], C["amber_line"]),
        ]
    )
    for bx, label, fc, ec in naive_blocks:
        rounded_box(ax, bx, 0.66, 0.18, 0.165, fc=fc, ec=ec, lw=1.05, r=0.012)
        ax.text(bx + 0.09, 0.742, label, fontsize=8.1, ha="center", va="center", color=C["navy"])

    rounded_box(ax, 0.85, 0.66, 0.115, 0.165, fc=C["white"], ec=C["rose_line"], lw=1.15, ls="--", r=0.012)
    ax.text(
        0.9075, 0.742,
        "潜在偏差\n温漂/缓存混杂\n误差可达 ±15%" if zh else "Confounded\nClock/L2 drift\nup to ±15%",
        fontsize=7.8, fontweight="bold", color=C["rose_line"], ha="center", va="center",
    )

    # Bottom Zone: Strict Paired ABBAAB Pipeline
    rounded_box(ax, 0.02, 0.04, 0.96, 0.535, fc=C["blue_bg"], ec=C["blue_soft"], lw=1.3, r=0.016)
    ax.text(
        0.04, 0.535,
        "本文评测流程：前置精度校验 + 对称配对 ABBAAB + 256 MiB L2 清空 + Eager / CUDA Graph 双模式"
        if zh
        else "Cookbook Protocol: Accuracy Gate + Paired ABBAAB + 256 MiB L2 Flush + Eager / CUDA Graph",
        fontsize=9.8, fontweight="bold", color=C["navy"], va="center",
    )

    rounded_box(ax, 0.04, 0.145, 0.18, 0.34, fc=C["teal_bg"], ec=C["teal_line"], lw=1.2, r=0.014)
    ax.text(0.13, 0.445, "1. 精度门禁前置" if zh else "1. Accuracy Gate", fontsize=9.1, fontweight="bold", color=C["teal_line"], ha="center")
    ax.text(
        0.13, 0.292,
        "FP32/FP64 参考对比\n• 零 NaN / Inf\n• cos ≥ 0.9999\n• Bitwise / Rel-L2\n• 覆盖非对齐尾块"
        if zh
        else "FP32/FP64 Reference\n• Zero NaN / Inf\n• cos ≥ 0.9999\n• Bitwise / Rel-L2\n• Unaligned tails",
        fontsize=7.9, color=C["ink"], ha="center", va="center", linespacing=1.45,
    )

    ax.annotate("", xy=(0.246, 0.315), xytext=(0.226, 0.315),
                arrowprops=dict(arrowstyle="->", color=C["navy"], lw=1.5))

    rounded_box(ax, 0.25, 0.145, 0.49, 0.34, fc=C["white"], ec=C["blue_line"], lw=1.2, r=0.014)
    ax.text(
        0.495, 0.445,
        "2. 对称交替配对执行（抵消温漂、频漂与后台噪声）"
        if zh
        else "2. Symmetric Interleaved Execution (Cancels Thermal & Clock Drift)",
        fontsize=8.9, fontweight="bold", color=C["blue_line"], ha="center",
    )

    seq = [
        ("A", C["gray_fill"], C["gray_line"]),
        ("B", C["blue_fill"], C["blue_line"]),
        ("B", C["blue_fill"], C["blue_line"]),
        ("A", C["gray_fill"], C["gray_line"]),
        ("A", C["gray_fill"], C["gray_line"]),
        ("B", C["blue_fill"], C["blue_line"]),
    ]
    for idx, (tag, fc, ec) in enumerate(seq):
        sx = 0.27 + idx * 0.075
        rounded_box(ax, sx, 0.335, 0.062, 0.062, fc=C["amber_bg"], ec=C["amber_fill"], lw=0.9, r=0.008)
        ax.text(sx + 0.031, 0.366, "L2 清空" if zh else "L2 Flush", fontsize=6.9, color=C["amber_line"], ha="center", va="center", fontweight="bold")
        rounded_box(ax, sx, 0.195, 0.062, 0.115, fc=fc, ec=ec, lw=1.15, r=0.010)
        ax.text(sx + 0.031, 0.252, f"Block {tag}", fontsize=8.1, color=C["navy"], ha="center", va="center", fontweight="bold")

    ax.annotate("", xy=(0.766, 0.315), xytext=(0.746, 0.315),
                arrowprops=dict(arrowstyle="->", color=C["navy"], lw=1.5))

    rounded_box(ax, 0.77, 0.145, 0.19, 0.34, fc=C["indigo_bg"], ec=C["indigo_line"], lw=1.2, r=0.014)
    ax.text(0.865, 0.445, "3. 统计验收输出" if zh else "3. Statistical Verdict", fontsize=9.1, fontweight="bold", color=C["indigo_line"], ha="center")
    ax.text(
        0.865, 0.292,
        "输出三项硬指标:\n• Median / P90 (μs)\n• 配对中位加速比\n• 95% Bootstrap CI\n• 大批次防回退对照"
        if zh
        else "Reported Metrics:\n• Median / P90 (μs)\n• Paired Median Speedup\n• 95% Bootstrap CI\n• Large-M Guard",
        fontsize=7.9, color=C["ink"], ha="center", va="center", linespacing=1.45,
    )

    ax.text(
        0.50, 0.088,
        "双模式实测：Eager（含 Host 调度开销）+ CUDA Graph Replay（纯 GPU 核耗时），L2 Flush Buffer = 256 MiB（远超 Hopper 50 MiB L2）"
        if zh
        else "Dual-mode timing: Eager (includes Host dispatch) + CUDA Graph Replay (pure GPU kernel), L2 Flush = 256 MiB (> 50 MiB Hopper L2)",
        fontsize=8.0, color=C["muted"], ha="center", va="center", fontweight="bold",
    )

    fig.suptitle(
        "图 2  串行基准测试与对称配对 ABBAAB 评测流程对比"
        if zh
        else "Figure 2. Naive Sequential Timing vs Paired ABBAAB Micro-Benchmark Protocol",
        fontsize=12.4, fontweight="bold", color=C["navy"], y=0.985,
    )
    save_fig(fig, out_dir, "fig2_abbaab_methodology", prefix)


# =============================================================================
# FIG 3: SGLang #54712 (Merged) — SM90 MXFP4 TP=4 Sharding & Marlin Speedup
# =============================================================================
def make_fig3_sglang_54712(lang: str, out_dir: Path, prefix: str) -> None:
    zh = lang == "zh"
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.8, 5.55), gridspec_kw={"width_ratios": [1.06, 1.38]}
    )
    fig.subplots_adjust(wspace=0.22)

    # --- Panel (a): Clean navy-framed diagram harmonized with concept_hopper_whole_block_sharding ---
    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(0, 1.0)
    ax1.axis("off")
    ax1.set_title(
        "(a) SGLang #54712：整块分片校验修复与 SM90 路由"
        if zh
        else "(a) SGLang #54712: Whole-Block Sharding & SM90 Routing",
        fontsize=10.5, fontweight="bold", color=C["navy"], pad=10,
    )

    # Card 1: Before fix (Issue #54537)
    rounded_box(ax1, 0.02, 0.72, 0.96, 0.24, fc=C["rose_bg"], ec=C["rose_fill"], lw=1.15, r=0.018, pad=0.004)
    ax1.text(
        0.05, 0.905,
        "修复前（Issue #54537）：名义均分校验失败 + SM90 回退慢路径"
        if zh
        else "Before Fix (Issue #54537): Equal-Split Check Fails + Slow Fallback",
        fontsize=8.4, fontweight="bold", color=C["rose_line"], va="center",
    )
    ax1.text(
        0.05, 0.795,
        "intermediate_size = 2880, TP = 4 → 名义宽度 2880 // 4 = 720\n"
        "720 % 32 = 16 ≠ 0 → Marlin 校验报错，默认回退 CUTLASS W4A16"
        if zh
        else "intermediate_size = 2880, TP = 4 -> nominal width 2880 // 4 = 720\n"
        "720 % 32 = 16 ≠ 0 -> Marlin check fails; falls back to CUTLASS W4A16",
        fontsize=7.8, color=C["ink"], va="center", linespacing=1.45,
    )

    # Card 2: After fix (loaded_intermediate_size) — colors match concept_hopper_whole_block_sharding
    rounded_box(ax1, 0.02, 0.33, 0.96, 0.34, fc=C["teal_bg"], ec=C["teal_fill"], lw=1.2, r=0.018, pad=0.004)
    ax1.text(
        0.05, 0.625,
        "修复后：按单卡实际加载宽度 loaded_intermediate_size 校验"
        if zh
        else "After Fix: Validate Actual Per-Rank loaded_intermediate_size",
        fontsize=8.4, fontweight="bold", color=C["teal_line"], va="center",
    )

    ranks = [
        ("Rank 0", "736 ch\n(23 × 32)", C["blue_fill"], C["blue_line"]),
        ("Rank 1", "736 ch\n(23 × 32)", C["blue_soft"], C["blue_line"]),
        ("Rank 2", "736 ch\n(23 × 32)", C["blue_fill"], C["blue_line"]),
        ("Rank 3", "672 ch\n(21 × 32)", C["amber_fill"], C["amber_line"]),
    ]
    for i, (rk, txt, fc, ec) in enumerate(ranks):
        rx = 0.05 + i * 0.228
        rounded_box(ax1, rx, 0.425, 0.205, 0.155, fc=fc, ec=ec, lw=1.15, r=0.012, pad=0.004)
        ax1.text(rx + 0.1025, 0.542, rk, fontsize=8.1, fontweight="bold", color=C["navy"], ha="center", va="center")
        ax1.text(rx + 0.1025, 0.468, txt, fontsize=7.6, color=C["ink"], ha="center", va="center", linespacing=1.25)

    # Crisp centered footer strictly inside card bounds
    ax1.text(
        0.50, 0.372,
        "总宽 736×3 + 672 = 2880，各卡严格整除 group_size = 32（校验通过）"
        if zh
        else "Total 736×3 + 672 = 2880; every rank divisible by group_size = 32 (Pass)",
        fontsize=7.6, fontweight="bold", color=C["teal_line"], ha="center", va="center",
    )

    # Card 3: Architecture Dispatch
    rounded_box(ax1, 0.02, 0.03, 0.96, 0.25, fc=C["blue_bg"], ec=C["blue_soft"], lw=1.2, r=0.018, pad=0.004)
    ax1.text(
        0.05, 0.238,
        "auto 后端按硬件代际路由（保留用户显式参数覆盖）"
        if zh
        else "auto Backend Routing by Architecture (Manual Override Preserved)",
        fontsize=8.4, fontweight="bold", color=C["navy"], va="center",
    )
    rounded_box(ax1, 0.05, 0.065, 0.43, 0.125, fc=C["white"], ec=C["blue_line"], lw=1.1, r=0.012, pad=0.004)
    ax1.text(
        0.265, 0.127,
        "Hopper SM90 (H20 / H100)\n→ marlin (W4A16 解码最优)"
        if zh
        else "Hopper SM90 (H20 / H100)\n-> marlin (Fast W4A16 Decode)",
        fontsize=7.8, fontweight="bold", color=C["blue_line"], ha="center", va="center", linespacing=1.32,
    )
    rounded_box(ax1, 0.52, 0.065, 0.43, 0.125, fc=C["white"], ec=C["amber_line"], lw=1.1, r=0.012, pad=0.004)
    ax1.text(
        0.735, 0.127,
        "Blackwell SM100 / SM120\n→ flashinfer_mxfp4 (原生 FP4)"
        if zh
        else "Blackwell SM100 / SM120\n-> flashinfer_mxfp4 (Native FP4)",
        fontsize=7.8, fontweight="bold", color=C["amber_line"], ha="center", va="center", linespacing=1.32,
    )

    # --- Panel (b): Diverging Speedup Bars Anchored at 1.0x Baseline (ZERO Collisions!) ---
    tokens = ["1", "2", "4", "32", "64", "128", "512*", "1024*"]
    x = np.arange(len(tokens))
    tp4_speedup = [1.24, 1.28, 1.27, 1.08, 1.14, 1.14, 0.86, 0.96]
    kern_speedup = [1.43, 1.47, 1.41, 1.34, 1.36, 1.31, 0.85, 0.96]

    ax2.axvspan(-0.52, 5.5, color=C["teal_bg"], alpha=0.52, zorder=0)
    ax2.axvspan(5.5, 7.52, color=C["amber_bg"], alpha=0.58, zorder=0)
    ax2.axhline(1.0, color=C["navy"], ls="--", lw=1.15, zorder=4)

    w = 0.35
    gap = 0.195
    # Diverging bars from 1.0x so gains grow up and prefill crossover grows down
    tp4_heights = [v - 1.0 for v in tp4_speedup]
    kern_heights = [v - 1.0 for v in kern_speedup]
    tp4_fc = [C["blue_fill"] if v >= 1.0 else C["amber_soft"] for v in tp4_speedup]
    tp4_ec = [C["blue_line"] if v >= 1.0 else C["amber_line"] for v in tp4_speedup]
    kern_fc = [C["teal_fill"] if v >= 1.0 else C["amber_fill"] for v in kern_speedup]
    kern_ec = [C["teal_line"] if v >= 1.0 else C["amber_line"] for v in kern_speedup]

    ax2.bar(
        x - gap, tp4_heights, bottom=1.0, width=w,
        color=tp4_fc, edgecolor=tp4_ec, lw=1.15, zorder=3,
    )
    ax2.bar(
        x + gap, kern_heights, bottom=1.0, width=w,
        color=kern_fc, edgecolor=kern_ec, lw=1.15, zorder=3,
    )

    # Zero-collision value annotations: >1.0 above tip, <1.0 cleanly below tip
    for i, (v1, v2) in enumerate(zip(tp4_speedup, kern_speedup)):
        if v1 >= 1.0:
            ax2.text(
                x[i] - gap - 0.02, v1 + 0.016, f"{v1:.2f}×",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C["blue_line"], zorder=6,
            )
        else:
            ax2.text(
                x[i] - gap - 0.05, v1 - 0.016, f"{v1:.2f}×",
                ha="center", va="top", fontsize=7.0, fontweight="bold", color=C["amber_line"], zorder=6,
            )

        if v2 >= 1.0:
            ax2.text(
                x[i] + gap + 0.02, v2 + 0.016, f"{v2:.2f}×",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C["teal_line"], zorder=6,
            )
        else:
            ax2.text(
                x[i] + gap + 0.05, v2 - 0.016, f"{v2:.2f}×",
                ha="center", va="top", fontsize=7.0, fontweight="bold", color=C["ink"], zorder=6,
            )

    # Clean summary callouts in generous top headroom
    ax2.text(
        2.45, 1.66,
        "Decode 优势区间 (M ≤ 128, CUDA Graph)\nTP4 提速 1.08×-1.28×  |  Kernel 提速 1.31×-1.47×"
        if zh
        else "Decode Win Zone (M ≤ 128, CUDA Graph)\nTP4: 1.08×-1.28×  |  Kernel: 1.31×-1.47×",
        fontsize=8.1, fontweight="bold", color=C["teal_line"],
        ha="center", va="center", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.32", fc=C["white"], ec=C["teal_fill"], lw=1.0),
        zorder=8,
    )
    ax2.text(
        6.5, 1.33,
        "Prefill 交叉区间\n(M ≥ 512, Eager)\n可显式指定后端"
        if zh
        else "Prefill Crossover\n(M ≥ 512, Eager)\nExplicit override",
        fontsize=7.9, fontweight="bold", color=C["amber_line"],
        ha="center", va="center", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.28", fc=C["white"], ec=C["amber_fill"], lw=1.0),
        zorder=8,
    )

    handles = [
        mpatches.Patch(facecolor=C["blue_fill"], edgecolor=C["blue_line"], lw=1.15,
                       label="TP4 + AllReduce 端到端提速" if zh else "TP4 + AllReduce End-to-End"),
        mpatches.Patch(facecolor=C["teal_fill"], edgecolor=C["teal_line"], lw=1.15,
                       label="纯 MoE Kernel 提速" if zh else "Pure MoE Kernel"),
        mpatches.Patch(facecolor=C["amber_fill"], edgecolor=C["amber_line"], lw=1.15,
                       label="Prefill 交叉区间 (< 1.0×)" if zh else "Prefill Crossover (< 1.0×)"),
    ]
    ax2.legend(handles=handles, loc="lower left", fontsize=7.8, borderpad=0.45)

    ax2.set_xticks(x)
    ax2.set_xticklabels(tokens, fontsize=8.9)
    ax2.set_xlim(-0.52, 7.52)
    ax2.set_ylim(0.72, 1.78)
    ax2.set_yticks([0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6])
    ax2.set_yticklabels(["0.8×", "0.9×", "1.0×", "1.1×", "1.2×", "1.3×", "1.4×", "1.5×", "1.6×"], fontsize=8.3)
    ax2.set_xlabel(
        "Token 批量 M（* 为 Eager 模式，其余为 CUDA Graph Replay）"
        if zh
        else "Token Batch Size M (* Eager mode; others CUDA Graph Replay)",
        fontsize=9.3, fontweight="bold", labelpad=6,
    )
    ax2.set_ylabel(
        "相对 flashinfer_mxfp4 (CUTLASS SM90) 加速比"
        if zh
        else "Speedup vs flashinfer_mxfp4 (CUTLASS SM90)",
        fontsize=9.3, fontweight="bold", labelpad=6,
    )
    ax2.set_title(
        "(b) 4×H20 (TP=4) gpt-oss-120b 实测加速与边界（cos=0.999990）"
        if zh
        else "(b) 4×H20 (TP=4) gpt-oss-120b Speedup Sweep (cos=0.999990)",
        fontsize=10.5, fontweight="bold", color=C["navy"], pad=10,
    )
    ax2.grid(True, axis="y", alpha=0.8, zorder=1)
    despine(ax2)

    fig.suptitle(
        "图 3  SGLang PR #54712（已合入）：4×H20（TP=4）整块分片校验修复与 Marlin 路由实测"
        if zh
        else "Figure 3. SGLang PR #54712 (Merged): 4×H20 (TP=4) Sharding Fix & Marlin Routing Sweep",
        fontsize=12.4, fontweight="bold", color=C["navy"], y=1.01,
    )
    save_fig(fig, out_dir, "fig3_sglang_54712_marlin_sm90", prefix)


# =============================================================================
# FIG 4: Four Decode Hot-Path Anti-Patterns on H20 (2x2 Schematic)
# =============================================================================
def make_fig4_antipatterns(lang: str, out_dir: Path, prefix: str) -> None:
    zh = lang == "zh"
    fig, ax = plt.subplots(figsize=(13.4, 6.2))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    cards = (
        [
            (
                0.02, 0.52, C["blue_bg"], C["blue_line"], C["blue_soft"],
                "类型 1 · 隐式连续化与转置拷贝",
                "旧路径：视图切片 → .contiguous() / .reshape() 整张量搬运 → Kernel",
                "新路径：把 (stride_b, stride_h, stride_s, stride_d) 传入 Kernel 原位直读",
                "代表 PR：vLLM #72208 (1.97×) · Triton #13196 (2.49×) · FlagGems #11108",
                "消除冗余 HBM 读写，降低访存受限算子延迟",
            ),
            (
                0.52, 0.52, C["teal_bg"], C["teal_line"], C["teal_soft"],
                "类型 2 · 小批量元数据与调度多核启动碎片",
                "旧路径：memset + (E × B) 稀疏空转 Grid / 多步 PyTorch cumsum 同步",
                "新路径：单核融合扫描（block_size_num+1 CTA / cub::BlockScan）一次产出",
                "代表 PR：Triton #13143 (1.83×-2.03×) · FlashInfer #10444 (2.18×-2.35×)",
                "减少多核 Launch 气泡与稀疏路由空转 CTA",
            ),
            (
                0.02, 0.04, C["amber_bg"], C["amber_line"], C["amber_soft"],
                "类型 3 · 冗余零初始化与通用多槽归约",
                "旧路径：torch.zeros() 全缓冲区 memset + Top-K 通用多槽排序网络",
                "新路径：全覆盖写改 torch.empty() + K==1 编译期 tl.constexpr 特化归约",
                "代表 PR：vLLM #73278 (1.06×-1.15×) · SGLang #55711 (1.42×-1.82×)",
                "消除冗余全局清零与高频 K=1 场景的排序开销",
            ),
            (
                0.52, 0.04, C["indigo_bg"], C["indigo_line"], C["indigo_soft"],
                "类型 4 · SM90 Eager Dispatch 重复布局枚举",
                "旧路径：对每个 (cluster_m, cluster_n) 重复校验 swizzle 并评估无效多播",
                "新路径：1×1 校验复用 + 单波次 (num_blocks ≤ SMs) 剪枝 cluster > 1 多播",
                "代表 PR：DeepGEMM #560 (1.12×-1.31×，M=4096 对照 1.00× 零回退)",
                "降低 Host 侧选核延迟，改善小批量 Eager 响应",
            ),
        ]
        if zh
        else [
            (
                0.02, 0.52, C["blue_bg"], C["blue_line"], C["blue_soft"],
                "Pattern 1 · Implicit Contiguous & Transpose Copies",
                "Before: sliced view -> .contiguous() / .reshape() full HBM copy -> kernel",
                "After: pass (stride_b, stride_h, stride_s, stride_d) directly for in-place reads",
                "PRs: vLLM #72208 (1.97×) · Triton #13196 (2.49×) · FlagGems #11108",
                "Eliminates redundant HBM round-trips on bandwidth-bound ops",
            ),
            (
                0.52, 0.52, C["teal_bg"], C["teal_line"], C["teal_soft"],
                "Pattern 2 · Multi-Kernel Metadata & Launch Fragmentation",
                "Before: memset + sparse (E × B) grid / multi-step PyTorch cumsum launches",
                "After: single fused scan kernel (block_size_num+1 CTA / cub::BlockScan)",
                "PRs: Triton #13143 (1.83×-2.03×) · FlashInfer #10444 (2.18×-2.35×)",
                "Removes launch bubbles and empty CTA work at small decode batches",
            ),
            (
                0.02, 0.04, C["amber_bg"], C["amber_line"], C["amber_soft"],
                "Pattern 3 · Redundant Zero-Init & Generic Multi-Slot Reduction",
                "Before: torch.zeros() full-buffer memset + generic Top-K sorting network",
                "After: torch.empty() for full-overwrite + compile-time K==1 specialization",
                "PRs: vLLM #73278 (1.06×-1.15×) · SGLang #55711 (1.42×-1.82×)",
                "Skips unnecessary global zero-fill and sorting overhead when K=1",
            ),
            (
                0.52, 0.04, C["indigo_bg"], C["indigo_line"], C["indigo_soft"],
                "Pattern 4 · Redundant SM90 Eager Dispatch Layout Enumeration",
                "Before: re-validates swizzle/stage per (cluster_m, cluster_n) candidate",
                "After: reuse 1×1 check + prune cluster > 1 multicast for single-wave shapes",
                "PRs: DeepGEMM #560 (1.12×-1.31×; M=4096 guard 1.00× zero regression)",
                "Cuts host-side kernel selection latency on small Eager decode shapes",
            ),
        ]
    )

    for x, y, bg, edge, mid, title, before, after, prs, takeaway in cards:
        rounded_box(ax, x, y, 0.46, 0.42, fc=bg, ec=edge, lw=1.25, r=0.016)
        rounded_box(ax, x + 0.018, y + 0.335, 0.424, 0.065, fc=mid, ec=edge, lw=0.95, r=0.012)
        ax.text(x + 0.032, y + 0.367, title, fontsize=9.3, fontweight="bold", color=C["navy"], va="center")

        rounded_box(ax, x + 0.018, y + 0.228, 0.424, 0.082, fc=C["white"], ec=C["rose_fill"], lw=1.0, r=0.010)
        ax.text(x + 0.030, y + 0.269, before, fontsize=7.8, color=C["rose_line"], va="center")

        ax.annotate("", xy=(x + 0.23, y + 0.199), xytext=(x + 0.23, y + 0.224),
                    arrowprops=dict(arrowstyle="->", color=edge, lw=1.4))

        rounded_box(ax, x + 0.018, y + 0.115, 0.424, 0.082, fc=C["white"], ec=edge, lw=1.1, r=0.010)
        ax.text(x + 0.030, y + 0.156, after, fontsize=7.6, fontweight="bold", color=C["ink"], va="center")

        ax.text(x + 0.025, y + 0.072, prs, fontsize=7.5, fontweight="bold", color=edge, va="center")
        prefix_lbl = "核心收益：" if zh else "Takeaway: "
        ax.text(x + 0.025, y + 0.032, f"{prefix_lbl}{takeaway}", fontsize=7.7, color=C["muted"], va="center")

    fig.suptitle(
        "图 4  NVIDIA H20 Decode 热路径的四类典型开销与优化模式"
        if zh
        else "Figure 4. Four Decode Hot-Path Overhead Patterns and Fixes on NVIDIA H20",
        fontsize=12.4, fontweight="bold", color=C["navy"], y=0.985,
    )
    save_fig(fig, out_dir, "fig4_decode_four_antipatterns", prefix)


# =============================================================================
# FIG 5: Zero-Copy H20 Benchmarks (vLLM #72208 & Triton #13196)
# =============================================================================
def make_fig5_zero_copy(lang: str, out_dir: Path, prefix: str) -> None:
    zh = lang == "zh"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.25))
    fig.subplots_adjust(wspace=0.26)

    w = 0.34
    gap = 0.185

    # --- Panel (a): vLLM #72208 Bailing Linear Decode ---
    labels_v = ["4×8\nStrided V", "17×8\nStrided V+Pad", "17×8\nPacked QKV", "64×8\nStrided V"]
    x1 = np.arange(len(labels_v))
    cg_base = [3.62, 5.35, 8.14, 13.30]
    cg_pr = [2.46, 4.13, 4.14, 12.16]
    cg_sp = [b / p for b, p in zip(cg_base, cg_pr)]

    b_a = ax1.bar(
        x1 - gap, cg_base, width=w, color=C["gray_fill"], edgecolor=C["gray_line"], lw=1.15, zorder=3,
        label="Baseline (含 .contiguous() / rearrange)" if zh else "Baseline (.contiguous() / rearrange)",
    )
    b_b = ax1.bar(
        x1 + gap, cg_pr, width=w, color=C["blue_fill"], edgecolor=C["blue_line"], lw=1.15, zorder=3,
        label="PR #72208 (Strided Kernel 直读直写)" if zh else "PR #72208 (Strided In-Place Kernel)",
    )

    for i, (ba, bb, sp) in enumerate(zip(b_a, b_b, cg_sp)):
        ax1.text(ba.get_x() + ba.get_width() / 2, ba.get_height() + 0.24, f"{cg_base[i]:.2f}",
                 ha="center", va="bottom", fontsize=7.9, color=C["muted"])
        ax1.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.24, f"{cg_pr[i]:.2f}",
                 ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C["blue_line"])
        top_y = max(cg_base[i], cg_pr[i]) + 1.25
        ax1.text(
            x1[i], top_y, f"{sp:.2f}×", ha="center", va="bottom", fontsize=8.4, fontweight="bold",
            color=C["teal_line"],
            bbox=dict(boxstyle="round,pad=0.22", fc=C["teal_bg"], ec=C["teal_fill"], lw=0.9),
            zorder=6,
        )

    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels_v, fontsize=8.7)
    ax1.set_ylim(0, 17.5)
    ax1.set_ylabel(
        "中位延迟 Median Latency (μs, 越低越好)" if zh else "Median Latency (μs, lower is better)",
        fontsize=9.3, fontweight="bold", labelpad=6,
    )
    ax1.set_title(
        "(a) vLLM #72208：Bailing 线性解码零拷贝（CUDA Graph）"
        if zh
        else "(a) vLLM #72208: Bailing Linear Decode Zero-Copy (CUDA Graph)",
        fontsize=10.4, fontweight="bold", color=C["navy"], pad=10,
    )
    ax1.text(
        0.02, 0.96,
        "Eager 同步提速 1.47×-1.94×  |  输出与隐状态 Bitwise 一致"
        if zh
        else "Eager speedup: 1.47×-1.94×  |  Bitwise identical output & state",
        transform=ax1.transAxes, fontsize=7.9, color=C["muted"], va="top",
    )
    ax1.grid(True, axis="y", alpha=0.8, zorder=1)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), fontsize=7.9, borderpad=0.42)
    despine(ax1)

    # --- Panel (b): Triton #13196 Batched MXFP Expert Quantization (Unified Steel Blue + Teal Pill!) ---
    labels_t = [
        "GPT-OSS-20B\ngate/up (MXFP4)",
        "GPT-OSS-20B\ndown (MXFP4)",
        "Mixtral-8x7B\ndown (MXFP4)",
        "GPT-OSS-20B\ndown (MXFP8)",
    ]
    x2 = np.arange(len(labels_t))
    t_base = [764.05, 385.62, 1297.63, 297.38]
    t_pr = [377.70, 193.25, 652.61, 119.55]
    t_sp = [b / p for b, p in zip(t_base, t_pr)]

    b_c = ax2.bar(
        x2 - gap, t_base, width=w, color=C["gray_fill"], edgecolor=C["gray_line"], lw=1.15, zorder=3,
        label="Baseline (transpose + reshape 整权拷贝)" if zh else "Baseline (transpose + reshape copy)",
    )
    b_d = ax2.bar(
        x2 + gap, t_pr, width=w, color=C["blue_fill"], edgecolor=C["blue_line"], lw=1.15, zorder=3,
        label="PR #13196 (3D program_id(2) 步长直量化)" if zh else "PR #13196 (3D Strided Quantization)",
    )

    for i, (bc, bd, sp) in enumerate(zip(b_c, b_d, t_sp)):
        ax2.text(bc.get_x() + bc.get_width() / 2, bc.get_height() + 24, f"{t_base[i]:.0f}",
                 ha="center", va="bottom", fontsize=7.9, color=C["muted"])
        ax2.text(bd.get_x() + bd.get_width() / 2, bd.get_height() + 24, f"{t_pr[i]:.0f}",
                 ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C["blue_line"])
        top_y = max(t_base[i], t_pr[i]) + 135
        ax2.text(
            x2[i], top_y, f"{sp:.2f}×", ha="center", va="bottom", fontsize=8.4, fontweight="bold",
            color=C["teal_line"],
            bbox=dict(boxstyle="round,pad=0.22", fc=C["teal_bg"], ec=C["teal_fill"], lw=0.9),
            zorder=6,
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_t, fontsize=8.4)
    ax2.set_ylim(0, 1980)
    ax2.set_ylabel(
        "中位延迟 Median Latency (μs, 越低越好)" if zh else "Median Latency (μs, lower is better)",
        fontsize=9.3, fontweight="bold", labelpad=6,
    )
    ax2.set_title(
        "(b) Triton #13196：MoE 专家权重量化零拷贝（CUDA Graph）"
        if zh
        else "(b) Triton #13196: MoE Expert Quantization Zero-Copy (CUDA Graph)",
        fontsize=10.4, fontweight="bold", color=C["navy"], pad=10,
    )
    ax2.text(
        0.02, 0.96,
        "Eager 同步提速 1.63×-1.86×  |  y_value / y_scale 布局完全一致"
        if zh
        else "Eager speedup: 1.63×-1.86×  |  Exact y_value / y_scale layout",
        transform=ax2.transAxes, fontsize=7.9, color=C["muted"], va="top",
    )
    ax2.grid(True, axis="y", alpha=0.8, zorder=1)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), fontsize=7.9, borderpad=0.42)
    despine(ax2)

    fig.suptitle(
        "图 5  步长感知零拷贝优化在 NVIDIA H20 上的延迟对比（vLLM #72208 & Triton #13196）"
        if zh
        else "Figure 5. Stride-Aware Zero-Copy Latency Reductions on NVIDIA H20 (vLLM #72208 & Triton #13196)",
        fontsize=12.4, fontweight="bold", color=C["navy"], y=1.01,
    )
    save_fig(fig, out_dir, "fig5_zero_copy_speedup_h20", prefix)


# =============================================================================
# FIG 6: 3-Panel Small-Batch Fusion, Specialized Reduction & Dispatch Pruning
# =============================================================================
def make_fig6_fusion_dispatch(lang: str, out_dir: Path, prefix: str) -> None:
    zh = lang == "zh"
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.2), gridspec_kw={"width_ratios": [1.06, 1.06, 1.18]})
    fig.subplots_adjust(wspace=0.44)

    w = 0.34
    gap = 0.185

    # --- Panel (a): Triton #13143 Ragged MoE Metadata (Unified Baseline Gray vs Steel Blue + Teal Pill) ---
    ax = axes[0]
    lbl_a = ["Mixtral\n32t / 8E", "GPT-OSS\n17t / 32E", "GPT-OSS\n64t / 32E", "DS-V3\n32t / 256E", "Skewed\nAll-in-1"]
    xa = np.arange(len(lbl_a))
    ba = [2.31, 2.31, 2.33, 2.58, 2.50]
    pa = [1.14, 1.26, 1.23, 1.41, 1.92]
    ax.bar(xa - gap, ba, width=w, color=C["gray_fill"], edgecolor=C["gray_line"], lw=1.1,
           label="Baseline (双核)" if zh else "Baseline (2-kernel)", zorder=3)
    ax.bar(xa + gap, pa, width=w, color=C["blue_fill"], edgecolor=C["blue_line"], lw=1.15,
           label="PR #13143 (单核融合)" if zh else "PR #13143 (Fused 1-kernel)", zorder=3)
    for i in range(len(xa)):
        ax.text(
            xa[i], max(ba[i], pa[i]) + 0.12, f"{ba[i]/pa[i]:.2f}×",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C["teal_line"],
            bbox=dict(boxstyle="round,pad=0.16", fc=C["teal_bg"], ec=C["teal_fill"], lw=0.8),
            zorder=6,
        )
    ax.set_xticks(xa)
    ax.set_xticklabels(lbl_a, fontsize=7.6)
    ax.set_ylim(0, 3.65)
    ax.set_ylabel("CUDA Graph 延迟 (μs)" if zh else "CUDA Graph Latency (μs)", fontsize=9.2, fontweight="bold")
    ax.set_title(
        "(a) Triton #13143\nMoE Ragged 调度单核融合" if zh else "(a) Triton #13143\nFused Ragged MoE Metadata",
        fontsize=10.2, fontweight="bold", color=C["navy"], pad=8,
    )
    ax.grid(True, axis="y", alpha=0.8, zorder=1)
    ax.legend(loc="upper left", fontsize=7.6, borderpad=0.38)
    despine(ax)

    # --- Panel (b): SGLang #55711 Fused Top-1 Logprob ---
    ax = axes[1]
    lbl_b = [
        "8×128k\nBF16 k=1",
        "64×152k\nBF16 k=1",
        "64×152k\nFP32 k=1",
        "256×152k\nBF16 k=1",
        "64×152k\nk=2 对照" if zh else "64×152k\nk=2 Guard",
    ]
    xb = np.arange(len(lbl_b))
    bb = [36.43, 53.34, 56.86, 132.61, 58.40]
    pb = [28.74, 37.49, 39.33, 74.38, 58.43]
    ax.bar(xb - gap, bb, width=w, color=C["gray_fill"], edgecolor=C["gray_line"], lw=1.1,
           label="Baseline (通用 Top-K)" if zh else "Baseline (Generic Top-K)", zorder=3)
    ax.bar(xb + gap, pb, width=w, color=C["blue_fill"], edgecolor=C["blue_line"], lw=1.15,
           label="PR #55711 (K==1 特化)" if zh else "PR #55711 (K==1 Spec.)", zorder=3)
    for i in range(len(xb)):
        sp = bb[i] / pb[i]
        is_gain = sp > 1.05
        ax.text(
            xb[i], max(bb[i], pb[i]) + 5.5, f"{sp:.2f}×",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold",
            color=C["teal_line"] if is_gain else C["muted"],
            bbox=dict(
                boxstyle="round,pad=0.16",
                fc=C["teal_bg"] if is_gain else C["gray_bg"],
                ec=C["teal_fill"] if is_gain else C["border"],
                lw=0.8,
            ),
            zorder=6,
        )
    ax.set_xticks(xb)
    ax.set_xticklabels(lbl_b, fontsize=7.5)
    ax.set_ylim(0, 178)
    ax.set_ylabel("Graph + L2 清空延迟 (μs)" if zh else "Graph + L2 Flush Latency (μs)", fontsize=9.2, fontweight="bold")
    ax.set_title(
        "(b) SGLang #55711\nFused Top-1 Logprob 特化" if zh else "(b) SGLang #55711\nFused Top-1 Logprob",
        fontsize=10.2, fontweight="bold", color=C["navy"], pad=8,
    )
    ax.grid(True, axis="y", alpha=0.8, zorder=1)
    ax.legend(loc="upper left", fontsize=7.6, borderpad=0.38)
    despine(ax)

    # --- Panel (c): FlashInfer #10444 / DeepGEMM #560 / vLLM #73278 (Category Colors Match Fig 7) ---
    ax = axes[2]
    lbl_c = [
        "FlashInfer #10444\npackbits (32 seg)",
        "FlashInfer #10444\nFA2 plan+run (B32)",
        "DeepGEMM #560\nFP8 1×512×7168",
        "DeepGEMM #560\nFP8 16×2048",
        "vLLM #73278\nAWQ Split-K 消零" if zh else "vLLM #73278\nAWQ Split-K Empty",
        "DeepGEMM #560\n4096×2048 对照" if zh else "DeepGEMM #560\n4096×2048 Guard",
    ]
    sp_c = [2.35, 1.33, 1.31, 1.19, 1.15, 1.00]
    fc_c = [C["teal_fill"], C["teal_fill"], C["indigo_fill"], C["indigo_fill"], C["amber_fill"], C["gray_fill"]]
    ec_c = [C["teal_line"], C["teal_line"], C["indigo_line"], C["indigo_line"], C["amber_line"], C["gray_line"]]

    yc = np.arange(len(lbl_c))[::-1]
    bars = ax.barh(yc, sp_c, height=0.56, color=fc_c, edgecolor=ec_c, lw=1.15, zorder=3)
    ax.axvline(1.0, color=C["navy"], ls="--", lw=1.05, zorder=4)
    for bar, val, ec in zip(bars, sp_c, ec_c):
        ax.text(val + 0.06, bar.get_y() + bar.get_height() / 2, f"{val:.2f}×",
                va="center", ha="left", fontsize=8.3, fontweight="bold", color=ec)
    ax.set_yticks(yc)
    ax.set_yticklabels(lbl_c, fontsize=7.9)
    ax.set_xlim(0, 2.88)
    ax.set_xlabel("实测加速比 Speedup (×)" if zh else "Measured Speedup (×)", fontsize=9.2, fontweight="bold")
    ax.set_title(
        "(c) FlashInfer / DeepGEMM / vLLM\n单核扫描、剪枝与消零实测"
        if zh
        else "(c) FlashInfer / DeepGEMM / vLLM\nFused Scan, Pruning & Zero-Init",
        fontsize=10.2, fontweight="bold", color=C["navy"], pad=8,
    )
    ax.grid(True, axis="x", alpha=0.8, zorder=1)
    despine(ax)

    fig.suptitle(
        "图 6  小批量调度融合、Top-1 特化归约、清零消除与 Eager Dispatch 剪枝实测（NVIDIA H20）"
        if zh
        else "Figure 6. Small-Batch Fusion, Top-1 Specialization, Zero-Init Removal & Eager Dispatch Pruning (H20)",
        fontsize=12.2, fontweight="bold", color=C["navy"], y=1.02,
    )
    save_fig(fig, out_dir, "fig6_small_batch_launch_fusion", prefix)


# =============================================================================
# FIG 7: Cookbook Master Summary Panorama (Hero Figure in README)
# =============================================================================
def make_fig7_overview(lang: str, out_dir: Path, prefix: str) -> None:
    zh = lang == "zh"
    fig, ax = plt.subplots(figsize=(13.6, 5.75))

    items = (
        [
            ("FlagGems #11108", "2D 行填充 ReGLU 跳过冗余拷贝", "零拷贝", 3.41, "1.38×-3.41× (Graph+L2)", "审稿中"),
            ("Triton #13196", "MoE MXFP 专家权重量化消除转置拷贝", "零拷贝", 2.49, "1.99×-2.49× (Graph)", "审稿中"),
            ("FlashInfer #10444", "segment_packbits 单核 BlockScan 融合", "调度融合", 2.35, "2.18×-2.35× (Eager)", "审稿中"),
            ("Triton #13143", "小 Batch MoE Ragged 调度单核融合", "调度融合", 2.03, "1.83×-2.03× (Graph)", "审稿中"),
            ("vLLM #72208", "Bailing 线性注意力解码步长直读零拷贝", "零拷贝", 1.97, "1.47×-1.97× (Graph/Eager)", "审稿中"),
            ("SGLang #55711", "Fused Top-1 Logprob 特化单次归约", "特化/消零", 1.82, "1.42×-1.82× (Graph/Eager)", "审稿中"),
            ("DeepGEMM #560", "SM90 Eager Dispatch 单波次布局剪枝", "架构路由", 1.31, "1.12×-1.31× (Eager)", "审稿中"),
            ("SGLang #54712", "SM90 MXFP4 → Marlin 路由 + TP4 非均匀对齐", "架构路由", 1.28, "1.24×-1.28× TP4 (Kernel 1.47×)", "已合入"),
            ("vLLM #73278", "AWQ Split-K 消除 workspace 冗余 zeros()", "特化/消零", 1.15, "1.06×-1.15× (Graph/Eager)", "审稿中"),
        ]
        if zh
        else [
            ("FlagGems #11108", "2D Padded ReGLU Zero-Copy Read", "Zero-Copy", 3.41, "1.38×-3.41× (Graph+L2)", "Under Review"),
            ("Triton #13196", "MoE MXFP Quantization Strided Zero-Copy", "Zero-Copy", 2.49, "1.99×-2.49× (Graph)", "Under Review"),
            ("FlashInfer #10444", "Fused Single-Kernel BlockScan packbits", "Dispatch Fusion", 2.35, "2.18×-2.35× (Eager)", "Under Review"),
            ("Triton #13143", "Fused Small-Batch Ragged MoE Metadata", "Dispatch Fusion", 2.03, "1.83×-2.03× (Graph)", "Under Review"),
            ("vLLM #72208", "Bailing Linear Decode Strided Zero-Copy", "Zero-Copy", 1.97, "1.47×-1.97× (Graph/Eager)", "Under Review"),
            ("SGLang #55711", "Fused Top-1 Logprob Specialization", "Spec. / Zero-Init", 1.82, "1.42×-1.82× (Graph/Eager)", "Under Review"),
            ("DeepGEMM #560", "SM90 Single-Wave Dispatch Pruning", "Arch Routing", 1.31, "1.12×-1.31× (Eager)", "Under Review"),
            ("SGLang #54712", "SM90 MXFP4 -> Marlin + TP4 Block Align", "Arch Routing", 1.28, "1.24×-1.28× TP4 (Kernel 1.47×)", "Merged"),
            ("vLLM #73278", "AWQ Split-K Remove Redundant zeros()", "Spec. / Zero-Init", 1.15, "1.06×-1.15× (Graph/Eager)", "Under Review"),
        ]
    )

    cat_colors = (
        {
            "零拷贝": (C["blue_fill"], C["blue_line"]),
            "调度融合": (C["teal_fill"], C["teal_line"]),
            "特化/消零": (C["amber_fill"], C["amber_line"]),
            "架构路由": (C["indigo_fill"], C["indigo_line"]),
        }
        if zh
        else {
            "Zero-Copy": (C["blue_fill"], C["blue_line"]),
            "Dispatch Fusion": (C["teal_fill"], C["teal_line"]),
            "Spec. / Zero-Init": (C["amber_fill"], C["amber_line"]),
            "Arch Routing": (C["indigo_fill"], C["indigo_line"]),
        }
    )

    y = np.arange(len(items))[::-1]
    ax.axvline(1.0, color=C["navy"], ls="--", lw=1.1, zorder=4)

    for idx, (pr_id, desc, cat, peak, rng, status) in enumerate(items):
        yi = y[idx]
        fc, ec = cat_colors[cat]
        is_merged = status in ("已合入", "Merged")
        if is_merged:
            ax.axhspan(yi - 0.42, yi + 0.42, color=C["teal_bg"], alpha=0.85, zorder=0)

        ax.barh(yi, peak, height=0.58, color=fc, edgecolor=ec, lw=1.2, zorder=3)

        if is_merged:
            ax.text(
                peak + 0.08, yi, f"{rng}",
                va="center", ha="left", fontsize=8.4, fontweight="bold", color=C["navy"], zorder=6,
            )
            badge_x = peak + (1.42 if zh else 1.52)
            ax.text(
                badge_x, yi, "★ 已合入 main" if zh else "Merged to main",
                va="center", ha="left", fontsize=7.9, fontweight="bold", color=C["teal_line"],
                bbox=dict(boxstyle="round,pad=0.22", fc=C["white"], ec=C["teal_line"], lw=1.0),
                zorder=6,
            )
        else:
            status_tag = "社区审稿中" if zh else "Under Review"
            ax.text(
                peak + 0.08, yi, f"{rng}   [{status_tag}]",
                va="center", ha="left", fontsize=8.2, color=C["muted"], zorder=6,
            )

    ylabels = [f"{pr_id}  |  {desc}" for pr_id, desc, *_ in items]
    ax.set_yticks(y)
    ax.set_yticklabels(ylabels, fontsize=8.6)
    # Emphasize merged row label subtly in navy bold
    for idx, (_, _, _, _, _, status) in enumerate(items):
        if status in ("已合入", "Merged"):
            ax.get_yticklabels()[idx].set_fontweight("bold")
            ax.get_yticklabels()[idx].set_color(C["navy"])

    ax.set_xlim(0, 5.25)
    ax.set_ylim(-0.65, len(items) - 0.35)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xticklabels(["0×", "1×", "2×", "3×", "4×", "5×"], fontsize=8.6)
    ax.set_xlabel(
        "NVIDIA H20 单项代表性最高实测加速比 Peak Verified Speedup (×)"
        if zh
        else "Peak Verified Speedup on NVIDIA H20 (×)",
        fontsize=9.6, fontweight="bold", labelpad=7,
    )
    ax.grid(True, axis="x", alpha=0.8, zorder=1)

    handles = [
        mpatches.Patch(facecolor=fc, edgecolor=ec, lw=1.15, label=cat)
        for cat, (fc, ec) in cat_colors.items()
    ]
    ax.legend(
        handles=handles, loc="lower right",
        title="优化范式分类" if zh else "Optimization Pattern",
        title_fontsize=8.5, fontsize=8.2, borderpad=0.5,
    )
    despine(ax)

    fig.suptitle(
        "图 7  NVIDIA H20 实测汇总：9 项推理引擎与算子库 PR 加速比一览"
        if zh
        else "Figure 7. NVIDIA H20 Measured Summary: 9 Upstream Serving Engine & Kernel PR Speedups",
        fontsize=12.4, fontweight="bold", color=C["navy"], y=0.985,
    )
    save_fig(fig, out_dir, "fig7_h20_cookbook_overview_summary", prefix)


# =============================================================================
# FIG 8: Multi-Tier KV Cache on H20 (TTFT Drop & Prefill-Decode TPOT Relief)
# =============================================================================
def make_fig8_kv_cache_multitier(lang: str, out_dir: Path, prefix: str) -> None:
    zh = lang == "zh"
    raw = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    rows = raw["experiments"]["B"]["rows"]
    by_key = {(r["cache"], r["isl"]): r for r in rows}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.45))
    fig.subplots_adjust(wspace=0.26)

    isls = [4096, 8192]
    x = np.arange(len(isls))
    w = 0.24
    configs = (
        [
            ("baseline", "无缓存 Baseline (0% 命中)", C["gray_fill"], C["gray_line"], -w),
            ("gpu_only", "仅 GPU KV (0% 命中, LRU 抖动)", C["amber_fill"], C["amber_line"], 0.0),
            ("gpu_host", "GPU + 8 GiB Host (99.2%/99.6% 命中)", C["blue_fill"], C["blue_line"], +w),
        ]
        if zh
        else [
            ("baseline", "No Cache Baseline (0% hit)", C["gray_fill"], C["gray_line"], -w),
            ("gpu_only", "GPU-Only KV (0% hit, LRU thrash)", C["amber_fill"], C["amber_line"], 0.0),
            ("gpu_host", "GPU + 8 GiB Host (99.2%/99.6% hit)", C["blue_fill"], C["blue_line"], +w),
        ]
    )

    # --- Panel (a): TTFT p50 (bars) + p95 (diamond whiskers) ---
    for key, lbl, fc, ec, dx in configs:
        p50 = [by_key[(key, isl)]["ttft_p50_ms"] for isl in isls]
        p95 = [by_key[(key, isl)]["ttft_p95_ms"] for isl in isls]
        ax1.bar(x + dx, p50, width=w * 0.88, color=fc, edgecolor=ec, lw=1.15, label=lbl, zorder=3)
        for xi, v50, v95 in zip(x + dx, p50, p95):
            ax1.plot([xi, xi], [v50, v95], color=ec, lw=1.2, zorder=4)
            ax1.scatter([xi], [v95], color=C["white"], edgecolors=ec, marker="D", s=32, lw=1.25, zorder=5)
            ax1.text(xi, v50 * 0.50, f"{v50:.0f}", ha="center", va="center", fontsize=8.0,
                     fontweight="bold", color=C["navy"], zorder=6)
            ax1.text(xi, v95 + 65, f"p95\n{v95:.0f}", ha="center", va="bottom", fontsize=7.0,
                     color=ec, fontweight="bold" if key == "gpu_host" else "normal")

    # Reduction badges cleanly positioned with ZERO overlap against orange p95 stem
    r4 = (1.0 - by_key[("gpu_host", 4096)]["ttft_p50_ms"] / by_key[("baseline", 4096)]["ttft_p50_ms"]) * 100.0
    r8 = (1.0 - by_key[("gpu_host", 8192)]["ttft_p50_ms"] / by_key[("baseline", 8192)]["ttft_p50_ms"]) * 100.0
    ax1.annotate(
        f"TTFT p50 -{r4:.1f}%\n(p95 -71.2%)",
        xy=(0 + w, by_key[("gpu_host", 4096)]["ttft_p95_ms"] + 340),
        xytext=(0 + w + 0.04, 1850),
        ha="center", va="center", fontsize=8.0, fontweight="bold", color=C["teal_line"],
        bbox=dict(boxstyle="round,pad=0.28", fc=C["teal_bg"], ec=C["teal_fill"], lw=0.95),
        arrowprops=dict(arrowstyle="->", color=C["teal_line"], lw=1.05),
        zorder=8,
    )
    ax1.annotate(
        f"TTFT p50 -{r8:.1f}%\n(p95 -74.1%)",
        xy=(1 + w, by_key[("gpu_host", 8192)]["ttft_p95_ms"] + 340),
        xytext=(1 + w + 0.14, 2380),
        ha="center", va="center", fontsize=8.0, fontweight="bold", color=C["teal_line"],
        bbox=dict(boxstyle="round,pad=0.28", fc=C["teal_bg"], ec=C["teal_fill"], lw=0.95),
        arrowprops=dict(arrowstyle="->", color=C["teal_line"], lw=1.05, connectionstyle="arc3,rad=-0.10"),
        zorder=8,
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(
        ["ISL = 4,096 tokens\n(工作集 48.8K > GPU 24.6K)", "ISL = 8,192 tokens\n(工作集 65.3K > GPU 24.6K)"]
        if zh
        else ["ISL = 4,096 tokens\n(Working Set 48.8K > GPU 24.6K)", "ISL = 8,192 tokens\n(Working Set 65.3K > GPU 24.6K)"],
        fontsize=8.6,
    )
    ax1.set_xlim(-0.48, 1.62)
    ax1.set_ylim(0, 3800)
    ax1.set_ylabel(
        "首字延迟 TTFT (ms，柱=p50，菱形=p95)" if zh else "TTFT Latency (ms; bar=p50, diamond=p95)",
        fontsize=9.3, fontweight="bold", labelpad=6,
    )
    ax1.set_title(
        "(a) 超 GPU 容量回放：Host DRAM 消除 LRU 抖动"
        if zh
        else "(a) Beyond-GPU Working Set: Host DRAM Eliminates Thrashing",
        fontsize=10.4, fontweight="bold", color=C["navy"], pad=10,
    )
    ax1.grid(True, axis="y", alpha=0.8, zorder=1)
    ax1.legend(loc="upper left", fontsize=7.6, borderpad=0.42)
    despine(ax1)

    # --- Panel (b): TPOT p50 & p95 Prefill-Decode Interference Elimination ---
    x2 = np.arange(4)
    labels_2 = ["4K\nTPOT p50", "4K\nTPOT p95", "8K\nTPOT p50", "8K\nTPOT p95"]
    for key, lbl, fc, ec, dx in configs:
        vals = [
            by_key[(key, 4096)]["tpot_p50_ms"],
            by_key[(key, 4096)]["tpot_p95_ms"],
            by_key[(key, 8192)]["tpot_p50_ms"],
            by_key[(key, 8192)]["tpot_p95_ms"],
        ]
        ax2.bar(x2 + dx, vals, width=w * 0.88, color=fc, edgecolor=ec, lw=1.15, label=lbl, zorder=3)
        for xi, v in zip(x2 + dx, vals):
            ax2.text(xi, v + 0.75, f"{v:.1f}", ha="center", va="bottom", fontsize=7.3,
                     fontweight="bold" if key == "gpu_host" else "normal", color=ec)

    ax2.axhline(5.85, color=C["teal_line"], ls="--", lw=1.05, alpha=0.85, zorder=2)
    ax2.annotate(
        "无干扰 Decode 基线 ~5.8 ms" if zh else "Uncontended Decode ~5.8 ms",
        xy=(1.54, 5.85), xytext=(2.0, 16.5),
        fontsize=7.8, fontweight="bold", color=C["teal_line"],
        ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.26", fc=C["teal_bg"], ec=C["teal_fill"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C["teal_line"], lw=1.0, connectionstyle="arc3,rad=0.12"),
        zorder=8,
    )

    ax2.text(
        1.5, 46.2,
        "并发 3 请求波次中，缓存未命中触发完整 4K/8K Chunked Prefill，\n"
        "在 H20（148 TFLOPS）上将同卡 Decode TPOT p95 拖慢至 34-37 ms（~6×）；\n"
        "命中 Host DRAM 缓存后 TPOT p95 降至 5.87 / 5.94 ms（-82.7% / -83.8%）"
        if zh
        else "At concurrency 3, cache misses trigger full 4K/8K chunked prefills,\n"
        "stalling co-located H20 decode TPOT p95 to 34-37 ms (~6×);\n"
        "Host DRAM hits restore TPOT p95 to 5.87 / 5.94 ms (-82.7% / -83.8%)",
        fontsize=7.8, color=C["navy"], ha="center", va="center", linespacing=1.42,
        bbox=dict(boxstyle="round,pad=0.36", fc=C["indigo_bg"], ec=C["indigo_soft"], lw=1.0),
        zorder=8,
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_2, fontsize=8.6)
    ax2.set_ylim(0, 53.5)
    ax2.set_ylabel(
        "单字生成延迟 TPOT (ms/token, 越低越好)" if zh else "TPOT Latency (ms/token, lower is better)",
        fontsize=9.3, fontweight="bold", labelpad=6,
    )
    ax2.set_title(
        "(b) 缓存命中顺带消除 H20 同卡 Prefill-Decode 干扰"
        if zh
        else "(b) Cache Hits Eliminate Co-Located Prefill-Decode Interference",
        fontsize=10.4, fontweight="bold", color=C["navy"], pad=10,
    )
    ax2.grid(True, axis="y", alpha=0.8, zorder=1)
    despine(ax2)

    fig.suptitle(
        "图 8  单卡 NVIDIA H20（Qwen2.5-7B-Instruct BF16）多级 KV Cache 实测：TTFT 降幅与 TPOT 干扰消除"
        if zh
        else "Figure 8. Single-H20 (Qwen2.5-7B-Instruct BF16) Multi-Tier KV Cache: TTFT Drop & TPOT Relief",
        fontsize=12.1, fontweight="bold", color=C["navy"], y=1.01,
    )
    save_fig(fig, out_dir, "fig8_h20_kv_cache_multitier", prefix)


# =============================================================================
# FIG 9: Page Alignment Sensitivity, Host RSS Watermark & H20 P:D Sizing Model
# =============================================================================
def make_fig9_page_rss_and_pd_sizing(lang: str, out_dir: Path, prefix: str) -> None:
    zh = lang == "zh"
    raw = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    align = raw["experiments"]["B"]["alignment"]
    rss_rows = raw["experiments"]["B"]["host_rss_startups"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), gridspec_kw={"width_ratios": [1.02, 1.02, 1.18]})
    fig.subplots_adjust(wspace=0.31)

    w = 0.34
    gap = 0.19

    # --- Panel (a): Off-by-One Token Hit-Rate Drop (Zero Bar-Edge Label Collisions) ---
    ax = axes[0]
    a_map = {(r["page_size"], r["nominal"], r["prefix_tokens"]): r["prefix_token_hit_rate"] * 100.0 for r in align}
    noms = [512, 2048, 4096]
    loss16 = [a_map[(16, n, n)] - a_map[(16, n, n - 1)] for n in noms]
    loss64 = [a_map[(64, n, n)] - a_map[(64, n, n - 1)] for n in noms]

    xa = np.arange(len(noms))
    b1 = ax.bar(
        xa - gap, loss16, width=w, color=C["blue_fill"], edgecolor=C["blue_line"], lw=1.15, zorder=3,
        label="page_size = 16 (最多失 15 tok)" if zh else "page_size = 16 (≤15 tok lost)",
    )
    b2 = ax.bar(
        xa + gap, loss64, width=w, color=C["amber_fill"], edgecolor=C["amber_line"], lw=1.15, zorder=3,
        label="page_size = 64 (最多失 63 tok)" if zh else "page_size = 64 (≤63 tok lost)",
    )
    for bar, v in zip(b1, loss16):
        ax.text(bar.get_x() + bar.get_width() / 2 - 0.04, v + 0.28, f"-{v:.2f}pp",
                ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C["blue_line"])
    for bar, v in zip(b2, loss64):
        ax.text(bar.get_x() + bar.get_width() / 2 + 0.04, v + 0.28, f"-{v:.2f}pp",
                ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C["amber_line"])

    ax.text(
        1.52, 8.8,
        "page_size=64 的\n边界失配损失\n恒为 16 的 4.2×" if zh else "page_size=64\nboundary loss is\nalways 4.2× worse",
        fontsize=7.8, fontweight="bold", color=C["amber_line"], ha="center", va="center", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.30", fc=C["amber_bg"], ec=C["amber_fill"], lw=0.95),
    )
    ax.set_xticks(xa)
    ax.set_xticklabels(["512 → 511", "2048 → 2047", "4096 → 4095"] if zh else ["512 -> 511", "2048 -> 2047", "4096 -> 4095"], fontsize=8.4)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 15.0)
    ax.set_yticks([0, 3, 6, 9, 12, 15])
    ax.set_xlabel(
        "前缀长度少 1 Token（+32 未共享尾）" if zh else "Prefix Off-by-One Token (+32 unshared tail)",
        fontsize=8.9, fontweight="bold",
    )
    ax.set_ylabel("Token 命中率折损 (百分点 pp)" if zh else "Token Hit-Rate Drop (pp)", fontsize=9.1, fontweight="bold")
    ax.set_title("(a) 分页边界对齐敏感度实测" if zh else "(a) Page-Boundary Alignment Sensitivity",
                 fontsize=10.3, fontweight="bold", color=C["navy"], pad=9)
    ax.grid(True, axis="y", alpha=0.8, zorder=1)
    ax.legend(loc="upper right", fontsize=7.2, borderpad=0.38)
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

    ax.bar(xb - gap, cold, width=w, color=C["teal_fill"], edgecolor=C["teal_line"], lw=1.15, zorder=3,
           label="冷启动 RSS 峰值" if zh else "Cold-Start RSS Peak")
    ax.bar(xb + gap, peak, width=w, color=C["indigo_fill"], edgecolor=C["indigo_line"], lw=1.15, zorder=3,
           label="全程运行 RSS 峰值*" if zh else "Full-Run RSS Peak*")
    for xi, c_v, p_v in zip(xb, cold, peak):
        ax.text(xi - gap - 0.02, c_v + 0.50, f"{c_v:.1f}", ha="center", va="bottom",
                fontsize=7.4, fontweight="bold", color=C["teal_line"])
        ax.text(xi + gap + 0.02, p_v + 0.50, f"{p_v:.1f}", ha="center", va="bottom",
                fontsize=7.4, fontweight="bold", color=C["indigo_line"])

    ax.text(
        0.97, 0.96,
        "* rss_more 仅测冷启动水位\n8→16 GiB 冷启动 +7.5 GiB"
        if zh
        else "* rss_more: cold-start only\n8->16 GiB adds +7.5 GiB",
        transform=ax.transAxes, fontsize=7.2, color=C["muted"],
        ha="right", va="top", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.24", fc=C["gray_bg"], ec=C["border"], lw=0.8),
    )
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=8.0)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0, 32.5)
    ax.set_xlabel("Host KV 缓存配额与页大小" if zh else "Host KV Quota & Page Size", fontsize=8.9, fontweight="bold")
    ax.set_ylabel("进程树主机内存 RSS (GiB)" if zh else "Process-Tree Host RSS (GiB)", fontsize=9.1, fontweight="bold")
    ax.set_title("(b) 主机缓存配额与冷启动内存水位" if zh else "(b) Host Quota vs Cold-Start RSS Watermark",
                 fontsize=10.3, fontweight="bold", color=C["navy"], pad=9)
    ax.grid(True, axis="y", alpha=0.8, zorder=1)
    ax.legend(loc="upper left", fontsize=7.2, borderpad=0.38)
    despine(ax)

    # --- Panel (c): H20 vs H100 First-Order P:D Ratio Model (Clean Math Subscripts) ---
    ax = axes[2]
    isl_osl = np.linspace(4, 32, 200)
    h20_pd = isl_osl * (3200.0 / 9100.0) * 0.55
    h100_pd = isl_osl * (2700.0 / 54000.0) * 0.55

    ax.axhspan(1.0, 7.0, color=C["blue_bg"], alpha=0.58, zorder=0)
    ax.axhspan(0.0, 1.0, color=C["amber_bg"], alpha=0.58, zorder=0)
    ax.axhline(1.0, color=C["navy"], ls="--", lw=1.05, zorder=2)

    ax.plot(isl_osl, h20_pd, color=C["blue_line"], lw=2.4, zorder=4,
            label="NVIDIA H20（实测 4K Prefill ~445 ms）" if zh else "NVIDIA H20 (Measured 4K Prefill ~445 ms)")
    ax.plot(isl_osl, h100_pd, color=C["amber_line"], lw=2.2, ls="-.", zorder=4,
            label="NVIDIA H100（算力 6.7× / 带宽 0.84×）" if zh else "NVIDIA H100 (6.7× Compute / 0.84× BW)")

    for ratio, name in [(8, "4K/512\n(1.5P:1D)"), (16, "4K/256\n(3.1P:1D)"), (32, "8K/256\n(6.2P:1D)")]:
        y_val = ratio * (3200.0 / 9100.0) * 0.55
        ax.scatter([ratio], [y_val], color=C["blue_fill"], edgecolors=C["blue_line"], s=46, lw=1.25, zorder=6)
        if ratio == 32:
            ax.text(ratio - 1.6, y_val - 0.12, name, fontsize=7.5, fontweight="bold",
                    color=C["blue_line"], ha="right", va="center")
        else:
            ax.text(ratio - 0.5, y_val + 0.48, name, fontsize=7.5, fontweight="bold",
                    color=C["blue_line"], ha="center", va="bottom")

    ax.text(
        33.2, 1.24,
        "Prefill 偏重区 ($N_P > N_D$，如 2P1D / 3P1D)" if zh else "Prefill-heavy ($N_P > N_D$, e.g. 2P1D / 3P1D)",
        fontsize=7.4, fontweight="bold", color=C["blue_line"], ha="right",
    )
    ax.text(
        33.2, 0.24,
        "Decode 偏重区 ($N_P < N_D$)" if zh else "Decode-heavy ($N_P < N_D$)",
        fontsize=7.4, fontweight="bold", color=C["amber_line"], ha="right",
    )

    ax.set_xlim(3, 34.5)
    ax.set_ylim(0, 7.0)
    ax.set_xlabel("输入/输出长度比 ISL / OSL（一阶容量模型）" if zh else "ISL / OSL Ratio (First-Order Sizing Model)",
                  fontsize=8.9, fontweight="bold")
    ax.set_ylabel("均衡吞吐所需节点比 $N_P / N_D$" if zh else "Balanced Node Ratio $N_P / N_D$",
                  fontsize=9.1, fontweight="bold")
    ax.set_title("(c) H20 vs H100 的 PD 分离配比偏移" if zh else "(c) H20 vs H100 P:D Ratio Shift",
                 fontsize=10.3, fontweight="bold", color=C["navy"], pad=9)
    ax.grid(True, alpha=0.8, zorder=1)
    ax.legend(loc="upper left", fontsize=7.2, borderpad=0.38)
    despine(ax)

    fig.suptitle(
        "图 9  分页对齐损失、主机内存水位实测与 H20 集群 PD 分离配比推导"
        if zh
        else "Figure 9. Page-Alignment Sensitivity, Host RSS Watermarks & H20 P:D Ratio Sizing",
        fontsize=12.1, fontweight="bold", color=C["navy"], y=1.02,
    )
    save_fig(fig, out_dir, "fig9_h20_page_rss_and_pd_sizing", prefix)


def generate_all(lang: str = "zh") -> None:
    configure_style(lang)
    out_dir = ROOT_DIR / "assets" / "figures" if lang == "zh" else ROOT_DIR / "assets" / "figures" / "en"
    prefix = "" if lang == "zh" else "en/"

    make_fig1_roofline(lang, out_dir, prefix)
    make_fig2_abbaab(lang, out_dir, prefix)
    make_fig3_sglang_54712(lang, out_dir, prefix)
    make_fig4_antipatterns(lang, out_dir, prefix)
    make_fig5_zero_copy(lang, out_dir, prefix)
    make_fig6_fusion_dispatch(lang, out_dir, prefix)
    make_fig7_overview(lang, out_dir, prefix)
    make_fig8_kv_cache_multitier(lang, out_dir, prefix)
    make_fig9_page_rss_and_pd_sizing(lang, out_dir, prefix)
    print(f"All 9 publication figures ({lang}) generated in {out_dir}")


if __name__ == "__main__":
    generate_all("zh")
