#!/usr/bin/env python3
"""Export title-free bilingual SVG figures and raster previews.

The measured panels and model use native data coordinates. Concept artwork
and the small top-right illustrations are standalone vector masters.
"""

from __future__ import annotations

import io
import json
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_JSON = ROOT_DIR / "benchmarks" / "data" / "h20_part3_results.json"

# Steel blue and amber match the AI concept plates.
C: Dict[str, str] = {
    "blue_line": "#1E5B8C",
    "blue_fill": "#7DB0D6",
    "amber_line": "#B65F1A",
    "amber_fill": "#F0C382",
    "gray_line": "#526478",
    "gray_fill": "#D4DEE7",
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
        ["Hiragino Sans GB", "Noto Sans CJK SC", "Arial Unicode MS", "Helvetica Neue", "DejaVu Sans"]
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
            "svg.hashsalt": "sm90-h20",
        }
    )


def despine(ax, *, keep_right: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    if not keep_right:
        ax.spines["right"].set_visible(False)


def preview(source: Path, dpi: int = 96) -> None:
    """Render the complete SVG. The PNG is a fallback, never a drawing input."""
    try:
        import resvg_py

        data = resvg_py.svg_to_bytes(svg_path=str(source), dpi=dpi, skip_system_fonts=True)
        source.with_suffix(".png").write_bytes(data)
    except ModuleNotFoundError:
        import fitz

        doc = fitz.open(str(source))
        doc[0].get_pixmap(dpi=dpi, alpha=False).save(str(source.with_suffix(".png")))


def save_fig(fig: plt.Figure, out_dir: Path, stem: str, prefix: str = "") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / f"{stem}.svg"
    # Keep the original viewport so the plots stay at the same coordinates.
    header = fig.axes[0]
    artwork = ROOT_DIR / "assets" / "figure-art" / header.get_label()
    x, _, width, _ = header.get_position().bounds
    pad = 0.16
    left = 72 * (pad + x * fig.get_figwidth())
    span = 72 * width * fig.get_figwidth()
    sw = header.get_xlim()[1]
    crop, bottom = header.get_ylim()
    # Convert the standalone artwork viewport to an inline group. Preserve its
    # local gradients and inherited stroke styles, with no image reference.
    art = ET.parse(artwork).getroot()
    art.tag = "g"
    for attr in ("width", "height", "viewBox"):
        art.attrib.pop(attr, None)
    scale = span / sw
    top = 72 * pad - crop * scale
    art.set("transform", f"translate({left} {top}) scale({scale})")
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    mark = (
        f'<defs><clipPath id="art-window"><rect x="{left}" y="{72 * pad}" '
        f'width="{span}" height="{(bottom - crop) * scale}"/></clipPath></defs>\n'
        f'<g id="illustration" clip-path="url(#art-window)">\n'
        f'{ET.tostring(art, encoding="unicode")}\n</g>'
    )
    stream = io.StringIO()
    fig.savefig(stream, format="svg", bbox_inches="tight", pad_inches=pad,
                facecolor=C["white"], metadata={"Date": None})
    plt.close(fig)
    svg = stream.getvalue()
    # Stabilize Matplotlib's non-rectangular clip IDs across interpreter runs.
    for i, name in enumerate(re.findall(r'<clipPath id="([^"]+)">', svg)):
        svg = svg.replace(f'id="{name}"', f'id="clip{i}"')
        svg = svg.replace(f'url(#{name})', f'url(#clip{i})')
    svg = svg.replace("</svg>", mark + "\n</svg>")
    svg_path.write_text(re.sub(r"[ \t]+\n", "\n", svg), encoding="utf-8")
    preview(svg_path, dpi=300)
    print(f"Saved {prefix}{stem}.svg + {prefix}{stem}.png")


def export_concept(out_dir: Path, source: str, stem: str, prefix: str) -> None:
    """Use the same path-only source under the numbered and descriptive names."""
    original = out_dir / f"concept_{source}.svg"
    preview(original)
    for ext in (".svg", ".png"):
        shutil.copyfile(original.with_suffix(ext), out_dir / f"{stem}{ext}")
    print(f"Saved {prefix}{stem}.svg + {prefix}{stem}.png")


def heading_fonts():
    available = {font.name for font in font_manager.fontManager.ttflist}
    cjk = ("Songti SC", "Noto Serif CJK SC", "Hiragino Sans GB", "Noto Sans CJK SC", "Arial Unicode MS")
    return ["STIXGeneral"] + [name for name in cjk if name in available]


def measurement_figure(artwork: str, headings: Tuple[str, ...]) -> plt.Figure:
    fig = plt.figure(figsize=(12.8, 7.45))
    heading = dict(family=heading_fonts(), weight="bold", color=C["navy"], va="center")

    # Retain the original top-right vignette and its source coordinates.
    source = ET.parse(ROOT_DIR / "assets" / "figure-art" / artwork).getroot()
    _, _, sw, sh = map(float, source.get("viewBox").split())
    header = fig.add_axes([0.58, 0.814, 0.414, 0.163], label=artwork)
    margin = 0.18 if artwork in ("gpu_overview.svg", "cache_pages.svg", "cache_tiers.svg", "pd_roce.svg") else 0.24
    header.set_xlim(0, sw)
    header.set_ylim(margin * sh, (1 - margin) * sh)
    header.set_aspect("equal")
    header.set_axis_off()

    gap = 0.016
    width = (1.0 - (len(headings) - 1) * gap) / len(headings)
    for i, label in enumerate(headings):
        left = i * (width + gap)
        frame = FancyBboxPatch(
            (left, 0.095), width, 0.697, transform=fig.transFigure,
            boxstyle="round,pad=0,rounding_size=0.013", mutation_aspect=fig.get_figwidth() / fig.get_figheight(),
            edgecolor=C["navy"], facecolor="none", linewidth=1.7,
        )
        band = mpatches.Rectangle(
            (left, 0.707), width, 0.085, transform=fig.transFigure,
            facecolor="#D4E6F2", edgecolor="none",
        )
        band.set_clip_path(frame)
        fig.add_artist(band)
        fig.add_artist(frame)
        fig.text(left + 0.016, 0.75, label, fontsize=15.5 if len(headings) == 3 else 17.5, **heading)
    return fig


def style_measurement_axis(ax):
    despine(ax)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=11.3, colors=C["ink"], pad=4, length=3, width=1.0)
    ax.grid(axis="y", color="#D6E2EC", linestyle="-", linewidth=0.8)


# =============================================================================
# FIG 1: BF16 rooflines, batch sweep and L2 controls
# =============================================================================
def make_fig1_roofline(lang: str, out_dir: Path, prefix: str) -> None:
    zh = lang == "zh"
    rows = json.loads(DATA_JSON.read_text(encoding="utf-8"))["experiments"]["C"]["rows"]
    flushed = {r["m"]: r for r in rows if r["l2_flush_mib"] == 256}
    controls = {r["m"]: r for r in rows if r["l2_flush_mib"] == 0}
    batches = sorted(flushed)
    intensity = [flushed[m]["arithmetic_intensity_flop_per_byte"] for m in batches]
    compute = [flushed[m]["effective_tflops"] for m in batches]
    bandwidth = [flushed[m]["effective_io_gbps"] / 1000 for m in batches]
    ridge = max(compute) / max(bandwidth)

    fig = measurement_figure(
        "gemm_tiles.svg",
        ("(a)  理论上限与 H20 实测值", "(b)  H20 的算力与带宽") if zh else
        ("(a)  Rooflines and H20 measurements", "(b)  H20 throughput by batch size"),
    )
    roof = fig.add_axes([0.081, 0.205, 0.390, 0.458])
    style_measurement_axis(roof)
    roof.set_xscale("log")
    roof.set_yscale("log")
    roof.set_xlim(0.78, 2100)
    roof.set_ylim(1.9, 2600)
    roof.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    roof.set_yticks([10, 100, 1000], ["10", "100", "1000"])
    roof.minorticks_off()
    roof.set_xlabel("算术强度 (FLOP/B)" if zh else "Arithmetic intensity (FLOP/B)", fontsize=12, labelpad=6)
    roof.set_ylabel("算力 (TFLOPS)" if zh else "Throughput (TFLOPS)", fontsize=12, labelpad=5)

    # Include the exact knee of each piecewise-linear roof, even on logarithmic axes.
    h20_knee, h100_knee = 148 / 4, 989 / 3.35
    roof.axvspan(h20_knee, h100_knee, facecolor="#FFF4D9", zorder=0)
    theory = "理论上限" if zh else "peak"
    for peak, bw, name, color, style in [
        (989, 3.35, f"H100 {theory}", "#AB660B", "-"),
        (148, 4.00, f"H20 {theory}", C["blue_line"], "--"),
        (max(compute), max(bandwidth), "H20 实测包络" if zh else "H20 empirical", C["navy"], "-"),
    ]:
        x = np.array([0.78, peak / bw, 2100])
        roof.plot(x, np.minimum(peak, bw * x), color=color, ls=style, lw=2.0, label=name)
    roof.scatter(intensity, compute, s=44, facecolor="#91C6E6", edgecolor=C["navy"],
                 linewidth=1.15, zorder=4, label="H20 实测点" if zh else "H20 GEMM")
    roof.legend(loc="upper left", fontsize=11, edgecolor="none", framealpha=1,
                borderaxespad=0.15, handlelength=2.3)
    for knee, peak, color in [(h20_knee, 148, C["blue_line"]), (h100_knee, 989, "#AB660B")]:
        roof.scatter(knee, peak, s=42, marker="s", facecolor=color, edgecolor="white", zorder=5)
        roof.annotate(f"{knee:.1f}", (knee, peak), xytext=(-4, 10), textcoords="offset points",
                      ha="right", va="bottom", fontsize=11, weight="bold", color=color)
    roof.scatter(ridge, max(compute), s=41, marker="D", facecolor=C["navy"], edgecolor="white", zorder=6)
    roof.annotate(
        f"{ridge:.1f} FLOP/B", (ridge, max(compute)), xytext=(172, 30), fontsize=11.5,
        color=C["navy"], weight="bold", ha="center",
        arrowprops=dict(arrowstyle="-", color=C["navy"], lw=1.1, shrinkB=4),
    )
    roof.text(0.97, 0.085, "BF16 GEMM   ·   K = 4096   ·   N = 14336",
              transform=roof.transAxes, ha="right", fontsize=10.2, color=C["muted"])

    # Independent y scales share the same batch positions. A crossing between
    # unrelated units on a twin axis would imply a spurious crossover.
    x = np.arange(len(batches))
    boundary = batches.index(64) - 0.5
    top = fig.add_axes([0.567, 0.473, 0.408, 0.186])
    bottom = fig.add_axes([0.567, 0.205, 0.408, 0.186], sharex=top)
    for ax, values, unit, ticks, mark, color, fill in [
        (top, compute, "TFLOPS", [0, 75, 150], "o", C["blue_line"], "#A3CFE7"),
        (bottom, bandwidth, "TB/s", [0, 1.5, 3], "s", "#9B5C07", "#FFD487"),
    ]:
        style_measurement_axis(ax)
        ax.set_xlim(-0.32, len(batches) - 0.68)
        ax.set_ylim(0, ticks[-1] * 1.03)
        ax.set_yticks(ticks, [str(v) for v in ticks])
        ax.axvline(boundary, color=C["muted"], lw=1.2, ls="--")
        ax.plot(x, values, color=color, lw=2.3, marker=mark, ms=6.6, mfc=fill, mew=1.35)
        ax.set_title(unit, fontsize=11.4, weight="bold", loc="left", color=color, pad=5)
        high = "实测最高" if zh else "Measured max"
        ax.set_title(f"{high}  {max(values):.2f}", fontsize=11.4, loc="right", color=color, pad=5)
    top.tick_params(axis="x", labelbottom=False, length=0)
    top.text(1.75, 116, "访存受限" if zh else "Memory-bound", ha="center", fontsize=12, color=C["navy"])
    bottom.text(8.65, 2.30, "算力受限" if zh else "Compute-bound", ha="center", fontsize=12, color=C["navy"])
    top.text(1.75, 90, "M ≤ 32", ha="center", fontsize=11, color=C["muted"])
    bottom.text(8.65, 1.78, "M ≥ 64", ha="center", fontsize=11, color=C["muted"])
    bottom.set_xticks(x, [str(m) if m < 1024 else f"{m // 1024}K" for m in batches], fontsize=10.0)
    bottom.set_xlabel("批量大小 M" if zh else "Batch size M", fontsize=12, labelpad=6)

    fig.text(0.01, 0.03, "L2 驱逐前后 p50（256 MiB 缓冲区）" if zh else "p50 without / with L2 flush (256 MiB)",
             fontsize=12, color=C["navy"], weight="bold")
    for left, m in zip((0.35, 0.68), sorted(controls)):
        before = controls[m]["p50_us"]
        after = flushed[m]["p50_us"]
        delta = 100 * (after / before - 1)
        fig.text(left, 0.03, f"M = {m}   {before:.2f} → {after:.2f} μs  ({delta:+.2f}%)",
                 fontsize=11.6, color=C["ink"], family="DejaVu Sans")
    save_fig(fig, out_dir, "fig1_h100_vs_h20_roofline", prefix)


def make_fig2_abbaab(lang: str, out_dir: Path, prefix: str) -> None:
    export_concept(out_dir, "short_kernel_timing", "fig2_abbaab_methodology", prefix)


# =============================================================================
# FIG 3: SGLang #54712 — Marlin layer and kernel speedups on four H20s
# =============================================================================
def make_fig3_sglang_54712(lang: str, out_dir: Path, prefix: str) -> None:
    zh = lang == "zh"
    fig = measurement_figure(
        "moe_shards.svg",
        ("(a)  单层端到端（含 AllReduce）", "(b)  纯 MoE 内核") if zh else
        ("(a)  Full layer with AllReduce", "(b)  MoE kernel only"),
    )

    # Matched pairs from the SGLang #54712 sweep: M, layer + AllReduce, MoE kernel.
    measurements = [
        (1,    1.24, 1.43),
        (2,    1.28, 1.47),
        (4,    1.27, 1.41),
        (32,   1.08, 1.34),
        (64,   1.14, 1.36),
        (128,  1.14, 1.31),
        (512,  0.86, 0.85),
        (1024, 0.96, 0.96),
    ]
    batches, layer, kernel = zip(*measurements)
    x = np.arange(len(batches))
    eager_start = batches.index(512)
    fills = [C["blue_fill"] if i < eager_start else "#FFD48F" for i in x]
    ticks = [0.8, 1.0, 1.2, 1.4]
    for left, ratios in ((0.067, layer), (0.575, kernel)):
        ax = fig.add_axes([left, 0.205, 0.409, 0.418])
        style_measurement_axis(ax)
        ax.set_xlim(-0.55, len(batches) - 0.45)
        ax.set_ylim(0.72, 1.58)
        ax.set_yticks(ticks, [f"{v:.1f}×" for v in ticks])
        ax.set_xticks(x, [str(m) for m in batches])
        ax.set_xlabel("批量大小 M" if zh else "Batch size M", fontsize=12, labelpad=6)
        ax.axvspan(eager_start - 0.5, len(batches) - 0.45, color="#FFF6E4", zorder=0)
        ax.axvline(eager_start - 0.5, color="#B3C3CD", lw=0.9, ls="--")
        ax.axhline(1.0, color=C["navy"], lw=1.6, zorder=3)
        ax.bar(x, np.array(ratios) - 1, bottom=1, width=0.62, color=fills,
               edgecolor=C["navy"], lw=1.25, zorder=2)
        for i, ratio in enumerate(ratios):
            above = ratio >= 1
            ax.annotate(f"{ratio:.2f}", (i, ratio), xytext=(0, 5 if above else -5),
                        textcoords="offset points", va="bottom" if above else "top",
                        bbox=dict(facecolor=C["white"] if above else "#FFF6E4", edgecolor="none", pad=0),
                        ha="center", color=C["navy"], weight="bold", family="STIXGeneral", fontsize=13)
        ax.text(2.5, 1.65, "解码 · CUDA Graph" if zh else "Decode · CUDA Graph",
                fontsize=12.6, ha="center", va="center", weight="bold", color=C["blue_line"])
        ax.text(6.5, 1.65, "预填充 · Eager" if zh else "Prefill · Eager",
                fontsize=11.6, ha="center", va="center", weight="bold", color="#925508")
    fig.text(0.5, 0.03,
             "加速比 = flashinfer_mxfp4 耗时 / Marlin 耗时        高于 1× 表示 Marlin 更快"
             if zh else "Speedup = flashinfer_mxfp4 latency / Marlin latency        Above 1×, Marlin is faster",
             ha="center", fontsize=11.8, color=C["ink"])
    save_fig(fig, out_dir, "fig3_sglang_54712_marlin_sm90", prefix)


def make_fig4_antipatterns(lang: str, out_dir: Path, prefix: str) -> None:
    export_concept(out_dir, "decode_four_overheads", "fig4_decode_four_antipatterns", prefix)


def horizontal_axis(ax, xmax, ticks, *, speedup=False, rows=0):
    """One common scale per panel, with a 1× origin for relative gains."""
    ax.set_xlim(1 if speedup else 0, xmax)
    ax.set_xticks(ticks, [f"{t:g}×" if speedup else f"{t:g}" for t in ticks])
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=11.3, pad=4, length=3, colors=C["ink"])
    ax.set_axisbelow(True)
    if rows:
        # Leave the label lines clear, including the first glyph at the origin.
        ax.spines["left"].set_visible(False)
        half_height = 0.19 if speedup else 0.30
        for y in range(rows):
            ax.vlines(ticks, y - half_height, y + half_height,
                      colors=C["grid"], linewidth=0.9, zorder=0)
    else:
        ax.grid(axis="x", color="#D6E2EC", linestyle="-", linewidth=0.8)
    despine(ax)


def keys(fig, x, y, entries, size=12):
    handles = []
    for c, label in entries:
        if c == "control":
            handles.append(Line2D([], [], linestyle="none", marker="o", markersize=6,
                                  color=C["gray_line"], label=label))
        else:
            handles.append(mpatches.Patch(facecolor=C[c + "_fill"], edgecolor=C[c + "_line"],
                                          linewidth=1.05, label=label))
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(x, y), frameon=False,
               ncol=len(entries), fontsize=size, handletextpad=0.55,
               handlelength=1.6, columnspacing=1.8, borderaxespad=0)


def make_fig5_zero_copy(lang: str, out_dir: Path, prefix: str) -> None:
    zh = lang == "zh"
    fig = measurement_figure(
        "strided_lanes.svg",
        ("(a)  线性解码   ·   vLLM #72208", "(b)  专家权重量化   ·   Triton #13196") if zh else
        ("(a)  Linear decode   ·   vLLM #72208", "(b)  Expert quantization   ·   Triton #13196"),
    )
    # Part 2, Tables 1 and 2. Keep the two latency scales independent.
    linear = [
        ("4 × 8     ·    Strided V", 3.62, 2.46),
        ("17 × 8   ·    Strided V + pad", 5.35, 4.13),
        ("17 × 8   ·    Packed QKV", 8.14, 4.14),
        ("64 × 8   ·    Strided V", 13.30, 12.16),
    ]
    expert = [
        ("GPT-OSS-20B   ·   Gate/up   ·   MXFP4", 764.05, 377.70),
        ("GPT-OSS-20B   ·   Down   ·   MXFP4", 385.62, 193.25),
        ("Mixtral-8×7B    ·   Down   ·   MXFP4", 1297.63, 652.61),
        ("GPT-OSS-20B   ·   Down   ·   MXFP8", 297.38, 119.55),
    ]
    for x, rows, limit, ticks in [
        (0, linear, 15.4, (0, 3, 6, 9, 12, 15)),
        (0.508, expert, 1550, (0, 300, 600, 900, 1200, 1500)),
    ]:
        ax = fig.add_axes([x + 0.024, 0.165, 0.444, 0.514])
        horizontal_axis(ax, limit, ticks, rows=len(rows))
        ax.set_ylim(-0.38, 3.74)
        for i, (label, base, opt) in enumerate(rows):
            y = 3 - i
            ax.text(0, y + 0.52, label, fontsize=12.5, va="center", color=C["navy"])
            ax.text(limit, y + 0.52, f"{base / opt:.2f}×", fontsize=15, family="STIXGeneral",
                    weight="bold", ha="right", va="center", color=C["blue_line"])
            for pos, val, color in [(y + 0.13, base, "gray"), (y - 0.13, opt, "blue")]:
                ax.barh(pos, val, 0.205, fc=C[color + "_fill"], ec=C[color + "_line"], lw=1)
                ax.text(val + limit * 0.014, pos, f"{val:.2f}", fontsize=11.4, va="center",
                        color=C[color + "_line"], bbox=dict(fc="white", ec="none", pad=0.1))
    keys(fig, 0.5, 0.04, [
        ("gray", "基线" if zh else "Baseline"),
        ("blue", "按步长直接读取" if zh else "Direct strided read"),
    ])
    save_fig(fig, out_dir, "fig5_zero_copy_speedup_h20", prefix)


def make_fig6_fusion_dispatch(lang: str, out_dir: Path, prefix: str) -> None:
    zh = lang == "zh"
    fig = measurement_figure(
        "kernel_fusion.svg",
        ("(a)  MoE 元数据融合", "(b)  Top-1 归约特化", "(c)  扫描、剪枝与消零") if zh else
        ("(a)  MoE metadata fusion", "(b)  Top-1 specialization", "(c)  Scan, pruning and zero-fill"),
    )
    metadata = [
        ("Mixtral   ·   32 tokens", 2.31, 1.14),
        ("GPT-OSS   ·   17 tokens", 2.31, 1.26),
        ("GPT-OSS   ·   64 tokens", 2.33, 1.23),
        ("DeepSeek-V3   ·   32 tokens", 2.58, 1.41),
        ("单专家倾斜   ·   32 tokens" if zh else "One expert   ·   32 tokens", 2.50, 1.92),
    ]
    top1 = [
        ("8 × 128256   ·   BF16", 36.43, 28.74),
        ("64 × 151936   ·   BF16", 53.34, 37.49),
        ("64 × 151936   ·   FP32", 56.86, 39.33),
        ("256 × 151936   ·   BF16", 132.61, 74.38),
        ("64 × 151936   ·   k = 2", 58.40, 58.43),
    ]
    other = [
        ("FlashInfer   ·   packbits (32)", 2.35, "amber"),
        ("FlashInfer   ·   FA2 plan + run", 1.33, "amber"),
        ("DeepGEMM   ·   1 × 512", 1.31, "amber"),
        ("DeepGEMM   ·   16 × 2048", 1.19, "amber"),
        ("vLLM   ·   AWQ Split-K", 1.15, "blue"),
        ("DeepGEMM   ·   4096 × 2048", 1.00, "amber"),
    ]
    groups = [
        ("Triton #13143   ·   Graph", [(s, a / b, "blue") for s, a, b in metadata]),
        ("SGLang #55711   ·   Graph + 清空 L2" if zh else "SGLang #55711   ·   Graph + L2 flush",
          [(s, a / b, "blue") for s, a, b in top1]),
        ("Eager   /   CUDA Graph", other),
    ]
    for index, (caption, rows) in enumerate(groups):
        left = index * (1.016 / 3)
        fig.text(left + 0.016, 0.656, caption, va="center", color=C["blue_line"], fontsize=11.6)
        ax = fig.add_axes([left + 0.019, 0.168, 0.282, 0.443])
        horizontal_axis(ax, 2.5, [1, 1.5, 2, 2.5], speedup=True, rows=len(rows))
        ax.set_ylim(-0.42, len(rows) - 0.23)
        for i, (label, ratio, color) in enumerate(rows):
            y = len(rows) - 1 - i
            ax.text(1, y + 0.42, label, fontsize=11.4, va="center")
            ax.text(2.5, y + 0.42, f"{ratio:.2f}×", fontsize=13.5, family="STIXGeneral",
                    weight="bold", ha="right", va="center", color=C["navy"])
            if round(ratio, 2) == 1:
                ax.plot(1, y, "o", ms=6, color=C["gray_line"], clip_on=False)
            else:
                ax.barh(y, ratio - 1, left=1, height=0.28,
                        fc=C[color + "_fill"], ec=C[color + "_line"], lw=1)
    keys(fig, 0.5, 0.04, [("blue", "CUDA Graph"), ("amber", "Eager"),
                          ("control", "对照组（1.00×）" if zh else "Control (1.00×)")])
    save_fig(fig, out_dir, "fig6_small_batch_launch_fusion", prefix)


def make_fig7_overview(lang: str, out_dir: Path, prefix: str) -> None:
    zh = lang == "zh"
    fig = measurement_figure(
        "gpu_overview.svg",
        ("上游 PR" if zh else "Upstream PR",),
    )
    # Representative cases from Parts 1–2. #54712 is a full TP4 layer including
    # AllReduce. #11108 uses a flushed L2, not the warm-cache replay result.
    items = [
        ("FlagGems #11108", "行填充 ReGLU 零拷贝", "Padded ReGLU reads", "Graph + L2", 3.41),
        ("Triton #13196", "MXFP 专家权重量化", "MXFP expert quantization", "Graph", 2.49),
        ("FlashInfer #10444", "分段 packbits 融合", "Fused segment_packbits", "Eager", 2.35),
        ("Triton #13143", "MoE 元数据融合", "MoE metadata fusion", "Graph", 2.03),
        ("vLLM #72208", "线性解码跨步读取", "Strided linear decode", "Graph", 1.97),
        ("SGLang #55711", "Top-1 归约特化", "Top-1 specialization", "Eager", 1.82),
        ("DeepGEMM #560", "单波次调度剪枝", "Single-wave pruning", "Eager", 1.31),
        ("SGLang #54712", "Marlin 单层（TP = 4）", "Marlin layer (TP = 4)", "Graph", 1.28),
        ("vLLM #73278", "跳过 AWQ 工作区清零", "Skip AWQ zero-fill", "Graph", 1.15),
    ]
    for x, label in [(0.215, "优化项" if zh else "Optimization"),
                     (0.46, "计时方式" if zh else "Timing"),
                     (0.591, "实测加速比" if zh else "Measured speedup")]:
        fig.text(x, 0.75, label, va="center", color=C["navy"], fontsize=17.5,
                 family=heading_fonts(), weight="bold")
    ax = fig.add_axes([0.591, 0.162, 0.322, 0.524])
    horizontal_axis(ax, 3.5, [1, 1.5, 2, 2.5, 3, 3.5], speedup=True)
    ax.set_ylim(-0.5, len(items) - 0.5)
    for i, (project, cn, en, mode, speed) in enumerate(items):
        y = len(items) - 1 - i
        ypos = 0.162 + 0.524 * (y + 0.5) / len(items)
        fig.text(0.016, ypos, project, va="center", fontsize=13.0,
                 weight="bold", color=C["navy"], family="STIXGeneral")
        fig.text(0.215, ypos, cn if zh else en, va="center", fontsize=12.5)
        fig.text(0.46, ypos, mode, va="center", fontsize=12.1, color=C["muted"])
        shade = "amber" if mode == "Eager" else "blue"
        ax.barh(y, speed - 1, left=1, height=0.54, fc=C[shade + "_fill"],
                ec=C[shade + "_line"], lw=1.2)
        fig.text(0.979, ypos, f"{speed:.2f}×", va="center", ha="right", fontsize=15,
                 family="STIXGeneral", weight="bold", color=C["navy"])
    fig.text(0.5, 0.03,
             "各行采用不同工作负载和各自的基线。Graph + L2 表示回放前清空 L2 缓存。" if zh else
             "Workloads and baselines differ across rows. Graph + L2 uses an L2 flush before replay.",
             ha="center", fontsize=11.8)
    save_fig(fig, out_dir, "fig7_h20_cookbook_overview_summary", prefix)


def make_fig8_kv_cache_multitier(lang: str, out_dir: Path, prefix: str) -> None:
    zh = lang == "zh"
    rows = json.loads(DATA_JSON.read_text(encoding="utf-8"))["experiments"]["B"]["rows"]
    by_key = {(r["cache"], r["isl"]): r for r in rows}
    fig = measurement_figure(
        "cache_tiers.svg",
        ("(a)  首个 Token 延迟   ·   TTFT (ms)", "(b)  每个输出 Token 延迟   ·   TPOT (ms)") if zh else
        ("(a)  Time to first token   ·   TTFT (ms)", "(b)  Time per output token   ·   TPOT (ms)"),
    )
    series = [("baseline", "gray"), ("gpu_only", "amber"), ("gpu_host", "blue")]
    categories = [(4096, "p50"), (4096, "p95"), (8192, "p50"), (8192, "p95")]
    for left, metric, pct, limit, ticks in [
        (0, "ttft", "p50", 3750, [0, 1000, 2000, 3000]),
        (0.508, "tpot", "p95", 44.5, [0, 10, 20, 30, 40]),
    ]:
        field = f"{metric}_{pct}_ms"
        drops = [100 * (1 - by_key["gpu_host", n][field] / by_key["baseline", n][field])
                 for n in (4096, 8192)]
        summary = ("相对无缓存基线" if zh else "Tiered vs. baseline") + f"  ({pct})"
        fig.text(left + 0.02, 0.65, summary, color=C["ink"], fontsize=12.3, va="center")
        fig.text(left + 0.47, 0.65, f"4K  −{drops[0]:.1f}%      8K  −{drops[1]:.1f}%",
                 va="center", ha="right", fontsize=14.5, family="STIXGeneral",
                 weight="bold", color=C["blue_line"])
        ax = fig.add_axes([left + 0.072, 0.167, 0.407, 0.435])
        horizontal_axis(ax, limit, ticks)
        ax.set_ylim(-0.5, 3.5)
        ax.set_yticks([3, 2, 1, 0], [f"{n // 1024}K\n{p}" for n, p in categories])
        ax.tick_params(axis="y", length=0, pad=9, labelsize=12, colors=C["ink"])
        ax.axhline(1.5, lw=1, color=C["border"])
        for i, (n, p) in enumerate(categories):
            for j, (key, color) in enumerate(series):
                y = 3 - i + (1 - j) * 0.263
                value = by_key[key, n][f"{metric}_{p}_ms"]
                ax.barh(y, value, height=0.205, fc=C[color + "_fill"], ec=C[color + "_line"], lw=1)
                text = f"{value:.1f}" if metric == "ttft" else f"{value:.2f}"
                ax.text(value + 0.015 * limit, y, text, va="center", fontsize=11.1,
                        color=C["ink"], bbox=dict(fc="white", ec="none", pad=0.1))
    keys(fig, 0.5, 0.04, [
        ("gray", "无前缀缓存" if zh else "No prefix cache"),
        ("amber", "仅 GPU 缓存" if zh else "GPU only"),
        ("blue", "GPU + 8 GiB 主机缓存" if zh else "GPU + 8 GiB host cache"),
    ])
    save_fig(fig, out_dir, "fig8_h20_kv_cache_multitier", prefix)


def make_fig9_page_rss_and_pd_sizing(lang: str, out_dir: Path, prefix: str) -> None:
    zh = lang == "zh"
    raw = json.loads(DATA_JSON.read_text(encoding="utf-8"))["experiments"]["B"]
    fig = measurement_figure(
        "cache_pages.svg",
        ("(a)  前缀命中率损失", "(b)  主机 RSS 峰值", "(c)  预填充与解码配比") if zh else
        ("(a)  Prefix hit-rate loss", "(b)  Peak host RSS", "(c)  Prefill / decode ratio"),
    )
    # Each pair is the hit-rate difference between a full page and one token short.
    hits = {(r["page_size"], r["nominal"], r["prefix_tokens"]): r["prefix_token_hit_rate"]
            for r in raw["alignment"]}
    keys(fig, 0.161, 0.651, [("blue", "Page = 16"), ("amber", "Page = 64")], size=11.2)
    ax = fig.add_axes([0.046, 0.204, 0.254, 0.384])
    style_measurement_axis(ax)
    for index, n in enumerate((512, 2048, 4096)):
        for size, color, off in [(16, "blue", -0.202), (64, "amber", 0.202)]:
            loss = 100 * (hits[size, n, n] - hits[size, n, n - 1])
            ax.bar(index + off, loss, 0.352, fc=C[color + "_fill"], ec=C[color + "_line"], lw=1.2)
            ax.text(index + off, loss + 0.32, f"{loss:.2f}", ha="center", va="bottom",
                    family="STIXGeneral", weight="bold", fontsize=11.8, color=C[color + "_line"])
    ax.set_xticks([0, 1, 2], ["512", "2048", "4096"])
    ax.set_xlim(-0.56, 2.56)
    ax.set_ylim(0, 13.3)
    ax.set_yticks([0, 3, 6, 9, 12])
    ax.set_xlabel("名义前缀长度（tokens）" if zh else "Nominal prefix length (tokens)", fontsize=11.5)
    ax.text(0, 1.015, "损失（百分点）" if zh else "Loss (percentage points)",
            transform=ax.transAxes, va="bottom", fontsize=10.8)

    # The 16 GiB configuration was only started, never run under load.
    rss = {r["cache"]: r for r in raw["host_rss_startups"]}
    keys(fig, 0.5, 0.651, [("blue", "冷启动" if zh else "Startup"),
                           ("amber", "全程" if zh else "Full run")], size=11.2)
    ax = fig.add_axes([0.359, 0.204, 0.277, 0.409])
    horizontal_axis(ax, 30, [0, 10, 20, 30], rows=4)
    ax.set_ylim(-0.39, 3.78)
    for i, (case, quota) in enumerate([("gpu_only", 0), ("gpu_host", 8), ("layout64", 8), ("rss_more", 16)]):
        row = rss[case]
        y = 3 - i
        label = f"Host {quota} GiB   ·   Page = {row['page_size']}"
        ax.text(0, y + 0.53, label + (" *" if case == "rss_more" else ""), va="center", fontsize=11.7)
        for pos, field, color in [(y + 0.158, "startup_rss_peak_gib", "blue"),
                                  (y - 0.119, "total_rss_peak_gib", "amber")]:
            if case == "rss_more" and field == "total_rss_peak_gib":
                continue
            value = row[field]
            ax.barh(pos, value, 0.22, fc=C[color + "_fill"], ec=C[color + "_line"], lw=1.05)
            ax.text(value + 0.52, pos, f"{value:.2f}", va="center", fontsize=11,
                    color=C["navy"], bbox=dict(fc="white", ec="none", pad=0.1))
    ax.set_xlabel("进程树 RSS（GiB）" if zh else "Process tree RSS (GiB)", fontsize=11.5)

    # Illustrative effective throughputs (tokens/s) and a common load factor.
    # The two lines are estimates, not measured cluster throughput.
    ax = fig.add_axes([0.717, 0.204, 0.258, 0.384])
    style_measurement_axis(ax)
    q = np.linspace(4, 32, 200)
    h20 = (3200.0 / 9100.0) * 0.55
    h100 = (2700.0 / 54000.0) * 0.55
    ax.axhline(1, color=C["gray_line"], linestyle=":", lw=1.15)
    ax.plot(q, q * h20, color=C["blue_line"], lw=2.6, label="H20")
    ax.plot(q, q * h100, color=C["amber_line"], lw=2.4, ls="--", label="H100")
    for x in (8, 16, 32):
        ax.scatter(x, x * h20, s=50, fc=C["blue_fill"], ec=C["navy"], lw=1.3, zorder=4)
        ax.annotate(f"{x * h20:.1f}", (x, x * h20), xytext=(-6, 5), textcoords="offset points",
                    ha="right", color=C["blue_line"], fontsize=13, weight="bold", family="STIXGeneral")
    ax.set_xlim(3, 33.5)
    ax.set_ylim(0, 7)
    ax.set_xticks([4, 8, 16, 24, 32])
    ax.set_yticks([0, 1, 2, 4, 6])
    ax.set_xlabel("输入 / 输出长度（ISL / OSL）" if zh else "ISL / OSL", fontsize=11.5)
    ax.text(0, 1.015, r"$N_P \,/\, N_D$", va="bottom", transform=ax.transAxes, fontsize=11)
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.5, 1.16), ncol=2,
              handlelength=1.9, handletextpad=0.55, columnspacing=1.5, fontsize=11.3)
    fig.text(0.5, 0.03,
             "(a) 比较对齐前缀与少 1 个 Token 时的命中率。     * 16 GiB 配额仅测冷启动。" if zh else
             "Panel (a) compares aligned prefixes with prefixes one token shorter.     * Startup only at 16 GiB.",
             ha="center", fontsize=11.8)
    save_fig(fig, out_dir, "fig9_h20_page_rss_and_pd_sizing", prefix)


def make_fig10_pd_24gpu_roce(lang: str, out_dir: Path, prefix: str) -> None:
    zh = lang == "zh"
    rows = json.loads(DATA_JSON.read_text(encoding="utf-8"))["experiments"]["A"]["rows_24gpu"]
    by_tk = {(r["topology"], r["target_qps"]): r for r in rows}
    qps = [16, 32, 48, 64]
    x = np.arange(len(qps))

    fig = measurement_figure(
        "pd_roce.svg",
        ("(a)  首字延迟 · TTFT P95", "(b)  解码尾延迟 · TPOT P99", "(c)  达标吞吐 · SLO Goodput") if zh else
        ("(a)  First token · TTFT P95", "(b)  Decode tail · TPOT P99", "(c)  SLO goodput"),
    )

    styles = [
        ("colocated_24gpu", "gray", "s", "--"),
        ("pd_12p12d_24gpu", "amber", "^", "-."),
        ("pd_16p8d_24gpu", "blue", "o", "-"),
    ]

    # Panel (a): TTFT P95 across QPS 16 -> 64
    ax = fig.add_axes([0.052, 0.204, 0.246, 0.398])
    style_measurement_axis(ax)
    for topo, c, mk, ls in styles:
        ys = [by_tk[topo, q]["ttft_p95_ms"] for q in qps]
        ax.plot(x, ys, color=C[c + "_line"], ls=ls, lw=2.3, marker=mk, ms=6.2,
                mfc=C[c + "_fill"], mec=C["navy"] if c == "blue" else C[c + "_line"], mew=1.2, zorder=4)
    for idx_q, topo, c, dx, dy, ha in [
        (1, "pd_16p8d_24gpu", "blue", 4, -14, "left"),
        (1, "colocated_24gpu", "gray", -4, 9, "right"),
        (3, "pd_16p8d_24gpu", "blue", 0, -14, "center"),
        (3, "colocated_24gpu", "gray", 0, -13, "center"),
        (3, "pd_12p12d_24gpu", "amber", 0, 11, "center"),
    ]:
        val = by_tk[topo, qps[idx_q]]["ttft_p95_ms"]
        ax.annotate(f"{val:.0f}", (idx_q, val), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", family="STIXGeneral", weight="bold", fontsize=11.8,
                    color=C[c + "_line"])
    ax.set_xticks(x, [str(q) for q in qps])
    ax.set_xlim(-0.32, 3.38)
    ax.set_ylim(100, 685)
    ax.set_yticks([150, 300, 450, 600])
    ax.set_xlabel("总设定请求率（QPS）" if zh else "Target cluster QPS", fontsize=11.5)
    ax.text(0, 1.02, "TTFT P95 (ms)", transform=ax.transAxes, va="bottom", fontsize=10.8)

    # Panel (b): TPOT P99 vs 50 ms/tok SLO ceiling
    ax = fig.add_axes([0.388, 0.204, 0.246, 0.398])
    style_measurement_axis(ax)
    ax.axhspan(50, 62, facecolor="#FFF4D9", zorder=0)
    ax.axhline(50, color=C["amber_line"], linestyle=":", lw=1.35, zorder=2)
    ax.text(1.85, 48.0, "SLO = 50 ms", fontsize=10.6, weight="bold", color=C["amber_line"], ha="center", va="top")
    for topo, c, mk, ls in styles:
        ys = [by_tk[topo, q]["tpot_p99_ms"] for q in qps]
        ax.plot(x, ys, color=C[c + "_line"], ls=ls, lw=2.3, marker=mk, ms=6.2,
                mfc=C[c + "_fill"], mec=C["navy"] if c == "blue" else C[c + "_line"], mew=1.2, zorder=4)
    for topo, c, dx, dy, ha in [
        ("colocated_24gpu", "gray", 0, 10, "center"),
        ("pd_16p8d_24gpu", "blue", 0, 10, "center"),
        ("pd_12p12d_24gpu", "amber", 0, -13, "center"),
    ]:
        val = by_tk[topo, 64]["tpot_p99_ms"]
        ax.annotate(f"{val:.1f}", (3, val), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", family="STIXGeneral", weight="bold", fontsize=11.8,
                    color=C[c + "_line"])
    ax.set_xticks(x, [str(q) for q in qps])
    ax.set_xlim(-0.32, 3.38)
    ax.set_ylim(0, 62)
    ax.set_yticks([0, 15, 30, 45, 60])
    ax.set_xlabel("总设定请求率（QPS）" if zh else "Target cluster QPS", fontsize=11.5)
    ax.text(0, 1.02, "TPOT P99 (ms/tok)", transform=ax.transAxes, va="bottom", fontsize=10.8)

    # Panel (c): SLO Goodput (req/s) across QPS 16, 32, 48, 64
    ax = fig.add_axes([0.697, 0.204, 0.272, 0.432])
    horizontal_axis(ax, 72, [0, 20, 40, 60], rows=4)
    ax.set_ylim(-0.46, 3.82)
    for i, q in enumerate(qps):
        y = 3 - i
        ax.text(0, y + 0.50, f"Target = {q} req/s" if not zh else f"设定流量  {q} req/s",
                va="center", fontsize=11.3, color=C["navy"])
        for j, (topo, c, _, _) in enumerate(styles):
            pos = y + (1 - j) * 0.23
            gp = by_tk[topo, q]["slo_goodput_rps"]
            ax.barh(pos, gp, height=0.185, fc=C[c + "_fill"], ec=C[c + "_line"], lw=1.0)
            ax.text(gp + 1.0, pos, f"{gp:.2f}", va="center", fontsize=10.4,
                    family="STIXGeneral", weight="bold" if c != "gray" else "normal",
                    color=C["navy"] if c != "gray" else C["muted"],
                    bbox=dict(fc="white", ec="none", pad=0.08))
    ax.set_xlabel("达标有效吞吐（req/s）" if zh else "SLO goodput (req/s)", fontsize=11.5)

    keys(fig, 0.5, 0.04, [
        ("gray", "24×混布（Colocated）" if zh else "24×Colocated"),
        ("amber", "12P12D（1:1 均衡）" if zh else "12P12D (1:1)"),
        ("blue", "16P8D（2:1 偏预填充）" if zh else "16P8D (2:1)"),
    ])
    save_fig(fig, out_dir, "fig10_h20_pd_24gpu_roce", prefix)


def generate_all(lang: str = "zh") -> None:
    configure_style(lang)
    out_dir = ROOT_DIR / "assets" / "figures" if lang == "zh" else ROOT_DIR / "assets" / "figures" / "en"
    prefix = "" if lang == "zh" else "en/"

    for name in ("hopper_whole_block_sharding", "strided_zero_copy", "small_batch_overhead_reduction"):
        preview(out_dir / f"concept_{name}.svg")
    make_fig1_roofline(lang, out_dir, prefix)
    make_fig2_abbaab(lang, out_dir, prefix)
    make_fig3_sglang_54712(lang, out_dir, prefix)
    make_fig4_antipatterns(lang, out_dir, prefix)
    make_fig5_zero_copy(lang, out_dir, prefix)
    make_fig6_fusion_dispatch(lang, out_dir, prefix)
    make_fig7_overview(lang, out_dir, prefix)
    make_fig8_kv_cache_multitier(lang, out_dir, prefix)
    make_fig9_page_rss_and_pd_sizing(lang, out_dir, prefix)
    make_fig10_pd_24gpu_roce(lang, out_dir, prefix)
    print(f"All 10 publication figures ({lang}) generated in {out_dir}")


if __name__ == "__main__":
    generate_all("zh")
