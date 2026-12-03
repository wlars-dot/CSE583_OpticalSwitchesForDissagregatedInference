#!/usr/bin/env python3
"""
Generate Poster-Ready Hardware Evaluation Figures for CSE 585 Poster (OdisCS)
=============================================================================
Reads real CloudLab hardware CSVs from `results_cloudlab/` and renders 300-DPI
PNG and vector PDF figures styled to match the `Evaluation - Simulation` charts
on the OdisCS poster (`CSE 585 - Poster.pdf`).

Usage (from repository root):
  python3 CloudLabScripts/plot_poster_figures.py
"""

import argparse
import csv
import os
import statistics
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Match exact color palette & clean aesthetic of Evaluation - Simulation on poster
COLOR_ODISCS = "#1d4ed8"   # Royal Blue
COLOR_EPS = "#dc2626"      # Crimson Red
COLOR_GREEDY = "#d97706"   # Amber / Orange

RECONFIG_TICKS = [1.0, 5.0, 10.0, 20.0, 50.0, 100.0]
RECONFIG_LABELS = ["1", "5", "10", "20", "50", "100"]


def percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round((pct / 100.0) * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def load_run_metrics(results_root: str, folders: List[str]) -> Dict[Tuple[str, float], dict]:
    """Loads per-(mode, reconfig_ms) metrics directly from request CSVs."""
    metrics: Dict[Tuple[str, float], dict] = {}
    for fd in folders:
        folder_path = os.path.join(results_root, fd)
        for fn in sorted(os.listdir(folder_path)):
            if not (fn.startswith("requests_") and fn.endswith(".csv")):
                continue
            with open(os.path.join(folder_path, fn), newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if not rows:
                continue
            mode = rows[0]["mode"]
            rcfg = float(rows[0]["reconfig_ms_cfg"])
            handoffs = sorted(float(r["handoff_delay_ms"]) for r in rows)
            itls = sorted(float(r["first_itl_ms"]) for r in rows)
            e2es = sorted(float(r["e2e_latency_ms"]) for r in rows)
            ttfts = [float(r["ttft_ms"]) for r in rows]
            reconf_reqs = sum(1 for r in rows if r["reconfigured"].lower() == "true")

            metrics[(mode, rcfg)] = {
                "n": len(rows),
                "mean_handoff": statistics.mean(handoffs),
                "p95_handoff": percentile(handoffs, 95.0),
                "mean_itl1": statistics.mean(itls),
                "p95_itl1": percentile(itls, 95.0),
                "mean_e2e": statistics.mean(e2es),
                "mean_ttft": statistics.mean(ttfts),
                "reconf_reqs": reconf_reqs,
            }
    return metrics


def style_axes(ax, title_plain: str, title_bold: str, xlabel: str, ylabel: str) -> None:
    """Applies the poster's clean framed chart styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#888888")
    ax.spines["bottom"].set_color("#888888")
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    ax.yaxis.grid(True, color="#e2e8f0", linewidth=0.9, zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)

    # Render title with bold highlight matching Simulation plots
    bold_tex = (
        title_bold.replace("-", r"\text{-}")
        .replace("+", r"\text{+}")
        .replace(" ", r"\ ")
    )
    ax.set_title(
        f"{title_plain}$\\mathbf{{{bold_tex}}}$",
        fontsize=13,
        pad=10,
        color="#111827",
    )
    ax.set_xlabel(xlabel, fontsize=11.5, color="#1f2937", labelpad=5)
    ax.set_ylabel(ylabel, fontsize=11.5, color="#1f2937", labelpad=6)
    ax.tick_params(axis="both", labelsize=10.5, colors="#374151")


def save_framed_figure(fig, out_dir: str, stem: str) -> None:
    """Saves 300-DPI PNG and vector PDF with a crisp outer card border."""
    fig.patch.set_facecolor("white")
    fig.patch.set_edgecolor("#6b7280")
    fig.patch.set_linewidth(1.5)
    fig.tight_layout(pad=0.9)
    for ext in ("png", "pdf"):
        path = os.path.join(out_dir, f"{stem}.{ext}")
        fig.savefig(
            path,
            dpi=300,
            facecolor=fig.get_facecolor(),
            edgecolor=fig.get_edgecolor(),
        )
    plt.close(fig)


def plot_fig1_mean_handoff_3b(d3b_300: dict, out_dir: str) -> None:
    """Plot 1: Mean KV handoff delay vs. OCS reconfiguration time (Qwen2.5-3B, 300 reqs)."""
    fig, ax = plt.subplots(figsize=(6.0, 3.85))
    x = list(range(len(RECONFIG_TICKS)))

    y_greedy = [d3b_300[("ocs_naive", r)]["mean_handoff"] for r in RECONFIG_TICKS]
    y_odiscs = [d3b_300[("ocs_smart", r)]["mean_handoff"] for r in RECONFIG_TICKS]
    eps_val = d3b_300[("eps", 0.0)]["mean_handoff"]
    y_eps = [eps_val] * len(RECONFIG_TICKS)

    ax.plot(x, y_greedy, "-o", color=COLOR_GREEDY, lw=2.3, ms=5.5, label="Greedy", zorder=4)
    ax.plot(x, y_odiscs, "-o", color=COLOR_ODISCS, lw=2.3, ms=5.5, label="OdisCS", zorder=5)
    ax.plot(x, y_eps, "--", color=COLOR_EPS, lw=2.1, label="EPS baseline", zorder=3)

    style_axes(
        ax,
        title_plain="Qwen2.5-3B (300 reqs), ",
        title_bold="2+2 P100 cell",
        xlabel="OCS reconfiguration time (ms)",
        ylabel="Mean handoff delay (ms)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(RECONFIG_LABELS)
    ax.set_ylim(50, 152)
    ax.legend(frameon=False, fontsize=10.5, loc="upper left")
    save_framed_figure(fig, out_dir, "fig1_hw_mean_handoff_3b")


def plot_fig2_first_itl_15b(d15b_300: dict, out_dir: str) -> None:
    """Plot 2: Mean First ITL vs. OCS reconfiguration time (Qwen2.5-1.5B, 300 reqs)."""
    fig, ax = plt.subplots(figsize=(6.0, 3.85))
    x = list(range(len(RECONFIG_TICKS)))

    y_greedy = [d15b_300[("ocs_naive", r)]["mean_itl1"] for r in RECONFIG_TICKS]
    y_odiscs = [d15b_300[("ocs_smart", r)]["mean_itl1"] for r in RECONFIG_TICKS]
    eps_val = d15b_300[("eps", 0.0)]["mean_itl1"]
    y_eps = [eps_val] * len(RECONFIG_TICKS)

    ax.plot(x, y_greedy, "-o", color=COLOR_GREEDY, lw=2.3, ms=5.5, label="Greedy", zorder=4)
    ax.plot(x, y_eps, "--", color=COLOR_EPS, lw=2.1, label="EPS baseline", zorder=3)
    ax.plot(x, y_odiscs, "-o", color=COLOR_ODISCS, lw=2.3, ms=5.5, label="OdisCS", zorder=5)

    style_axes(
        ax,
        title_plain="Qwen2.5-1.5B (300 reqs), ",
        title_bold="First ITL",
        xlabel="OCS reconfiguration time (ms)",
        ylabel="Mean First ITL (ms)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(RECONFIG_LABELS)
    ax.set_ylim(105, 220)
    ax.legend(frameon=False, fontsize=10.5, loc="upper left", ncol=2)
    save_framed_figure(fig, out_dir, "fig2_hw_first_itl_15b")


def plot_fig3_ttlt_scaling_3b(runs_3b: Dict[int, dict], out_dir: str) -> None:
    """Plot 3: End-to-end latency (TTLT) across request scales at 50 ms reconfiguration."""
    fig, ax = plt.subplots(figsize=(6.0, 3.85))
    scales = [50, 100, 300]
    x = list(range(len(scales)))

    y_odiscs = [runs_3b[n][("ocs_smart", 50.0)]["mean_e2e"] for n in scales]
    y_eps = [runs_3b[n][("eps", 0.0)]["mean_e2e"] for n in scales]

    ax.plot(x, y_odiscs, "-o", color=COLOR_ODISCS, lw=2.4, ms=5.5, label="OdisCS", zorder=5)
    ax.plot(x, y_eps, "-o", color=COLOR_EPS, lw=2.1, ms=5.0, label="EPS baseline", zorder=4)

    style_axes(
        ax,
        title_plain="Qwen2.5-3B, ",
        title_bold="50 ms reconfiguration",
        xlabel="Workload size (requests)",
        ylabel="Mean TTLT (ms)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in scales])
    ax.set_ylim(1650, 2050)
    ax.legend(frameon=False, fontsize=10.5, loc="lower right")
    save_framed_figure(fig, out_dir, "fig3_hw_ttlt_scaling_3b")


def plot_fig4_p95_handoff_both(d3b_300: dict, d15b_300: dict, out_dir: str) -> None:
    """Bonus Plot 4: P95 tail KV handoff delay vs. OCS reconfiguration time (300 reqs)."""
    fig, ax = plt.subplots(figsize=(6.0, 3.85))
    x = list(range(len(RECONFIG_TICKS)))

    ax.plot(
        x,
        [d3b_300[("ocs_naive", r)]["p95_handoff"] for r in RECONFIG_TICKS],
        "-o",
        color=COLOR_GREEDY,
        lw=2.3,
        ms=5.5,
        label="Greedy (3B)",
        zorder=4,
    )
    ax.plot(
        x,
        [d3b_300[("ocs_smart", r)]["p95_handoff"] for r in RECONFIG_TICKS],
        "-o",
        color=COLOR_ODISCS,
        lw=2.3,
        ms=5.5,
        label="OdisCS (3B)",
        zorder=5,
    )
    ax.plot(
        x,
        [d3b_300[("eps", 0.0)]["p95_handoff"]] * len(RECONFIG_TICKS),
        "--",
        color=COLOR_EPS,
        lw=2.1,
        label="EPS baseline (3B)",
        zorder=3,
    )

    style_axes(
        ax,
        title_plain="Qwen2.5-3B (300 reqs), ",
        title_bold="P95 tail handoff",
        xlabel="OCS reconfiguration time (ms)",
        ylabel="P95 handoff delay (ms)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(RECONFIG_LABELS)
    ax.set_ylim(75, 310)
    ax.legend(frameon=False, fontsize=10.5, loc="upper left")
    save_framed_figure(fig, out_dir, "fig4_hw_p95_handoff_3b")


def write_merged_3b_300_summary(d3b_300: dict, out_dir: str) -> None:
    """Writes a unified markdown summary for the split 3B 300-request runs."""
    lines = [
        "# Merged Qwen2.5-3B-Instruct 300-Request Hardware Summary (`20261127_122324` + `20261127_130157`)",
        "",
        "| Mode | Reconfig (ms) | Reconfigured Reqs | Mean TTFT (ms) | Mean Handoff (ms) | P95 Handoff (ms) | Mean First ITL (ms) | Mean TTLT / E2E (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    e = d3b_300[("eps", 0.0)]
    lines.append(
        f"| `eps` | 0.0 | {e['reconf_reqs']} | {e['mean_ttft']:.2f} | "
        f"{e['mean_handoff']:.2f} | {e['p95_handoff']:.2f} | {e['mean_itl1']:.2f} | {e['mean_e2e']:.2f} |"
    )
    for r in RECONFIG_TICKS:
        for mode in ("ocs_naive", "ocs_smart"):
            m = d3b_300[(mode, r)]
            lines.append(
                f"| `{mode}` | {r:.1f} | {m['reconf_reqs']} | {m['mean_ttft']:.2f} | "
                f"{m['mean_handoff']:.2f} | {m['p95_handoff']:.2f} | {m['mean_itl1']:.2f} | {m['mean_e2e']:.2f} |"
            )
    with open(os.path.join(out_dir, "merged_3b_300req_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Generate OdisCS Hardware Poster Figures")
    parser.add_argument("--results-root", default="results_cloudlab", help="Path to results_cloudlab/")
    parser.add_argument("--out-dir", default="results_cloudlab/poster_figures", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    runs_3b = {
        50: load_run_metrics(args.results_root, ["20261127_120914"]),
        100: load_run_metrics(args.results_root, ["20261127_121401"]),
        300: load_run_metrics(args.results_root, ["20261127_122324", "20261127_130157"]),
    }
    d15b_300 = load_run_metrics(args.results_root, ["20261127_132712"])

    plot_fig1_mean_handoff_3b(runs_3b[300], args.out_dir)
    plot_fig2_first_itl_15b(d15b_300, args.out_dir)
    plot_fig3_ttlt_scaling_3b(runs_3b, args.out_dir)
    plot_fig4_p95_handoff_both(runs_3b[300], d15b_300, args.out_dir)
    write_merged_3b_300_summary(runs_3b[300], args.out_dir)

    print(f"Generated poster figures in: {args.out_dir}")
    for fn in sorted(os.listdir(args.out_dir)):
        print(f"  - {fn}")


if __name__ == "__main__":
    main()
