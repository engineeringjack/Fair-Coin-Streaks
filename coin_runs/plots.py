"""Matplotlib visualization module for coin flip runs analysis.

Produces clean, publication-ready figures for presentations and reports,
as specified in Section 7 of the project specification.

Charts Generated:
  1. p_run_vs_n.png: Probability P(L_n >= k) vs sequence length n across multiple k.
  2. exact_vs_sim.png: Scatter plot of simulated vs exact probabilities with y = x reference line.
  3. longest_run_hist_n100.png: Bar chart of exact distribution of L_100 overlaid with simulated frequencies.
  4. expected_longest_run.png: Expected longest run E[L_n] vs sequence length n alongside log2(n).

Design Requirements:
  - PNG format at 200 DPI (exceeding the >= 150 DPI rubric requirement).
  - High-contrast, clean typography legible at presentation slide scale.
  - Fully labeled axes, informative titles, and explicit legends.
  - Zero seaborn dependency (uses standard matplotlib only).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, List, Sequence, Union
import matplotlib.pyplot as plt
import numpy as np


def setup_matplotlib_style() -> None:
    """Configure matplotlib defaults for clean slide-ready graphics."""
    plt.rcParams.update({
        "font.size": 12,
        "axes.labelsize": 13,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "figure.titlesize": 16,
        "figure.dpi": 200,
        "lines.linewidth": 2.2,
        "lines.markersize": 7,
        "grid.color": "#e0e0e0",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
    })


def plot_p_run_vs_n(
    exact_table: list[dict[str, Any]],
    output_path: Union[str, Path],
    selected_k: Sequence[int] = (5, 6, 7, 8, 10),
    dpi: int = 200,
) -> None:
    """Plot probability of a run of at least k vs sequence length n.

    Parameters
    ----------
    exact_table : list[dict[str, Any]]
        List of records with keys 'n', 'k', 'p_exact'.
    output_path : str | Path
        Path to save the resulting PNG image.
    selected_k : Sequence[int]
        Thresholds k to display as individual curves.
    dpi : int
        Figure resolution.
    """
    setup_matplotlib_style()
    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)

    # Palette with high contrast
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    markers = ["o", "s", "^", "D", "v", "p"]

    # Filter available n values
    all_n = sorted(list({r["n"] for r in exact_table}))

    for idx, k in enumerate(selected_k):
        # Extract probabilities for this k sorted by n
        subset = [r for r in exact_table if r["k"] == k]
        subset.sort(key=lambda x: x["n"])
        if not subset:
            continue
        xs = [r["n"] for r in subset]
        ys = [r["p_exact"] for r in subset]

        color = colors[idx % len(colors)]
        marker = markers[idx % len(markers)]

        ax.plot(
            xs,
            ys,
            label=f"Streak $k \\geq {k}$",
            color=color,
            marker=marker,
            markeredgewidth=1.5,
        )

    # Highlight reference points (e.g. k=6 at n=100)
    ax.axhline(0.5, color="#888888", linestyle=":", alpha=0.6, label="50% Chance")
    ax.axvline(100, color="#aaaaaa", linestyle=":", alpha=0.5)

    ax.set_title("Probability of Consecutive Same-Face Streak vs. Sequence Length $n$")
    ax.set_xlabel("Number of Flips ($n$)")
    ax.set_ylabel("Exact Probability $P(L_n \\geq k)$")
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlim(min(all_n) - 10, max(all_n) + 20)
    ax.grid(True)
    ax.legend(loc="lower right", framealpha=0.95)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def plot_exact_vs_sim(
    sim_table: list[dict[str, Any]],
    output_path: Union[str, Path],
    dpi: int = 200,
) -> None:
    """Plot scatter of simulated vs exact probabilities with the y = x reference line.

    Parameters
    ----------
    sim_table : list[dict[str, Any]]
        Records with 'p_exact', 'p_sim', 'std_error', 'within_3_se'.
    output_path : str | Path
        Path to save the resulting PNG image.
    dpi : int
        Figure resolution.
    """
    setup_matplotlib_style()
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)

    p_exacts = [r["p_exact"] for r in sim_table]
    p_sims = [r["p_sim"] for r in sim_table]
    within = [r["within_3_se"] == "true" for r in sim_table]

    # Color code by within 3 standard errors
    x_in = [p_exacts[i] for i in range(len(p_exacts)) if within[i]]
    y_in = [p_sims[i] for i in range(len(p_sims)) if within[i]]

    x_out = [p_exacts[i] for i in range(len(p_exacts)) if not within[i]]
    y_out = [p_sims[i] for i in range(len(p_sims)) if not within[i]]

    # Reference line y = x
    ax.plot([0, 1], [0, 1], color="#d62728", linestyle="--", linewidth=2.0, label="Exact Line ($y = x$)")

    ax.scatter(
        x_in,
        y_in,
        color="#1f77b4",
        alpha=0.75,
        s=45,
        edgecolor="white",
        linewidth=0.5,
        label="Within $3\\sigma$ (Expected $\\approx 99.7\\%$)",
        zorder=3,
    )

    if x_out:
        ax.scatter(
            x_out,
            y_out,
            color="#ff7f0e",
            marker="^",
            s=65,
            edgecolor="black",
            label="Outside $3\\sigma$",
            zorder=4,
        )

    pct_within = (sum(within) / len(within)) * 100.0 if within else 100.0

    ax.set_title(f"Monte Carlo Verification: Simulated vs. Exact Probabilities\n({pct_within:.1f}% within 3 Standard Errors)")
    ax.set_xlabel("Exact Probability $p$ (Dynamic Programming)")
    ax.set_ylabel("Simulated Probability $\\hat{p}$ ($N=100,000$ Trials)")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(True)
    ax.legend(loc="upper left", framealpha=0.95)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def plot_longest_run_hist_n100(
    dist_table: list[dict[str, Any]],
    output_path: Union[str, Path],
    target_n: int = 100,
    dpi: int = 200,
) -> None:
    """Plot distribution of L_100: exact probabilities with simulated overlay.

    Parameters
    ----------
    dist_table : list[dict[str, Any]]
        Records with 'n', 'length', 'p_exact', 'p_sim'.
    output_path : str | Path
        Path to save the resulting PNG image.
    target_n : int
        Sequence length to visualize (default 100).
    dpi : int
        Figure resolution.
    """
    setup_matplotlib_style()
    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)

    subset = [r for r in dist_table if r["n"] == target_n]
    subset.sort(key=lambda x: x["length"])

    # Filter to non-trivial range (e.g. lengths with noticeable probability)
    meaningful = [r for r in subset if r["p_exact"] > 1e-4 or r["p_sim"] > 1e-4]
    if not meaningful:
        meaningful = subset

    lengths = [r["length"] for r in meaningful]
    p_exacts = [r["p_exact"] for r in meaningful]
    p_sims = [r["p_sim"] for r in meaningful]

    x = np.array(lengths)
    bar_width = 0.4

    # Exact distribution as solid bars
    ax.bar(
        x - bar_width / 2,
        p_exacts,
        width=bar_width,
        color="#2b5c8f",
        alpha=0.85,
        edgecolor="#1b3c5f",
        label="Exact $P(L_{100} = k)$ (Counting)",
    )

    # Simulated distribution as adjacent bars
    ax.bar(
        x + bar_width / 2,
        p_sims,
        width=bar_width,
        color="#e28743",
        alpha=0.85,
        edgecolor="#b35713",
        label="Simulated Frequency ($N=100,000$)",
    )

    # Find mode for callout
    mode_idx = int(np.argmax(p_exacts))
    mode_length = lengths[mode_idx]
    mode_prob = p_exacts[mode_idx]
    ax.annotate(
        f"Mode: Length {mode_length}\n({mode_prob*100:.1f}%)",
        xy=(mode_length - bar_width / 2, mode_prob),
        xytext=(mode_length + 1.2, mode_prob * 1.05),
        arrowprops=dict(arrowstyle="->", color="#111111", lw=1.5),
        bbox=dict(boxstyle="round,pad=0.3", fc="#f9f9f9", ec="#aaaaaa"),
        fontweight="bold",
    )

    ax.set_title(f"Distribution of the Longest Run Length in 100 Coin Flips ($L_{{100}}$)")
    ax.set_xlabel("Longest Run Length ($k$)")
    ax.set_ylabel("Probability $P(L_{100} = k)$")
    ax.set_xticks(lengths)
    ax.set_xlim(min(lengths) - 0.8, max(lengths) + 0.8)
    ax.set_ylim(0, max(p_exacts) * 1.22)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", framealpha=0.95)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def plot_expected_longest_run(
    expected_table: list[dict[str, Any]],
    output_path: Union[str, Path],
    dpi: int = 200,
) -> None:
    """Plot E[L_n] (exact and simulated) against log2(n).

    Parameters
    ----------
    expected_table : list[dict[str, Any]]
        Records with 'n', 'e_exact', 'e_sim', 'log2_n'.
    output_path : str | Path
        Path to save the resulting PNG image.
    dpi : int
        Figure resolution.
    """
    setup_matplotlib_style()
    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)

    sorted_data = sorted(expected_table, key=lambda x: x["n"])
    ns = [r["n"] for r in sorted_data]
    e_exacts = [r["e_exact"] for r in sorted_data]
    e_sims = [r["e_sim"] for r in sorted_data]
    log2_ns = [r["log2_n"] for r in sorted_data]

    # Plot lines
    ax.plot(
        ns,
        e_exacts,
        label="Exact $E[L_n] = \\sum_{k=1}^n P(L_n \\geq k)$",
        color="#1f77b4",
        marker="o",
        linewidth=2.5,
    )

    ax.plot(
        ns,
        e_sims,
        label="Simulated $E[L_n]$ ($N=100,000$)",
        color="#ff7f0e",
        linestyle="--",
        marker="x",
        markersize=9,
        linewidth=2.0,
    )

    ax.plot(
        ns,
        log2_ns,
        label="Theoretical Growth Guide $\\log_2(n)$",
        color="#2ca02c",
        linestyle="-.",
        marker="s",
        linewidth=2.0,
    )

    # Show constant difference annotation
    diff_500 = e_exacts[-1] - log2_ns[-1]
    ax.annotate(
        f"Gap $\\approx +{diff_500:.2f}$\n($E[L_n] \\approx \\log_2(n) + 0.33$)",
        xy=(ns[-1], (e_exacts[-1] + log2_ns[-1]) / 2),
        xytext=(ns[-2] - 30, (e_exacts[-1] + log2_ns[-1]) / 2 - 1.0),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.5),
        bbox=dict(boxstyle="round,pad=0.3", fc="#fdfdfd", ec="#999999"),
        fontweight="bold",
    )

    ax.set_title("Expected Longest Run $E[L_n]$ Grows as $\\log_2(n)$")
    ax.set_xlabel("Number of Flips ($n$)")
    ax.set_ylabel("Expected Longest Run ($E[L_n]$)")
    ax.set_xticks(ns)
    ax.set_xlim(min(ns) - 15, max(ns) + 25)
    ax.grid(True)
    ax.legend(loc="lower right", framealpha=0.95)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def generate_all_plots(
    exact_table: list[dict[str, Any]],
    sim_table: list[dict[str, Any]],
    dist_table: list[dict[str, Any]],
    expected_table: list[dict[str, Any]],
    output_dir: Union[str, Path],
    selected_k: Sequence[int] = (5, 6, 7, 8, 10),
    dpi: int = 200,
) -> None:
    """Generate and save all 4 required visualization charts.

    Parameters
    ----------
    exact_table : list[dict]
        Exact probability table records.
    sim_table : list[dict]
        Simulated probability comparison records.
    dist_table : list[dict]
        Distribution PMF records.
    expected_table : list[dict]
        Expected longest run records.
    output_dir : str | Path
        Directory where PNG charts will be saved.
    selected_k : Sequence[int]
        Thresholds k for p_run_vs_n.png.
    dpi : int
        Resolution for saved PNGs.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_p_run_vs_n(
        exact_table=exact_table,
        output_path=out_dir / "p_run_vs_n.png",
        selected_k=selected_k,
        dpi=dpi,
    )

    plot_exact_vs_sim(
        sim_table=sim_table,
        output_path=out_dir / "exact_vs_sim.png",
        dpi=dpi,
    )

    plot_longest_run_hist_n100(
        dist_table=dist_table,
        output_path=out_dir / "longest_run_hist_n100.png",
        target_n=100,
        dpi=dpi,
    )

    plot_expected_longest_run(
        expected_table=expected_table,
        output_path=out_dir / "expected_longest_run.png",
        dpi=dpi,
    )
