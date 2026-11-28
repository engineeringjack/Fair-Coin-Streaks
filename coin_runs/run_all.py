"""Entry point for the Coin Runs Applied Probability Project.

CS394R Applied Probability - Project: How Likely Are Long Runs of the Same Face
in Fair Coin Flips?

Usage:
------
    # Run with default parameters (n = [10, 20, 50, 100, 200, 500], k = 2..12, N = 100,000, seed = 394)
    python run_all.py

    # Custom run parameters
    python run_all.py --n 10 50 100 --k 4 5 6 7 8 --trials 50000 --seed 42 --output-dir custom_output

Outputs created in output/:
---------------------------
    - exact_probabilities.csv
    - simulated_probabilities.csv
    - longest_run_distribution.csv
    - expected_longest_run.csv
    - expected_windows.csv
    - p_run_vs_n.png
    - exact_vs_sim.png
    - longest_run_hist_n100.png
    - expected_longest_run.png
    - summary.md
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, List, Sequence
import numpy as np

from analysis import (
    build_exact_probabilities_table,
    build_expected_longest_run_table,
    build_expected_windows_table,
    build_longest_run_distribution_table,
    build_simulated_probabilities_table,
    generate_summary_markdown,
    write_csv,
)
from exact import (
    exact_expected_longest_run,
    exact_p_longest_run_at_least,
)
from plots import generate_all_plots
from simulate import (
    estimate_probabilities,
    simulate_expectation,
    simulate_longest_runs,
    simulate_pmf,
)

# Default configuration parameters (Section 6 of project spec)
DEFAULT_N_VALUES: list[int] = [10, 20, 50, 100, 200, 500]
DEFAULT_K_VALUES: list[int] = list(range(2, 13))  # 2 through 12 inclusive
DEFAULT_TRIALS: int = 100_000
DEFAULT_SEED: int = 394  # NumPy default_rng(394)
DEFAULT_OUTPUT_DIR: str = "output"


def parse_int_list(args_list: Sequence[str]) -> list[int]:
    """Parse integer arguments supporting space or comma separated formats."""
    result: list[int] = []
    for item in args_list:
        parts = str(item).replace(",", " ").split()
        for p in parts:
            if p.strip():
                result.append(int(p.strip()))
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for experiment configuration."""
    parser = argparse.ArgumentParser(
        description="Compute exact and simulated probabilities for coin flip runs."
    )
    parser.add_argument(
        "--n",
        nargs="*",
        default=DEFAULT_N_VALUES,
        help="Sequence lengths n (e.g. --n 10 20 50 100 200 500).",
    )
    parser.add_argument(
        "--k",
        nargs="*",
        default=DEFAULT_K_VALUES,
        help="Run length thresholds k (e.g. --k 2 3 4 5 6 7 8 9 10 11 12).",
    )
    parser.add_argument(
        "--trials",
        "-N",
        type=int,
        default=DEFAULT_TRIALS,
        help="Number of Monte Carlo trials per sequence length n (default: 100,000).",
    )
    parser.add_argument(
        "--seed",
        "-S",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for numpy.random.default_rng (default: 394).",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where CSVs, charts, and summary will be saved (default: output).",
    )
    parsed = parser.parse_args(argv)

    # Normalize list arguments
    if isinstance(parsed.n, list) and len(parsed.n) > 0 and isinstance(parsed.n[0], str):
        parsed.n = parse_int_list(parsed.n)
    if isinstance(parsed.k, list) and len(parsed.k) > 0 and isinstance(parsed.k[0], str):
        parsed.k = parse_int_list(parsed.k)

    return parsed


def run_pipeline(
    n_values: list[int],
    k_values: list[int],
    num_trials: int,
    seed: int,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Execute the complete counting, simulation, analysis, and plotting pipeline.

    Parameters
    ----------
    n_values : list[int]
        Sequence lengths.
    k_values : list[int]
        Streak thresholds.
    num_trials : int
        Monte Carlo iterations per n.
    seed : int
        PRNG seed for numpy.random.default_rng.
    output_dir : str | Path
        Target directory for generated assets.

    Returns
    -------
    dict[str, Any]
        Dictionary of computed summary statistics and tables.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("CS394R Applied Probability: Coin Flip Runs Study")
    print("=" * 70)
    print(f"Sequence lengths n   : {n_values}")
    print(f"Run thresholds k     : {k_values}")
    print(f"Monte Carlo trials N : {num_trials:,} per n")
    print(f"Random seed          : {seed} (numpy.random.default_rng)")
    print(f"Output directory     : {out_path.resolve()}")
    print("-" * 70)

    t_start = time.time()

    # 1. Exact Dynamic Programming Computations
    print("[1/5] Computing exact probabilities via Dynamic Programming...")
    t0 = time.time()
    exact_table = build_exact_probabilities_table(n_values, k_values)
    windows_table = build_expected_windows_table(n_values, k_values)
    t_exact = time.time() - t0
    print(f"      Completed exact combinatorial counts in {t_exact:.2f}s")

    # 2. Monte Carlo Simulation
    print(f"[2/5] Running Monte Carlo simulations (N = {num_trials:,} trials per n)...")
    t0 = time.time()
    rng = np.random.default_rng(seed)

    sim_probabilities: dict[int, dict[int, float]] = {}
    sim_pmfs: dict[int, dict[int, float]] = {}
    sim_expectations: dict[int, float] = {}

    for n in n_values:
        t_n0 = time.time()
        # Draw each sequence once and evaluate all k on it (spec Section 6)
        runs_array = simulate_longest_runs(n=n, num_trials=num_trials, rng=rng)
        
        sim_probabilities[n] = estimate_probabilities(runs_array, k_values)
        sim_pmfs[n] = simulate_pmf(runs_array, n)
        sim_expectations[n] = simulate_expectation(runs_array)
        t_n = time.time() - t_n0
        print(f"      n = {n:3d}: Mean longest run = {sim_expectations[n]:.4f} (took {t_n:.2f}s)")

    t_sim = time.time() - t0
    print(f"      Completed all Monte Carlo simulations in {t_sim:.2f}s")

    # 3. Build Analysis Tables
    print("[3/5] Compiling analysis datasets and checking statistical bounds...")
    sim_table = build_simulated_probabilities_table(
        n_values=n_values,
        k_values=k_values,
        sim_probabilities=sim_probabilities,
        num_trials=num_trials,
    )
    dist_table = build_longest_run_distribution_table(n_values, sim_pmfs)
    expected_table = build_expected_longest_run_table(n_values, sim_expectations)

    # Statistical verification check (spec Section 9, test 5)
    total_pairs = len(sim_table)
    within_3se_count = sum(1 for r in sim_table if r["within_3_se"] == "true")
    agreement_rate = (within_3se_count / total_pairs) * 100.0
    print(f"      Statistical agreement: {within_3se_count}/{total_pairs} ({agreement_rate:.1f}%) within 3 std errors (target: >= 95%)")

    # 4. Write CSV Datasets
    print("[4/5] Writing required CSV files...")
    write_csv(
        rows=exact_table,
        fieldnames=["n", "k", "p_exact"],
        output_path=out_path / "exact_probabilities.csv",
    )
    write_csv(
        rows=sim_table,
        fieldnames=["n", "k", "p_sim", "std_error", "p_exact", "abs_error", "within_3_se"],
        output_path=out_path / "simulated_probabilities.csv",
    )
    write_csv(
        rows=dist_table,
        fieldnames=["n", "length", "p_exact", "p_sim"],
        output_path=out_path / "longest_run_distribution.csv",
    )
    write_csv(
        rows=expected_table,
        fieldnames=["n", "e_exact", "e_sim", "log2_n"],
        output_path=out_path / "expected_longest_run.csv",
    )
    write_csv(
        rows=windows_table,
        fieldnames=["n", "k", "expected_windows"],
        output_path=out_path / "expected_windows.csv",
    )
    print("      Successfully written all 5 CSV files to output directory.")

    # 5. Generate Charts and Summary Report
    print("[5/5] Generating publication-quality charts and summary.md...")
    generate_all_plots(
        exact_table=exact_table,
        sim_table=sim_table,
        dist_table=dist_table,
        expected_table=expected_table,
        output_dir=out_path,
        dpi=200,
    )
    generate_summary_markdown(
        n_values=n_values,
        sim_probabilities=sim_probabilities,
        sim_expectations=sim_expectations,
        output_path=out_path / "summary.md",
    )
    print("      Successfully generated PNG charts and summary.md.")

    t_total = time.time() - t_start
    print("-" * 70)
    print(f"All tasks completed successfully in {t_total:.2f}s!")
    print("=" * 70)

    # Print headline numbers for immediate feedback
    if 100 in n_values:
        print("\n--- Headline Numbers for n = 100 Flips ---")
        for k in [5, 6, 7, 8]:
            p_ex = float(exact_p_longest_run_at_least(100, k))
            p_sm = sim_probabilities.get(100, {}).get(k, 0.0)
            print(f"  P(L_100 >= {k}): Exact = {p_ex*100:6.2f}%, Simulated = {p_sm*100:6.2f}%")
        e_ex = float(exact_expected_longest_run(100))
        print(f"  Expected longest run E[L_100] = {e_ex:.4f} (log2(100) = {np.log2(100):.4f})")
    print("-" * 70)

    return {
        "exact_table": exact_table,
        "sim_table": sim_table,
        "dist_table": dist_table,
        "expected_table": expected_table,
        "windows_table": windows_table,
        "agreement_rate": agreement_rate,
    }


def main() -> None:
    """CLI execution wrapper."""
    args = parse_args(sys.argv[1:])
    run_pipeline(
        n_values=args.n,
        k_values=args.k,
        num_trials=args.trials,
        seed=args.seed,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
