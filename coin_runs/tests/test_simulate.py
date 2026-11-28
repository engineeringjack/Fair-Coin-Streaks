"""Unit tests for Monte Carlo simulation of coin flip runs.

Covers tests 4, 5, and 6 from Section 9 of the project specification:
  - Longest-run function accuracy on specified test sequences.
  - Simulation agreement: >= 95% of (n, k) pairs fall within 3 standard errors.
  - Reproducibility: same seed produces identical outputs across independent runs.
  - Vectorized simulator equivalence with scalar reference implementation.
"""

from __future__ import annotations

import numpy as np
import pytest

from exact import exact_p_longest_run_at_least
from simulate import (
    compute_standard_error,
    estimate_probabilities,
    longest_run,
    simulate_longest_runs,
)


class TestLongestRunFunction:
    """Test the reference scalar longest_run function on known inputs."""

    def test_specified_examples(self) -> None:
        """Verify on the exact sequences mandated in Section 9:
        - HHTHHH -> 3
        - HTHTHT -> 1
        - TTTTTT -> 6
        - Single flip -> 1
        """
        assert longest_run("HHTHHH") == 3
        assert longest_run("HTHTHT") == 1
        assert longest_run("TTTTTT") == 6
        assert longest_run("H") == 1
        assert longest_run("T") == 1

    def test_additional_edge_cases(self) -> None:
        """Verify behavior on empty sequence, repeated single face, and alternating."""
        assert longest_run("") == 0
        assert longest_run("H" * 20) == 20
        assert longest_run("HT" * 10) == 1
        assert longest_run("T" + "H" * 5 + "T") == 5

    def test_vectorized_matches_scalar(self) -> None:
        """Verify that the fast vectorized simulate_longest_runs yields identical
        longest run lengths as iterating longest_run() over every sequence.
        """
        rng = np.random.default_rng(12345)
        n = 50
        num_trials = 500

        # Vectorized call
        vectorized_runs = simulate_longest_runs(n=n, num_trials=num_trials, rng=rng)

        # Re-generate same flips to check scalar function
        rng2 = np.random.default_rng(12345)
        flips = rng2.integers(0, 2, size=(num_trials, n), dtype=np.int8)

        scalar_runs = []
        for i in range(num_trials):
            # Convert 0/1 array to list for scalar function
            seq = flips[i].tolist()
            scalar_runs.append(longest_run(seq))

        assert np.array_equal(vectorized_runs, np.array(scalar_runs))


class TestSimulationAgreement:
    """Test statistical agreement between exact and Monte Carlo estimates."""

    def test_agreement_with_default_seed(self) -> None:
        """With default seed (394) and N = 100,000 trials, at least 95% of
        (n, k) pairs must satisfy |p_sim - p_exact| <= 3 * std_error.
        """
        n_values = [10, 20, 50, 100, 200, 500]
        k_values = list(range(2, 13))
        num_trials = 100_000
        seed = 394

        rng = np.random.default_rng(seed)
        total_pairs = 0
        within_3_se_count = 0

        for n in n_values:
            runs = simulate_longest_runs(n=n, num_trials=num_trials, rng=rng)
            sim_probs = estimate_probabilities(runs, k_values)

            for k in k_values:
                p_exact = float(exact_p_longest_run_at_least(n, k))
                p_sim = sim_probs[k]
                se = compute_standard_error(p_exact, num_trials)
                abs_err = abs(p_sim - p_exact)

                total_pairs += 1
                if abs_err <= 3.0 * se + 1e-12:
                    within_3_se_count += 1

        agreement_pct = (within_3_se_count / total_pairs) * 100.0
        assert agreement_pct >= 95.0, (
            f"Agreement rate {agreement_pct:.2f}% ({within_3_se_count}/{total_pairs}) was below 95% requirement."
        )


class TestReproducibility:
    """Test deterministic reproducibility given identical PRNG seeds."""

    def test_identical_runs_produce_identical_outputs(self) -> None:
        """Verify that the same seed produces bitwise identical simulated outputs
        across independent runs (Section 9 test 6).
        """
        seed = 394
        n = 100
        num_trials = 10_000

        rng1 = np.random.default_rng(seed)
        runs1 = simulate_longest_runs(n=n, num_trials=num_trials, rng=rng1)

        rng2 = np.random.default_rng(seed)
        runs2 = simulate_longest_runs(n=n, num_trials=num_trials, rng=rng2)

        assert np.array_equal(runs1, runs2)
        assert estimate_probabilities(runs1, [5, 6, 7]) == estimate_probabilities(runs2, [5, 6, 7])

    def test_different_seeds_produce_different_draws(self) -> None:
        """Verify that varying the seed changes the simulated trajectory."""
        n = 100
        num_trials = 1_000
        runs_a = simulate_longest_runs(n=n, num_trials=num_trials, rng=np.random.default_rng(101))
        runs_b = simulate_longest_runs(n=n, num_trials=num_trials, rng=np.random.default_rng(202))
        assert not np.array_equal(runs_a, runs_b)
