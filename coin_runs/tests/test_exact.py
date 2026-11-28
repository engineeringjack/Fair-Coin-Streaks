"""Unit tests for exact combinatorial calculations and probability formulas.

Covers tests 1, 2, and 3 from Section 9 of the project specification:
  - Hand-checkable exact values (n=2 k=2, n=3 k=2, n=3 k=3, k=1, k > n).
  - Brute-force exhaustive cross-check for all n in 1..16 and k in 1..n.
  - Distribution sanity: exact PMF probabilities are non-negative and sum to 1.
  - Expectation sanity and linearity of expectation for same-face windows.
"""

from __future__ import annotations

from fractions import Fraction
import pytest

from exact import (
    brute_force_count_no_run,
    count_sequences_no_run,
    exact_expected_longest_run,
    exact_longest_run_pmf,
    exact_p_longest_run_at_least,
    expected_same_face_windows,
)


class TestExactProbabilities:
    """Test hand-checkable exact probabilities and boundary conditions."""

    def test_hand_checkable_n2_k2(self) -> None:
        """Hand-checkable value: n = 2, k = 2 gives probability 1/2.
        
        Sample space: {HH, HT, TH, TT}.
        Sequences with streak >= 2: HH, TT (2 out of 4) -> 1/2.
        """
        assert exact_p_longest_run_at_least(n=2, k=2) == Fraction(1, 2)

    def test_hand_checkable_n3_k2(self) -> None:
        """Hand-checkable value: n = 3, k = 2 gives probability 3/4.
        
        Sample space: 8 sequences.
        Only HTH and THT have max streak < 2.
        Sequences with streak >= 2: 8 - 2 = 6 out of 8 -> 3/4.
        """
        assert exact_p_longest_run_at_least(n=3, k=2) == Fraction(3, 4)

    def test_hand_checkable_n3_k3(self) -> None:
        """Hand-checkable value: n = 3, k = 3 gives probability 1/4.
        
        Sequences with streak >= 3: HHH, TTT (2 out of 8) -> 1/4.
        """
        assert exact_p_longest_run_at_least(n=3, k=3) == Fraction(1, 4)

    @pytest.mark.parametrize("n", [1, 2, 5, 10, 50, 100])
    def test_k1_probability_one(self, n: int) -> None:
        """For any n >= 1, the probability of a run of at least 1 is exactly 1."""
        assert exact_p_longest_run_at_least(n=n, k=1) == Fraction(1, 1)

    @pytest.mark.parametrize("n", [1, 2, 5, 10, 20])
    def test_k_greater_than_n_probability_zero(self, n: int) -> None:
        """For any k > n, a run of length k is impossible; probability is 0."""
        assert exact_p_longest_run_at_least(n=n, k=n + 1) == Fraction(0, 1)
        assert exact_p_longest_run_at_least(n=n, k=n + 10) == Fraction(0, 1)


class TestBruteForceCrossCheck:
    """Exhaustive brute force cross-check against all 2^n binary sequences."""

    @pytest.mark.parametrize("n", list(range(1, 17)))
    def test_dp_matches_brute_force_all_k(self, n: int) -> None:
        """For every n from 1 to 16 and every k from 1 to n, enumerate all 2^n sequences,
        compute the longest run directly, and confirm the DP gives exactly the same count.
        """
        for k in range(1, n + 1):
            dp_count = count_sequences_no_run(n, k)
            bf_count = brute_force_count_no_run(n, k)
            assert dp_count == bf_count, (
                f"Mismatch for n={n}, k={k}: DP returned {dp_count}, Brute Force returned {bf_count}"
            )


class TestDistributionSanity:
    """Test distribution properties: PMF sums to 1 and probabilities are non-negative."""

    @pytest.mark.parametrize("n", [1, 2, 3, 5, 10, 20, 50, 100])
    def test_pmf_validity_and_normalization(self, n: int) -> None:
        """For each tested n, P(L_n = k) values are non-negative and sum to 1."""
        pmf = exact_longest_run_pmf(n)
        
        # Keys must be 1 .. n
        assert set(pmf.keys()) == set(range(1, n + 1))

        total_prob = Fraction(0, 1)
        for k, p in pmf.items():
            assert p >= Fraction(0, 1), f"Negative probability at n={n}, k={k}: {p}"
            assert p <= Fraction(1, 1), f"Probability > 1 at n={n}, k={k}: {p}"
            total_prob += p

        assert total_prob == Fraction(1, 1), f"PMF does not sum to 1 for n={n}: {total_prob}"

    @pytest.mark.parametrize("n", [1, 2, 5, 10, 20])
    def test_expectation_matches_pmf_definition(self, n: int) -> None:
        """Verify tail-sum formula matches the definition E[L_n] = sum(k * P(L_n = k))."""
        pmf = exact_longest_run_pmf(n)
        expected_from_pmf = sum(k * p for k, p in pmf.items())
        expected_from_tail_sum = exact_expected_longest_run(n)
        assert expected_from_pmf == expected_from_tail_sum


class TestSameFaceWindows:
    """Test linearity of expectation formula for same-face windows."""

    def test_windows_formula_small_n(self) -> None:
        """For n = 4, k = 2:
        Windows are: (1, 2), (2, 3), (3, 4) -> 4 - 2 + 1 = 3 windows.
        P(same face) = 1/2.
        E[W] = 3 * (1/2) = 3/2 = 1.5.
        """
        assert expected_same_face_windows(4, 2) == Fraction(3, 2)

    def test_windows_k_greater_than_n(self) -> None:
        """When k > n, there are 0 windows; expected count is 0."""
        assert expected_same_face_windows(5, 6) == Fraction(0, 1)
