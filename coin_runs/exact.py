"""Exact counting and probability computations for coin flip runs.

This module implements the exact combinatorial methods described in Section 5
of the project specification for CS394R Applied Probability.

Mathematical Background:
------------------------
For n independent flips of a fair coin (p = 1/2), there are 2^n equally likely
sequences in the sample space Omega = {H, T}^n.

1. Dynamic Programming (Section 5.1):
   Let f(n, k) denote the number of length-n sequences that contain NO run of
   identical faces of length >= k.
   Let dp[i][r] be the number of sequences of length i whose current terminal
   run has length exactly r, restricted to 1 <= r <= k - 1.
   
   - Base Case:
     dp[1][1] = 2 (single flip can end in 'H' or 'T', each of run length 1).
   
   - Transitions (from length i to i + 1):
     * Switch face: dp[i + 1][1] = sum_{r=1}^{k-1} dp[i][r]
     * Extend run:  dp[i + 1][r + 1] = dp[i][r]  for r + 1 <= k - 1
   
   - Terminal count:
     f(n, k) = sum_{r=1}^{k-1} dp[n][r]
   
   - Exact Tail Probability:
     P(L_n >= k) = 1 - f(n, k) / 2^n
     Special cases:
       k <= 1: P(L_n >= k) = 1 for any n >= 1 (any flip gives a run >= 1).
       k > n:  P(L_n >= k) = 0 (a run cannot exceed sequence length).

2. Exact Distribution (PMF):
   Because {L_n >= k} is partitioned into {L_n = k} and {L_n >= k + 1}:
     P(L_n = k) = P(L_n >= k) - P(L_n >= k + 1)
   for 1 <= k <= n.

3. Exact Expectation:
   By the tail-sum formula for non-negative integer-valued random variables:
     E[L_n] = sum_{k=1}^n P(L_n >= k)

4. Expected Same-Face Windows (Section 5.2):
   A sequence of length n contains (n - k + 1) contiguous windows of length k.
   For each window, the probability of having all identical faces is:
     P(all H or all T) = 2 * (1/2)^k = (1/2)^(k - 1)
   By linearity of expectation (which holds regardless of dependency between
   overlapping windows):
     E[W_{n, k}] = (n - k + 1) / 2^(k - 1)   for 1 <= k <= n, and 0 for k > n.
   Note: this counts all length-k windows of uniform face, not distinct maximal runs
   (e.g., a run of length 7 contains two length-6 windows).
"""

from __future__ import annotations

import functools
import itertools
from fractions import Fraction
from typing import Dict, List, Tuple


@functools.lru_cache(maxsize=None)
def count_sequences_no_run(n: int, k: int) -> int:
    """Count length-n binary sequences containing no run of length >= k.

    Uses the dynamic programming formulation defined in Section 5.1 of the spec.
    All arithmetic is performed with exact Python arbitrary-precision integers.

    Parameters
    ----------
    n : int
        Length of the coin flip sequence (n >= 1).
    k : int
        Run length threshold (k >= 1).

    Returns
    -------
    int
        Number of sequences f(n, k) in {H, T}^n with longest run < k.
    """
    if n < 0:
        raise ValueError(f"Sequence length n must be non-negative, got {n}.")
    if n == 0:
        return 1 if k > 0 else 0
    if k <= 1:
        # For n >= 1, any sequence has at least one flip, so longest run >= 1.
        # Thus, zero sequences have no run of length >= 1.
        return 0
    if k > n:
        # A run of length k > n is impossible; all 2^n sequences have max run < k.
        return 1 << n

    # dp[r] represents the number of sequences of current length ending with
    # a run of length r, for 1 <= r <= k - 1.
    # Index 0 is unused for 1-based clarity.
    dp = [0] * k
    dp[1] = 2  # At length 1: "H" (run 1) and "T" (run 1)

    for _ in range(1, n):
        # Switch face: flipping the opposite face resets the terminal run length to 1.
        # This can follow any current run length 1 <= r <= k - 1.
        switch_count = sum(dp)

        # Extend run: flipping the same face increments the run length r -> r + 1,
        # valid only if r + 1 <= k - 1.
        # Slicing creates new list state cleanly:
        # dp[2] becomes old dp[1], dp[3] becomes old dp[2], etc.
        dp[2:] = dp[1:-1]
        dp[1] = switch_count

    return sum(dp)


@functools.lru_cache(maxsize=None)
def exact_p_longest_run_at_least(n: int, k: int) -> Fraction:
    """Compute the exact probability P(L_n >= k) as a rational Fraction.

    P(L_n >= k) = 1 - f(n, k) / 2^n, where f(n, k) is the count of sequences
    with no run of length >= k.

    Parameters
    ----------
    n : int
        Sequence length (n >= 1).
    k : int
        Run length threshold.

    Returns
    -------
    Fraction
        Exact probability in [0, 1].
    """
    if n < 1:
        raise ValueError(f"Sequence length n must be >= 1, got {n}.")
    if k <= 1:
        return Fraction(1, 1)
    if k > n:
        return Fraction(0, 1)

    f_nk = count_sequences_no_run(n, k)
    total_sequences = 1 << n
    return Fraction(total_sequences - f_nk, total_sequences)


def exact_longest_run_pmf(n: int) -> dict[int, Fraction]:
    """Compute the exact probability mass function of L_n for lengths 1..n.

    Uses the telescoping difference identity:
      P(L_n = k) = P(L_n >= k) - P(L_n >= k + 1)
    for k = 1, 2, ..., n. Note that P(L_n >= n + 1) = 0.

    Parameters
    ----------
    n : int
        Sequence length (n >= 1).

    Returns
    -------
    dict[int, Fraction]
        Mapping from run length k (1 <= k <= n) to exact probability P(L_n = k).
    """
    if n < 1:
        raise ValueError(f"Sequence length n must be >= 1, got {n}.")

    # Precompute tail probabilities P(L_n >= k) for k = 1 .. n + 1
    tail_probs = [exact_p_longest_run_at_least(n, k) for k in range(1, n + 2)]

    pmf: dict[int, Fraction] = {}
    for k in range(1, n + 1):
        # P(L_n = k) = P(L_n >= k) - P(L_n >= k + 1)
        pmf[k] = tail_probs[k - 1] - tail_probs[k]

    return pmf


def exact_expected_longest_run(n: int) -> Fraction:
    """Compute the exact expected longest run length E[L_n] as a Fraction.

    Uses the discrete tail-sum formula for non-negative integer random variables:
      E[L_n] = sum_{k=1}^n P(L_n >= k)

    Parameters
    ----------
    n : int
        Sequence length (n >= 1).

    Returns
    -------
    Fraction
        Exact expectation E[L_n].
    """
    if n < 1:
        raise ValueError(f"Sequence length n must be >= 1, got {n}.")

    return sum(exact_p_longest_run_at_least(n, k) for k in range(1, n + 1))


def expected_same_face_windows(n: int, k: int) -> Fraction:
    """Compute expected number of same-face length-k windows in n flips.

    By Linearity of Expectation:
      E[W] = sum_{w=1}^{n - k + 1} E[I_w]
    where I_w is the indicator that window w is monochromatic (all H or all T).
      P(I_w = 1) = 2 * (1/2)^k = (1/2)^(k - 1)
    Therefore:
      E[W] = (n - k + 1) / 2^(k - 1)   if 1 <= k <= n, else 0.

    Note on Interpretation:
    This counts overlapping length-k windows of uniform face, NOT distinct maximal
    runs. For instance, a streak of 7 heads contains (7 - 6 + 1) = 2 windows of
    length 6. Linearity of expectation holds despite strong dependence between
    adjacent overlapping windows.

    Parameters
    ----------
    n : int
        Sequence length (n >= 1).
    k : int
        Window size (k >= 1).

    Returns
    -------
    Fraction
        Exact expected count of same-face windows.
    """
    if n < 1:
        raise ValueError(f"Sequence length n must be >= 1, got {n}.")
    if k < 1 or k > n:
        return Fraction(0, 1)

    num_windows = n - k + 1
    denominator = 1 << (k - 1)
    return Fraction(num_windows, denominator)


def brute_force_count_no_run(n: int, k: int) -> int:
    """Exhaustively enumerate all 2^n sequences to count those with no run >= k.

    Used strictly for validation in unit tests (for small n <= 16).
    Constructs all sequences in {H, T}^n, checks the maximal streak,
    and returns the count with max streak < k.

    Parameters
    ----------
    n : int
        Sequence length (1 <= n <= 16 recommended).
    k : int
        Run length threshold.

    Returns
    -------
    int
        Exhaustive count of sequences with longest run < k.
    """
    if k <= 1:
        return 0
    if k > n:
        return 1 << n

    target_h = "H" * k
    target_t = "T" * k

    count = 0
    for seq_chars in itertools.product("HT", repeat=n):
        seq_str = "".join(seq_chars)
        if target_h not in seq_str and target_t not in seq_str:
            count += 1
    return count
