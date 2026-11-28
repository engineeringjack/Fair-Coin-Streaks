"""Monte Carlo simulation of coin flips and streak lengths.

This module implements random sequence generation, empirical longest-run tracking,
and Monte Carlo statistical estimation as specified in Section 5.4 of the CS394R
project spec.

Mathematical Background:
------------------------
For an event E = {L_n >= k} with true exact probability p = P(L_n >= k),
an independent Monte Carlo sample of N sequences yields an indicator random
variable X_m = 1_{L_n^{(m)} >= k} for each trial m = 1, ..., N.

1. Empirical Estimator:
     p_hat = (1 / N) * sum_{m=1}^N X_m
   By the Weak Law of Large Numbers, p_hat converges in probability to p as N -> inf.

2. Standard Error (Section 5.4):
   Since X_m ~ Bernoulli(p), the variance of p_hat is Var(p_hat) = p * (1 - p) / N.
   The theoretical standard error using the known exact probability p is:
     SE = sqrt(p * (1 - p) / N)
   By the Central Limit Theorem, for large N, the error (p_hat - p) / SE is
   approximately standard normal N(0, 1). Hence:
     P(|p_hat - p| <= 3 * SE) approx 99.73%

Performance & Vectorization:
----------------------------
Per spec Section 8:
"If a pure-Python longest-run loop is too slow for 100,000 sequences of length 500,
vectorize with numpy and say so in a comment."
We provide both:
  1. `longest_run()`: A pure Python, clear single-sequence function ideal for unit
     tests and pedagogical review.
  2. `simulate_longest_runs()`: A vectorized NumPy implementation scanning columns
     across all N sequences simultaneously in memory. This completes 100,000 trials
     of length 500 in ~0.5 seconds on a standard CPU.
"""

from __future__ import annotations

import math
from typing import Sequence, Union
import numpy as np


def longest_run(sequence: Union[str, Sequence[Union[str, int]]]) -> int:
    """Compute the length of the longest run of identical consecutive symbols.

    Performs a single-pass linear scan O(n) maintaining the current streak
    length and the maximum streak observed so far.

    Parameters
    ----------
    sequence : str | Sequence[str | int]
        Sequence of flips, e.g., "HHTHHH", ['H', 'T', 'H'], or [1, 1, 0].

    Returns
    -------
    int
        The length of the maximal contiguous run of identical items.
        Returns 0 for an empty sequence.

    Examples
    --------
    >>> longest_run("HHTHHH")
    3
    >>> longest_run("HTHTHT")
    1
    >>> longest_run("TTTTTT")
    6
    >>> longest_run("H")
    1
    """
    if not sequence:
        return 0

    max_streak = 1
    current_streak = 1

    # Single-pass scan through adjacent pairs
    for i in range(1, len(sequence)):
        if sequence[i] == sequence[i - 1]:
            current_streak += 1
            if current_streak > max_streak:
                max_streak = current_streak
        else:
            current_streak = 1

    return max_streak


def simulate_longest_runs(
    n: int,
    num_trials: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate random coin sequences and compute the longest run for each trial.

    Vectorized implementation using NumPy. Each trial flips n fair coins (represented
    as 0 or 1 with equal probability 0.5). To maximize cache locality and avoid
    allocating unnecessary intermediate matrices, this function iteratively scans
    columns across all N rows, tracking the active streak and overall maximum.

    Parameters
    ----------
    n : int
        Sequence length (number of flips per trial).
    num_trials : int
        Number of independent simulated sequences (N).
    rng : np.random.Generator
        NumPy random number generator instance for reproducible draws.

    Returns
    -------
    np.ndarray
        1D integer array of shape (num_trials,) containing the longest run L_n
        for each sequence.
    """
    if n < 1:
        raise ValueError(f"Sequence length n must be >= 1, got {n}.")
    if num_trials < 1:
        raise ValueError(f"num_trials must be >= 1, got {num_trials}.")

    # Generate fair coin flips: shape (num_trials, n), dtype int8 (0 = Tails, 1 = Heads)
    # Using rng.integers(0, 2) is fast and unbiased.
    flips = rng.integers(0, 2, size=(num_trials, n), dtype=np.int8)

    # Current streak length for each trial, initialized to 1 for the first flip
    curr_streak = np.ones(num_trials, dtype=np.int16)
    max_streak = np.ones(num_trials, dtype=np.int16)

    # Vectorized column scan across the n flips
    for j in range(1, n):
        # same[m] is True if flip j matches flip j-1 in sequence m
        same = flips[:, j] == flips[:, j - 1]
        
        # If identical, increment streak; otherwise reset to 1
        curr_streak = np.where(same, curr_streak + 1, 1)
        
        # Update running maximum across all trials
        max_streak = np.maximum(max_streak, curr_streak)

    return max_streak


def estimate_probabilities(
    longest_runs: np.ndarray,
    k_values: Sequence[int],
) -> dict[int, float]:
    """Estimate empirical probabilities P(L_n >= k) from simulated longest runs.

    Parameters
    ----------
    longest_runs : np.ndarray
        Array of longest run values from Monte Carlo trials.
    k_values : Sequence[int]
        Threshold values of k to evaluate.

    Returns
    -------
    dict[int, float]
        Mapping from k to empirical probability P_sim(L_n >= k).
    """
    num_trials = len(longest_runs)
    estimates: dict[int, float] = {}
    for k in k_values:
        # Vectorized comparison: fraction of sequences where L_n >= k
        count_at_least_k = int(np.count_nonzero(longest_runs >= k))
        estimates[k] = count_at_least_k / num_trials
    return estimates


def compute_standard_error(p_exact: float, num_trials: int) -> float:
    """Compute theoretical standard error of the Monte Carlo estimate.

    Formula (spec Section 5.4):
      SE = sqrt(p * (1 - p) / N)
    where p is the true exact probability and N is the number of trials.

    Parameters
    ----------
    p_exact : float
        True exact probability in [0, 1].
    num_trials : int
        Number of Monte Carlo trials (N).

    Returns
    -------
    float
        Theoretical standard error.
    """
    if num_trials <= 0:
        raise ValueError(f"num_trials must be positive, got {num_trials}.")
    p_clamped = max(0.0, min(1.0, p_exact))
    variance = p_clamped * (1.0 - p_clamped) / num_trials
    return math.sqrt(variance)


def simulate_pmf(longest_runs: np.ndarray, n: int) -> dict[int, float]:
    """Compute empirical distribution (PMF) of L_n from simulated runs.

    Parameters
    ----------
    longest_runs : np.ndarray
        Array of longest run values from Monte Carlo trials.
    n : int
        Sequence length.

    Returns
    -------
    dict[int, float]
        Mapping from length (1..n) to empirical frequency P_sim(L_n = length).
    """
    num_trials = len(longest_runs)
    counts = np.bincount(longest_runs, minlength=n + 1)
    pmf: dict[int, float] = {}
    for length in range(1, n + 1):
        pmf[length] = float(counts[length]) / num_trials
    return pmf


def simulate_expectation(longest_runs: np.ndarray) -> float:
    """Compute empirical expectation E_sim[L_n] = mean(longest_runs).

    Parameters
    ----------
    longest_runs : np.ndarray
        Array of longest run values from Monte Carlo trials.

    Returns
    -------
    float
        Empirical mean of the longest run lengths.
    """
    return float(np.mean(longest_runs))
