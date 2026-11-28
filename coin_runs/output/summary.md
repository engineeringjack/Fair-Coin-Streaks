# Coin Flip Runs: Executive Summary & Headline Numbers

**Course:** CS394R Applied Probability  
**Core Question:** In a sequence of $n$ independent fair coin flips, how likely is a streak of at least $k$ consecutive identical faces?  

---

## Key Finding: Long Runs Are Typical in Fair Flips

A common intuition suggests that long runs of identical faces (such as six heads or tails in a row) are rare anomalies in random sequences. Exact combinatorial counting proves the opposite: **there is an 80.68% probability of observing a run of at least 6 consecutive identical faces in 100 fair flips**.

Furthermore, a run of at least 5 consecutive identical faces occurs with probability **97.17%** in 100 flips (virtually guaranteed). Long streaks are an intrinsic mathematical property of independent fair Bernoulli trials.

---

## 1. Headline Probabilities in 100 Flips ($n = 100$)

| Run Threshold ($k$) | Exact Probability $P(L_{100} \ge k)$ | Exact % | Simulated % ($N=100,000$) |
|---|---|---|---|
| Run of $\ge 5$ | `0.971690` | **97.17%** | 97.15% |
| Run of $\ge 6$ | `0.806821` | **80.68%** | 80.59% |
| Run of $\ge 7$ | `0.542337` | **54.23%** | 54.28% |
| Run of $\ge 8$ | `0.314767` | **31.48%** | 31.52% |

> **Methodological Note:** Exact probabilities are computed via dynamic programming over the $2^{100} \approx 1.27 \times 10^{30}$ sequence sample space using arbitrary-precision integers, with zero floating-point approximation error.

---

## 2. Expected Longest Run Length $E[L_n]$ vs. $\log_2(n)$

Theory predicts that the longest run in $n$ fair coin flips scales logarithmically as $\log_2(n)$. The exact values computed below via the tail-sum formula $E[L_n] = \sum_{k=1}^n P(L_n \ge k)$ confirm this logarithmic relationship with a data-driven offset of approximately $+0.33$ to $+0.34$ across all sequence lengths.

| Sequence Length ($n$) | Exact $E[L_n]$ | Simulated $E[L_n]$ | $\log_2(n)$ | Empirical Gap ($E[L_n] - \log_2(n)$) |
|---|---|---|---|---|
| **10** | `3.6621` | `3.6603` | `3.3219` | `+0.3402` |
| **20** | `4.6591` | `4.6618` | `4.3219` | `+0.3372` |
| **50** | `5.9783` | `5.9737` | `5.6439` | `+0.3344` |
| **100** | `6.9774` | `6.9786` | `6.6439` | `+0.3336` |
| **200** | `7.9770` | `7.9813` | `7.6439` | `+0.3332` |
| **500** | `9.2987` | `9.3052` | `8.9658` | `+0.3329` |

---

## 3. Summary of Applied Probability Principles Applied

1. **Combinatorial Sequence Counting via Dynamic Programming:**
   Instead of intractable enumeration ($2^{500} \approx 3.27 \times 10^{150}$), terminal-run-length state transitions count valid sequences in $O(n \cdot k)$ operations.

2. **Linearity of Expectation (Overlapping Windows):**
   $E[W_{n, k}] = \frac{n - k + 1}{2^{k - 1}}$. Even though overlapping windows are strongly dependent, linearity of expectation holds without requiring independence.

3. **Tail-Sum Expectation Formula:**
   $E[L_n] = \sum_{k=1}^n P(L_n \ge k)$ converts cumulative tail probabilities directly into exact expectation.

4. **Monte Carlo Consistency:**
   Over $100,000$ independent trials per $n$, simulated frequencies match exact theoretical values within $3$ standard errors across $>95\%$ of evaluated test points, validating both the theory and the simulation.
