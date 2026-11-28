# Coin Flip Runs: How Likely Are Long Streaks in Fair Flips?

**Course:** CS394R Applied Probability  
**Topic:** Discrete Probability, Dynamic Programming Counting, Linearity of Expectation, Monte Carlo Simulation  

---

## 1. Executive Summary & The Question

A common intuition suggests that seeing a long run of identical outcomes—such as six heads or six tails in a row—is a rare and unexpected event in random sequences. In long sequences of independent fair coin flips, such runs are actually probable. This project quantifies this behavior rigorously through exact combinatorial counting and Monte Carlo simulation.

This project answers the core question:
> **For a sequence of $n$ independent fair coin flips ($p = 0.5$), what is the probability that it contains a run of at least $k$ identical consecutive faces?**

### The Headline Result
In **$n = 100$ flips of a fair coin**:
- The probability of observing a run of **at least 6 consecutive identical faces is approximately 80.68%**.
- The probability of observing a run of **at least 5 in a row is 97.17%**.
- The expected longest run is **$E[L_{100}] \approx 6.98$**.

Long runs are an expected mathematical feature of independent fair trials, growing logarithmically as $\approx \log_2(n) + 0.33$.

---

## 2. Interactive Web Simulator & Visualizer

**Live Demo:** [https://engineeringjack.github.io/Fair-Coin-Streaks/](https://engineeringjack.github.io/Fair-Coin-Streaks/)

Following the visual style and architecture of the CS404 visualizer, this project includes a zero-dependency web simulator and probability visualizer. It can run **statically on GitHub Pages** (powered by client-side arbitrary-precision `BigInt` DP counting) or served locally by Python's standard library (`http.server`):

```bash
# Launch the web simulator locally
python server.py
# Or specify a custom port:
python server.py --port 9000
```

Then open **http://localhost:8000** (or the [GitHub Pages live link](https://engineeringjack.github.io/Fair-Coin-Streaks/)) in your browser.

### Features:
1. **Interactive Replay & Playback Controls:**
   - Step-by-step playback with configurable speed controls (1 to 100 flips/s), timeline scrubber, and pause/resume.
   - Keyboard controls: Space (Play/Pause), Left/Right Arrows (Step), 'R' (Reset).
   - Dynamic highlighting of all runs reaching or exceeding threshold $k$.
2. **Exact Distribution with Live Simulated Overlay:**
   - Displays exact PMF $P(L_n = j)$ computed via dynamic programming alongside the live empirical distribution from Monte Carlo simulation in real time.
3. **Monte Carlo Convergence & Error Bounds:**
   - 10,000 simulated trials evaluating empirical convergence within theoretical $3\text{SE}$ Central Limit Theorem confidence bounds.
4. **Sequence Inspector:**
   - Enter custom flip sequences or adjust $n$ and $k$ via presets (`100 flips, k=6`, `100 flips, k=5`, `50 flips, k=5`, `20 flips, k=4`, `500 flips, k=8`).

---

## 3. Quick Start & CLI Reproduction

To reproduce all tables, statistics, and charts from scratch using the default parameters ($n \in \{10, 20, 50, 100, 200, 500\}$, $k \in \{2, \dots, 12\}$, $N = 100,000$ trials, seed = $394$):

```bash
# Run the complete pipeline end-to-end (generates all CSVs, PNGs, and summary.md)
python run_all.py
```

### Running the Unit Test Suite

```bash
# Run all unit tests with pytest
pytest -v
```

All exact and simulated outputs are saved to the `output/` directory.

---

## 3. Command-Line Options

`run_all.py` supports configurable parameters via standard CLI arguments:

```bash
# Custom parameters example
python run_all.py --n 10 50 100 200 --k 4 5 6 7 8 --trials 50000 --seed 42 --output-dir my_output
```

| Argument | Flag | Default | Description |
|---|---|---|---|
| `--n` | | `10 20 50 100 200 500` | Sequence lengths to evaluate |
| `--k` | | `2 3 4 5 6 7 8 9 10 11 12` | Run length thresholds |
| `--trials` | `-N` | `100000` | Monte Carlo simulations per $n$ |
| `--seed` | `-S` | `394` | PRNG seed for `numpy.random.default_rng` |
| `--output-dir` | `-o` | `output` | Destination directory for generated files |

---

## 4. File Structure

| File | What it does |
|---|---|
| `server.py` | Python standard library web server (`http.server`) serving the frontend and JSON APIs (`/api/exact`, `/api/flip`, `/api/simulate`). |
| `frontend/index.html` | Semantic markup for the visualizer, transport controls, stats cards, and multi-lane charts. |
| `frontend/style.css` | CS404-styled light/dark responsive theme, lane layouts, and color tokens. |
| `frontend/app.js` | Client-side visualizer managing playback, live distribution overlay, and canvas rendering. |
| `exact.py` | Exact combinatorial counting via Dynamic Programming, exact tail probabilities $P(L_n \ge k)$ using arbitrary-precision integers/fractions, exact PMF $P(L_n = k)$, exact expectation $E[L_n]$, and expected same-face windows via linearity of expectation. |
| `simulate.py` | Vectorized Monte Carlo sequence generation, linear-time longest run tracking, empirical probabilities $\hat{p}$, PMF calculation, and theoretical standard error computations. |
| `analysis.py` | Assembles comparisons, computes errors and $3\sigma$ confidence flags, formats datasets, and generates `summary.md`. |
| `plots.py` | Produces four high-resolution (200 DPI) publication-quality matplotlib charts without seaborn dependencies. |
| `run_all.py` | Main CLI orchestration entry point. Runs exact counts, Monte Carlo simulations, writes CSVs, and produces charts. |
| `tests/test_exact.py` | Pytest suite validating hand-checkable values, exhaustive brute-force cross-check for all $n \in [1, 16]$ and $k \in [1, n]$, PMF normalization, and expectation identities. |
| `tests/test_simulate.py` | Pytest suite testing the scalar longest-run function, vectorized equivalence, simulation convergence ($\ge 95\%$ within $3\text{SE}$), and deterministic reproducibility. |
| `README.md` | Complete project documentation, mathematical explanations, and reproduction instructions. |

---

## 5. Mathematical Methodology

### 5.1 Exact Counting by Dynamic Programming
For a sequence of length $n$, the total number of equally likely sequences is $2^n$.

To find the number of sequences $f(n, k)$ with **no run of length $\ge k$**, let $dp[i][r]$ be the number of valid sequences of length $i$ whose terminal streak has length exactly $r$, where $1 \le r \le k - 1$:

1. **Base Case ($i = 1$):**
   $$dp[1][1] = 2 \quad (\text{"H"} \text{ and } \text{"T"})$$
2. **Switch Face (terminal run resets to 1):**
   $$dp[i+1][1] = \sum_{r=1}^{k-1} dp[i][r]$$
3. **Extend Run (terminal run increments $r \to r + 1$):**
   $$dp[i+1][r+1] = dp[i][r] \quad \text{for } r + 1 \le k - 1$$

At length $n$, the total number of sequences containing no streak of size $k$ or longer is:
$$f(n, k) = \sum_{r=1}^{k-1} dp[n][r]$$

The exact probability of the event $\{L_n \ge k\}$ is therefore:
$$P(L_n \ge k) = 1 - \frac{f(n, k)}{2^n}$$

### 5.2 Exact Distribution (PMF) and Expectation
- **Probability Mass Function:**
  $$P(L_n = k) = P(L_n \ge k) - P(L_n \ge k + 1)$$
- **Expected Longest Run (Tail-Sum Formula):**
  $$E[L_n] = \sum_{k=1}^n P(L_n \ge k)$$

### 5.3 Expected Same-Face Windows (Linearity of Expectation)
A sequence of length $n$ contains $n - k + 1$ overlapping windows of size $k$.
For each window $w$, the probability of consisting entirely of heads or entirely of tails is:
$$P(W_w) = 2 \times \left(\frac{1}{2}\right)^k = \left(\frac{1}{2}\right)^{k-1}$$

By **Linearity of Expectation**, which holds even when overlapping windows are heavily dependent:
$$E[\text{Windows}] = \sum_{w=1}^{n-k+1} E[I_w] = \frac{n - k + 1}{2^{k-1}}$$
*(Note: This counts every same-face window, not maximal runs; a run of length 7 contains two length-6 windows).*

### 5.4 Theoretical Longest Run Growth Guide
The expected longest run length grows asymptotically as:
$$E[L_n] \approx \log_2(n)$$
Our empirical data demonstrates that $E[L_n] \approx \log_2(n) + 0.33$ across sequence lengths from $n=10$ to $n=500$.

### 5.5 Monte Carlo Statistical Validation
For $N = 100,000$ independent trials, the standard error of the empirical estimate $\hat{p}$ using the exact probability $p$ is:
$$\text{SE} = \sqrt{\frac{p(1 - p)}{N}}$$
By the Central Limit Theorem, approximately $99.73\%$ of empirical estimates fall within 3 standard errors ($|\hat{p} - p| \le 3\text{SE}$).

---

## 6. Generated Output Files

All outputs are saved directly into the `output/` directory:

### Datasets (CSV)
1. **`exact_probabilities.csv`**: Columns `n, k, p_exact`. Full-precision exact probabilities.
2. **`simulated_probabilities.csv`**: Columns `n, k, p_sim, std_error, p_exact, abs_error, within_3_se`. Monte Carlo estimates and $3\sigma$ verification flags.
3. **`longest_run_distribution.csv`**: Columns `n, length, p_exact, p_sim`. Exact and empirical PMF for each $n$.
4. **`expected_longest_run.csv`**: Columns `n, e_exact, e_sim, log2_n`. Exact expectation vs simulation and $\log_2(n)$.
5. **`expected_windows.csv`**: Columns `n, k, expected_windows`. Expected overlapping length-$k$ monochromatic windows.

### Visualizations (PNG, 200 DPI)
1. **`p_run_vs_n.png`**: Probability of a run of at least $k$ vs sequence length $n$ across $k \in \{5, 6, 7, 8, 10\}$.
2. **`exact_vs_sim.png`**: Scatter plot of simulated frequencies versus exact theoretical values against the $y = x$ reference line.
3. **`longest_run_hist_n100.png`**: Distribution of $L_{100}$ showing exact PMF bars overlaid with simulated frequencies.
4. **`expected_longest_run.png`**: Expected longest run $E[L_n]$ versus $n$, comparing exact and simulated values with $\log_2(n)$.

| Probability of Run $\ge k$ vs. Sequence Length $n$ | Monte Carlo vs. Exact Theoretical Probability |
| :---: | :---: |
| ![Run Probability vs n](output/p_run_vs_n.png) | ![Exact vs Simulated](output/exact_vs_sim.png) |

| Exact PMF & Empirical Histogram ($n = 100$) | Expected Longest Run $E[L_n]$ vs. $\log_2(n)$ |
| :---: | :---: |
| ![Longest Run Distribution n=100](output/longest_run_hist_n100.png) | ![Expected Longest Run](output/expected_longest_run.png) |

### Summary Report (Markdown)
- **`summary.md`**: Executive summary table of headline numbers generated directly from code calculations.
