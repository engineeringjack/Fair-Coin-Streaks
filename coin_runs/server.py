"""Web server for the Coin Runs Applied Probability visualizer.

Uses Python standard library only (http.server.ThreadingHTTPServer).

Run it:
    python server.py             # http://localhost:8000
    python server.py --port 9000

Endpoints:
    GET  /                  Serves the interactive frontend UI
    GET  /api/info          Returns server capabilities and default parameters
    POST /api/exact         Input: {"n": 100, "k": 6} -> Exact P(L_n >= k), PMF, E[L_n], windows
    POST /api/flip          Input: {"n": 100, "k": 6} -> Generates a trial sequence with step history and streak markers
    POST /api/simulate      Input: {"n": 100, "k": 6, "trials": 10000} -> Monte Carlo batch simulation
"""

from __future__ import annotations

import argparse
import json
import math
import random
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from exact import (
    exact_expected_longest_run,
    exact_longest_run_pmf,
    exact_p_longest_run_at_least,
    expected_same_face_windows,
)
from simulate import (
    compute_standard_error,
    longest_run,
    simulate_longest_runs,
)

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"
MAX_BODY_BYTES = 128 * 1024


def analyze_sequence_runs(seq: list[int] | str, k: int) -> dict[str, Any]:
    """Analyze a single binary coin sequence and mark all streak intervals.

    0 = 'T' (Tails), 1 = 'H' (Heads).
    Returns flips list, streaks list, longest run, and streak occurrences >= k.
    """
    flips: list[int] = []
    if isinstance(seq, str):
        flips = [1 if c.upper() == "H" else 0 for c in seq if c.upper() in ("H", "T")]
    else:
        for x in seq:
            if isinstance(x, str):
                if x.upper() in ("H", "T"):
                    flips.append(1 if x.upper() == "H" else 0)
            else:
                flips.append(1 if int(x) != 0 else 0)

    n = len(flips)
    if n == 0:
        return {"flips": [], "longest_run": 0, "has_streak_k": False, "runs": []}

    runs = []
    current_val = flips[0]
    current_start = 0

    for i in range(1, n):
        if flips[i] != current_val:
            runs.append({
                "face": "H" if current_val == 1 else "T",
                "val": current_val,
                "start": current_start,
                "end": i - 1,
                "length": i - current_start,
                "is_at_least_k": (i - current_start) >= k,
            })
            current_val = flips[i]
            current_start = i

    runs.append({
        "face": "H" if current_val == 1 else "T",
        "val": current_val,
        "start": current_start,
        "end": n - 1,
        "length": n - current_start,
        "is_at_least_k": (n - current_start) >= k,
    })

    max_len = max(r["length"] for r in runs)
    has_k = any(r["is_at_least_k"] for r in runs)

    return {
        "flips": ["H" if f == 1 else "T" for f in flips],
        "flips_binary": flips,
        "n": n,
        "k": k,
        "longest_run": max_len,
        "has_streak_k": has_k,
        "runs": runs,
        "qualifying_runs_count": sum(1 for r in runs if r["is_at_least_k"]),
    }


class Handler(SimpleHTTPRequestHandler):
    """Custom HTTP handler serving the visualizer frontend and JSON APIs."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

    def end_headers(self) -> None:
        # Prevent caching during development and interactive exploration
        self.send_header("Cache-Control", "no-store, must-revalidate")
        super().end_headers()

    def send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/api/info":
            self.send_json(200, {
                "name": "Coin Flip Runs Applied Probability Visualizer",
                "course": "CS394R Applied Probability",
                "default_n": 100,
                "default_k": 6,
                "max_n": 2000,
                "max_k": 50,
                "max_trials": 200_000,
            })
        else:
            super().do_GET()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY_BYTES:
            self.send_json(413, {"error": "Request payload exceeds size limit."})
            return

        try:
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("JSON request body must be an object.")
        except json.JSONDecodeError:
            self.send_json(400, {"error": "Invalid JSON format in request body."})
            return
        except ValueError as err:
            self.send_json(400, {"error": str(err)})
            return

        path = self.path.rstrip("/")
        if path == "/api/exact":
            self.handle_exact(body)
        elif path == "/api/flip":
            self.handle_flip(body)
        elif path == "/api/simulate":
            self.handle_simulate(body)
        else:
            self.send_json(404, {"error": f"Endpoint '{self.path}' not found."})

    def handle_exact(self, body: dict) -> None:
        """Compute exact probability metrics for given n and k."""
        try:
            n = int(body.get("n", 100))
            k = int(body.get("k", 6))
            if n < 1 or n > 2000:
                raise ValueError("n must be between 1 and 2,000.")
            if k < 1 or k > n + 1:
                raise ValueError("k must be between 1 and n + 1.")
        except (ValueError, TypeError) as err:
            self.send_json(400, {"error": str(err)})
            return

        p_frac = exact_p_longest_run_at_least(n, k)
        e_frac = exact_expected_longest_run(n)
        exp_w_frac = expected_same_face_windows(n, k)
        pmf_frac = exact_longest_run_pmf(n)

        # Truncate PMF to non-trivial entries for responsiveness
        pmf_floats = {}
        for length, frac in pmf_frac.items():
            val = float(frac)
            if val > 1e-6 or length <= k + 5:
                pmf_floats[str(length)] = val

        self.send_json(200, {
            "n": n,
            "k": k,
            "p_exact": float(p_frac),
            "p_exact_percent": f"{float(p_frac) * 100.0:.2f}%",
            "p_exact_fraction": f"{p_frac.numerator}/{p_frac.denominator}" if p_frac.denominator < 10**18 else "exact fraction available",
            "expected_longest_run": float(e_frac),
            "log2_n": math.log2(n),
            "log2_offset": float(e_frac) - math.log2(n),
            "expected_windows": float(exp_w_frac),
            "pmf": pmf_floats,
        })

    def handle_flip(self, body: dict) -> None:
        """Generate a random coin flip sequence (or analyze custom sequence) and record streak structure."""
        try:
            k = int(body.get("k", 6))
            raw_seq = body.get("sequence")
            if raw_seq and isinstance(raw_seq, str) and any(c in "HhTt" for c in raw_seq):
                clean = [c.upper() for c in raw_seq if c.upper() in ("H", "T")]
                if clean:
                    n = len(clean)
                    analysis = analyze_sequence_runs(clean, k)
                    p_exact = float(exact_p_longest_run_at_least(n, k))
                    self.send_json(200, {
                        **analysis,
                        "p_exact": p_exact,
                        "p_exact_percent": f"{p_exact * 100.0:.2f}%",
                    })
                    return

            n = int(body.get("n", 100))
            seed = body.get("seed")
            if n < 1 or n > 1000:
                raise ValueError("n must be between 1 and 1,000 for animated flip display.")
            if k < 1 or k > n:
                raise ValueError("k must be between 1 and n.")
        except (ValueError, TypeError) as err:
            self.send_json(400, {"error": str(err)})
            return

        rng = np.random.default_rng(int(seed) if seed is not None else None)
        flips = rng.integers(0, 2, size=n, dtype=np.int8).tolist()
        analysis = analyze_sequence_runs(flips, k)

        # Include exact probability for reference
        p_exact = float(exact_p_longest_run_at_least(n, k))

        self.send_json(200, {
            **analysis,
            "p_exact": p_exact,
            "p_exact_percent": f"{p_exact * 100.0:.2f}%",
        })

    def handle_simulate(self, body: dict) -> None:
        """Run fast batch Monte Carlo simulation."""
        try:
            n = int(body.get("n", 100))
            k = int(body.get("k", 6))
            trials = int(body.get("trials", 10_000))
            seed = body.get("seed")

            if n < 1 or n > 1000:
                raise ValueError("n must be between 1 and 1,000.")
            if k < 1 or k > n:
                raise ValueError("k must be between 1 and n.")
            if trials < 100 or trials > 200_000:
                raise ValueError("trials must be between 100 and 200,000.")
        except (ValueError, TypeError) as err:
            self.send_json(400, {"error": str(err)})
            return

        rng = np.random.default_rng(int(seed) if seed is not None else None)
        runs_array = simulate_longest_runs(n=n, num_trials=trials, rng=rng)

        p_exact = float(exact_p_longest_run_at_least(n, k))
        count_at_least_k = int(np.count_nonzero(runs_array >= k))
        p_sim = count_at_least_k / trials
        std_err = compute_standard_error(p_exact, trials)
        abs_err = abs(p_sim - p_exact)
        e_exact = float(exact_expected_longest_run(n))
        e_sim = float(np.mean(runs_array))

        # Histogram of longest run counts
        counts = np.bincount(runs_array, minlength=n + 1)
        sim_histogram = {}
        for length in range(1, min(n + 1, 35)):
            if counts[length] > 0 or length <= k + 3:
                sim_histogram[str(length)] = float(counts[length]) / trials

        self.send_json(200, {
            "n": n,
            "k": k,
            "trials": trials,
            "count_at_least_k": count_at_least_k,
            "p_sim": p_sim,
            "p_sim_percent": f"{p_sim * 100.0:.2f}%",
            "p_exact": p_exact,
            "p_exact_percent": f"{p_exact * 100.0:.2f}%",
            "std_error": std_err,
            "abs_error": abs_err,
            "within_3_se": abs_err <= (3.0 * std_err + 1e-12),
            "e_sim": e_sim,
            "e_exact": e_exact,
            "log2_n": math.log2(n),
            "histogram": sim_histogram,
        })


def main() -> None:
    parser = argparse.ArgumentParser(description="Coin flip runs interactive web visualizer")
    parser.add_argument("--port", type=int, default=8000, help="Port to serve on (default: 8000)")
    args = parser.parse_args()

    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError:
        raise SystemExit(
            f"Port {args.port} is already in use. Try: python server.py --port {args.port + 1}"
        )

    print("=" * 65)
    print(f"Coin Flip Runs Visualizer running at http://localhost:{args.port}")
    print("Press Ctrl+C to stop.")
    print("=" * 65)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")


if __name__ == "__main__":
    main()
