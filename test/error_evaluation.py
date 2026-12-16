#!/usr/bin/env python
"""
Evaluates the error based on the number of shots executed. This data can be used to obtain plots as in plot/plot_errors.py.
"""
from __future__ import annotations

import csv
import os
import pickle
import subprocess
import sys
import time

import numpy as np

import pennylane as qml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
BIN = os.path.join(ROOT, "build", "error_kernels")
SHOT_SEED_BASE = 1000  # per-(pair,S) shot device seed base


N = 20
N_PAIRS = 10
N_WITHIN = int(round(0.95 * N_PAIRS))  # 95% of all pairs should be within error
OUT = os.path.join(HERE, "data", f"pairs{N_PAIRS}_n{N}")
PAIRS_CSV = os.path.join(OUT, f"pairs_n{N}_p{N_PAIRS}.csv")

# Epsilon range (will be used to check if error is below this epsilon for all pairs)
EPS_FINE = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001,
            5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5]

# S grid parameters.
S_MIN = 100
S_FINE_MAX = 5000
S_FINE_STEP = 100
S_COARSE_RATIO = 1.5
S_MAX = 10**11  # evaluate until this shot number

N_REPEATS = 2 


def build_s_grid() -> list[int]:
    """builds a finer grid for low numbers of shots, and a coarser grid for high numbers"""
    grid: set[int] = set()
    for S in range(S_MIN, S_FINE_MAX + 1, S_FINE_STEP):
        grid.add(S)
    S = S_FINE_MAX

    while True:
        S = int(round(S * S_COARSE_RATIO))
        if S > S_MAX:
            break
        grid.add(S)
    grid.add(S_MAX)

    print("Grid: ", grid)
    return sorted(grid)


def run_cpp_fast_grid(pairs_csv: str, out_csv: str,
                      s_grid: list[int]) -> dict[int, dict[int, float]]:
    """Start runner and evaluates it output."""
    subprocess.run([BIN, pairs_csv, out_csv] + [str(S) for S in s_grid],
                   check=True)
    res: dict[int, dict[int, float]] = {}
    with open(out_csv) as f:
        for row in csv.DictReader(f):
            res.setdefault(int(row["pair_id"]), {})[int(row["S"])] = \
                float(row["k_hat"])
    return res


def s_needed(est: dict[int, dict[int, float]], eps: float, s_grid: list[int],
             pairs, truth) -> tuple[int | None, int]:
    """Smallest S in s_grid with >= N_WITHIN pairs within eps of truth."""
    for S in s_grid:
        n_within = sum(1 for pid, _, _ in pairs
                       if abs(est[pid][S] - truth[pid]) <= eps)
        if n_within >= N_WITHIN:
            return S, n_within
    n_within_max = sum(1 for pid, _, _ in pairs
                       if abs(est[pid][s_grid[-1]] - truth[pid]) <= eps)
    return None, n_within_max


def write_errors(name: str, est: dict[int, dict[int, float]],
                 s_grid: list[int], pairs, truth) -> None:
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "S", "k_hat", "err"])
        for pid, _, _ in pairs:
            for S in s_grid:
                k_hat = est[pid][S]
                w.writerow([pid, S, f"{k_hat:.10f}",
                            f"{abs(k_hat - truth[pid]):.6e}"])

def read_pairs(path: str):
    pairs = []
    with open(path) as f:
        for row in csv.DictReader(f):
            n = int(row["n"])
            x = np.array([float(row[f"x{i}"]) for i in range(n)])
            xp = np.array([float(row[f"xp{i}"]) for i in range(n)])
            pairs.append((int(row["pair_id"]), x, xp))
    return pairs


def gen_pairs(n: int, p: int, min_val: int, max_val: int, rng: np.random.Generator):
    """generate some test vector pairs"""
    X = rng.integers(min_val, max_val + 1, size=(2 * p, n))
    pairs = []
    for k in range(p):
        i, j = 2 * k, 2 * k + 1
        while np.array_equal(X[i], X[j]):
            X[j] = rng.integers(min_val, max_val + 1, size=n)
        pairs.append((k, X[i].astype(float), X[j].astype(float)))
    return pairs


def write_pairs_csv(path: str, n: int,
                    pairs: list[tuple[int, np.ndarray, np.ndarray]]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "n"] + [f"x{i}" for i in range(n)]
                   + [f"xp{i}" for i in range(n)])
        for pid, x, xp in pairs:
            w.writerow([pid, n] + [repr(float(v)) for v in x]
                       + [repr(float(v)) for v in xp])



def make_prob_fn(n: int):
    """pennylane simulation"""
    dev = qml.device("lightning.qubit", wires=n)

    @qml.qnode(dev)
    def circuit(x, xp):
        qml.IQPEmbedding(xp, wires=range(n), n_repeats=N_REPEATS)
        qml.adjoint(qml.IQPEmbedding)(x, wires=range(n), n_repeats=N_REPEATS)
        return qml.probs(wires=range(n))

    return circuit

def main() -> None:
    s_grid = build_s_grid()

    n = N
    pairs = gen_pairs(n, N_PAIRS, 0, 10, np.random.default_rng(1234))

    os.makedirs(OUT, exist_ok=True)
    write_pairs_csv(PAIRS_CSV, N, pairs)
    print(f"generated {N_PAIRS} pairs -> {PAIRS_CSV}")

    # cpp fast
    fast_cache = os.path.join(OUT, "_fast_cache.pkl")

    t0 = time.perf_counter()
    fast = run_cpp_fast_grid(
        PAIRS_CSV, os.path.join(OUT, "cpp_fast_fine_errors_raw.csv"),
        s_grid)
    with open(fast_cache, "wb") as f:
        pickle.dump(fast, f)
    print(f"cpp_fast fine done in {time.perf_counter() - t0:.1f}s")

    # ground truth
    sv_cache = os.path.join(OUT, "_sv_cache.pkl")
    prob_fn = make_prob_fn(n)
    truth: dict[int, float] = {}
    shot: dict[int, dict[int, float]] = {}
    t0 = time.perf_counter()
    for pid, x, xp in pairs:
        probs = np.asarray(prob_fn(x, xp), dtype=np.float64)
        k_true = float(probs[0])
        truth[pid] = k_true
        print(f"  [pair {pid:>2}] k_true={k_true:.6f}  "
                f"shots done in {time.perf_counter() - t0:.1f}s (cumulative)")
    with open(sv_cache, "wb") as f:
        pickle.dump({"truth": truth}, f)


    write_errors("cpp_fast_fine_errors.csv", fast, s_grid, pairs, truth)

    # output summary (shots v epsilon)
    rows = []
    for eps in EPS_FINE:
        method = "cpp_fast"
        est = fast
        S, n_within = s_needed(est, eps, s_grid, pairs, truth)
        rows.append((method, eps, S, n_within))
        print(f"  {method:9s} eps={eps:<6g} -> S_needed="
                f"{str(S) if S else 'n/a':>8s}  ({n_within}/{N_PAIRS} within)")
    with open(os.path.join(OUT, "shots_vs_epsilon_fine.csv"), "w",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "eps", "S_needed", "n_pairs_within"])
        for method, eps, S, n_within in rows:
            w.writerow([method, f"{eps:g}",
                        S if S is not None else "n/a", n_within])


if __name__ == "__main__":
    main()
