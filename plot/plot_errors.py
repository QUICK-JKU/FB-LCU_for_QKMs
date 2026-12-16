#!/usr/bin/env python
"""
Plot of errors using sampling based approach (compared to theoretical lines)
"""
from __future__ import annotations

import csv
import math
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

# constants used
N, N_PAIRS = 20, 200
OUT = os.path.join(HERE, "..", "data", "errors", f"pairs{N_PAIRS}_n{N}")
EPS_FINE = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001,
            5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5]
S_EXT = [2189430, 3284145, 4926218, 7389327, 11083990, 16625985]
S_LOW = list(range(4, 101, 2))

PAPER_WIDTH = 3.4167
PAPER_HEIGHT = 2.0

# theoretical curves for worst case (k=1/2)
ETA, K_UPPER = 0.05, 0.5


def theory_cpp_fast(eps):
    """Classical table-sampled estimator bound"""
    k = min(max(K_UPPER, 0.0), 0.5)
    return (16 * (1 - k) * (k + eps) / eps ** 2
            + 2 ** 3.5 * np.sqrt(k + eps) / (3 * eps)) * math.log(4 / ETA)


def theory_shots(eps):
    """Quantum shot-based based bound"""
    k = min(max(K_UPPER, 0.0), 0.5)
    return (2 * k * (1 - k) / eps ** 2 + 2 / (3 * eps)) * math.log(2 / ETA)


def build_s_grid() -> list[int]:
    grid: set[int] = set()
    for S in range(100, 5001, 100):
        grid.add(S)
    S = 5000
    while True:
        S = int(round(S * 1.5))
        if S > 2189430:
            break
        grid.add(S)
    grid.add(2189430)
    return sorted(grid)


def load_ext_raw(name: str) -> dict[int, dict[int, float]]:
    res: dict[int, dict[int, float]] = {}
    with open(os.path.join(OUT, name)) as f:
        for row in csv.DictReader(f):
            res.setdefault(int(row["pair_id"]), {})[int(row["S"])] = \
                float(row["k_hat"])
    return res


def s_needed(est: dict[int, dict[int, float]], eps: float,
             s_grid: list[int], pids: list[int], truth: dict[int, float],
             n_within: int) -> int | None:
    """Smallest S in s_grid with >= n_within"""
    for S in s_grid:
        cnt = sum(1 for pid in pids
                  if abs(est[pid][S] - truth[pid]) <= eps)
        if cnt >= n_within:
            return S
    return None


if __name__ == "__main__":
    matplotlib.rcParams['text.usetex'] = True
    plt.rcParams['text.latex.preamble'] = r'\usepackage{lmodern}'
    plt.rcParams.update({'text.usetex': True, 'font.size': 9,
                         'font.family': 'lmodern', 'axes.labelsize': 8,
                         'xtick.labelsize': 8, 'ytick.labelsize': 8,
                         'axes.titlesize': 8})

    s_grid = build_s_grid()
    all_pids = list(range(N_PAIRS))

    truth: dict[int, float] = {}
    with open(os.path.join(OUT, "truth.csv")) as f:
        for row in csv.DictReader(f):
            truth[int(row["pair_id"])] = float(row["k_statevector"])

    fast = load_ext_raw("cpp_fast_fine_errors_raw.csv")

    # Merges evaluations for cpp_fast since we executed them in multiple runs
    for pid, d in load_ext_raw("cpp_fast_1e5_errors_raw.csv").items():
        fast.setdefault(pid, {}).update(d)
    for pid, d in load_ext_raw("cpp_fast_lowS_errors_raw.csv").items():
        fast.setdefault(pid, {}).update(d)

    s_grid_fast = ([S for S in S_LOW if S < s_grid[0]]
                   + s_grid
                   + [S for S in S_EXT if S > s_grid[-1]])

    n_within_fast = int(round(0.95 * N_PAIRS))  # 95% confidence

    # Evaluate: Num shots needed
    pts = []
    for eps in EPS_FINE:
        S = s_needed(fast, eps, s_grid_fast, all_pids, truth, n_within_fast)
        if S is not None:
            pts.append((eps, S))
        print(f"  cpp_fast eps={eps:<6g} -> {str(S) if S else 'n/a':>8s}")

    fig, ax = plt.subplots(figsize=(PAPER_WIDTH, PAPER_HEIGHT))
    pts.sort()
    ax.loglog([p[0] for p in pts], [p[1] for p in pts],
              marker="o", color="tab:blue", linewidth=0.8, markersize=1.5,
              label="Samples required for $\\eta=0.05$")
    eps_dense = np.logspace(np.log10(1e-5), np.log10(0.1), 200)
    ax.loglog(eps_dense, theory_cpp_fast(eps_dense), ls="--",
              color="tab:blue", label="Cl. sampling algorithm", linewidth=0.8)
    ax.loglog(eps_dense, theory_shots(eps_dense), ls="--",
              color="tab:red", label="Quantum kernel evaluation", linewidth=0.8)
    ax.set_xlabel("Error target $\\epsilon$")
    ax.set_ylabel("Number of shots")
    ax.grid(True, which="both", alpha=0.3)
    plt.gca().invert_xaxis()
    ax.legend(fontsize=6, loc="upper left")
    fig.tight_layout(pad=0.2)
    name = os.path.join("plot", "out", "shots_vs_epsilon.pdf")
    fig.savefig(name, dpi=150, backend="pgf")