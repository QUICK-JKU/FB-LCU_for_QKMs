#!/usr/bin/env python
"""
Plot for runtime study.
Gathers data from data/runtime and plots Figure 1B from the publication.
"""

from __future__ import annotations

import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
SAMPLING = os.path.join(HERE,  "..", "data", "runtime", "sampling")
EXACT = os.path.join(HERE, "..", "data", "runtime", "exact")
STATEVECTOR = os.path.join(HERE, "..", "data", "runtime", "statevector")
QPU = os.path.join(HERE, "..", "data", "runtime", "qpu_time_estimate.csv")

PAPER_WIDTH = 3.4167
PAPER_HEIGHT = 3.5

DATAFILTER = "n < 1000"

greens = matplotlib.colormaps["Greens"]
purples = matplotlib.colormaps["Purples"]

# (method, eps or None, label, color, marker)
SERIES = [
    ("qpu_est", 0.1, "QPU time, $\\epsilon=0.1$", purples(0.9), "^", ":"),
    ("qpu_est", 0.01, "QPU time, $\\epsilon=0.01$", purples(0.7), "v", ":"),
    ("qpu_est", 0.001, "QPU time, $\\epsilon=0.001$", purples(0.5), "D", ":"),
    ("statevector", None, "Statevector sim.", "tab:red", "o", "--"),
    ("cpp_exact", None, "Exact cl. algorithm", "tab:blue", "s", "-"),
    ("cpp_fast", 0.1, "Cl. sampling$, \\epsilon=0.1$", greens(0.9), "^", "-"),
    ("cpp_fast", 0.01, "Cl. sampling$, \\epsilon=0.01$", greens(0.7), "v", "-"),
    ("cpp_fast", 0.001, "Cl. sampling$, \\epsilon=0.001$", greens(0.5), "D", "-"),
]

def sampling_only_stats() -> dict:
    """Stats for sampling based kernel eval"""
    out = {}
    for path in sorted(glob.glob(os.path.join(SAMPLING, "fast_n*_e*.csv"))):
        m = re.match(r"fast_n(\d+)_e([\d.]+)\.csv", os.path.basename(path))
        if m is None:
            continue
        n, eps = int(m.group(1)), float(m.group(2))
        df = pd.read_csv(path).query(DATAFILTER)
        t = df["t_cpp_fast_ms"]
        out[(n, eps, "cpp_fast")] = (t.median(), t.std(ddof=1))
    return out


def exact_stats() -> dict:
    """exact (deterministic algorithm)"""
    out = {}
    for path in sorted(glob.glob(os.path.join(EXACT, "kernels_n*_e0.1_exact.csv"))):
        m = re.match(r"kernels_n(\d+)_e0\.1_exact\.csv", os.path.basename(path))
        if m is None:
            continue
        n = int(m.group(1))
        df = pd.read_csv(path).query(DATAFILTER)
        t = df["t_cpp_exact_ms"]
        out[(n, None, "cpp_exact")] = (t.median(), t.std(ddof=1))
    return out


def qpu_stats() -> dict:
    """Evaluated runtimes from QPU"""
    df = pd.read_csv(QPU).query("n <= 100")
    out = {}
    for _, row in df.iterrows():
        n = int(row["n"])
        for eps, col in ((0.1, "T_eps0.1_s"), (0.01, "T_eps0.01_s"),
                         (0.001, "T_eps0.001_s")):
            out[(n, eps, "qpu_est")] = (float(row[col]) * 1000.0, 0.0) # does conversion to ms to get same unit as other estimates
    return out


def statevector_stats() -> dict:
    """Statevector estimates"""
    out = {}
    for path in sorted(glob.glob(os.path.join(STATEVECTOR, "statevector_n*.csv"))):
        m = re.match(r"statevector_n(\d+)\.csv", os.path.basename(path))
        if m is None:
            continue
        n = int(m.group(1))
        df = pd.read_csv(path).query(DATAFILTER)
        if df.empty:
            continue
        t = df["t_statevector_ms"]
        std = t.std(ddof=1) if len(t) > 1 else 0.0
        out[(n, None, "statevector")] = (t.median(), std)

    return out


def plot(stats: dict, yscale: str, out_path: str) -> None:

    fig, ax = plt.subplots(figsize=(PAPER_WIDTH, PAPER_HEIGHT))

    for method, eps, label, color, marker, linestyle in SERIES:
        pts = sorted(k for k in stats if k[1] == eps and k[2] == method)
        if not pts:
            continue

        ns = [k[0] for k in pts]

        medians = [stats[k][0] / 1000.0 for k in pts]  # ms -> s (plot only)

        if method == 'qpu_est':
            ax.plot(ns, medians, marker=marker, markerfacecolor="white", markeredgecolor=color, label=label,
                            linewidth=0.5, markersize=1.5, linestyle=linestyle, color=color, markeredgewidth=0.8)
        else:
            ax.plot(ns, medians, marker=marker, color=color, label=label,
                    linewidth=0.5, markersize=1.5, linestyle=linestyle)
            
        print(f"{label:35s} n={ns[0]}..{ns[-1]} ({len(ns)} points)")
    
    ax.set_yscale(yscale)
    ax.set_xscale(yscale)
    ax.set_xlabel("$n$ (qubits)", labelpad=-8)
    ax.set_ylabel(f"Median time per kernel evaluation (s)")
    ax.grid(True, which="both", alpha=0.3)
    
    
    # reordering
    handles, labels = ax.get_legend_handles_labels()

    new_handles = [handles[3]] + handles[0:3][::-1] + [handles[4]] + handles[5:8][::-1]
    new_labels = [labels[3]] + labels[0:3][::-1] + [labels[4]] + labels[5:8][::-1]

    ax.legend(new_handles, new_labels, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1),
          fancybox=True, shadow=False, ncols=2, columnspacing=0.5, borderpad=0.3)
    fig.tight_layout(pad=0.1)
    plt.subplots_adjust(top=0.81)

    fig.savefig(out_path, dpi=300, format="pdf", backend='pgf')
    fig.savefig(out_path + ".svg", dpi=300, format="svg")
    plt.close(fig)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    # latex fonts setup
    matplotlib.rcParams['text.usetex'] = True
    plt.rcParams['text.latex.preamble']=r'\usepackage{lmodern}'
    params = {'text.usetex' : True,
            'font.size' : 9,
            'font.family' : 'lmodern',
            'axes.labelsize': 9,
            'xtick.labelsize': 9,
            'ytick.labelsize': 9,
            'axes.titlesize' : 9
            }
    plt.rcParams.update(params) 

    stats = qpu_stats()
    stats.update(statevector_stats())
    stats.update(exact_stats())
    stats.update(sampling_only_stats())

    # remove points that are not also evaluated for cpp_fast
    ref_ns = {n for (n, eps, method) in stats
        if method == "cpp_fast" and eps == 0.1}

    for key in [k for k in stats
        if k[0] not in ref_ns]: #k[2] != "qpu_est" and
            del stats[key]

    plot(stats, "log", os.path.join(OUT, "runtimes.pdf"))
