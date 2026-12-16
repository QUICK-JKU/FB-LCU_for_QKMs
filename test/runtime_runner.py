#!/usr/bin/env python
"""
Start runtime evaluation for exact (deterministic) kernel evaluation and for cpp based kernel evaluation
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)

BIN = os.path.join(ROOT, "build", "runtime_runner") 

EPS_FIRST = 0.1 


def read_cpp(path: str) -> list[dict]:
    """read result from cpp runners (they give csv)"""
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            rows.append(dict(
                pair_id=int(row["pair_id"]), n=int(row["n"]),
                W=int(row["W"]), Wp=int(row["Wp"]), S=int(row["S"]),
                k_cpp_exact=float(row["k_cpp_exact"]),
                t_cpp_exact_ms=float(row["t_cpp_exact_ms"]),
                k_cpp_fast=float(row["k_cpp_fast"]),
                t_cpp_fast_ms=float(row["t_cpp_fast_ms"])))
    return rows

def gen_pairs(n: int, p: int, min_val: int, max_val: int,
              rng: np.random.Generator
              ) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """p random (x, xp) pairs of integer vectors in [min_val, max_val]."""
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

def data_rows(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        return sum(1 for _ in f) - 1  # minus header


def run_cpp_fast(pairs_csv: str, out_csv: str, eps: float, eta: float,
                 threads: int) -> None:
    
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    subprocess.run([BIN, pairs_csv, out_csv, repr(eps), repr(eta), "0"],
                   check=True, env=env)


def run_cpp_exact(pairs_csv: str, out_csv: str, eta: float) -> None:
    subprocess.run([BIN, pairs_csv, out_csv, repr(EPS_FIRST),
                    repr(eta), "1"], check=True)

def run_fast(ns: list[int], eps_list: list[float], pairs: int, eta: float,
             threads: int, out_dir: str) -> list[dict]:
    summary = []
    for eps in eps_list:  # OUTER: one eps through all n before the next eps
        print(f"=== cpp_fast eps={eps:g} ===", flush=True)

        for n in ns:  # INNER
            out_csv = os.path.join(out_dir, f"fast_n{n}_e{eps:g}.csv")
            if data_rows(out_csv) >= pairs:
                print(f"  n={n:<4d}  (skipped, already complete)", flush=True)
            else:
                pairs_csv = os.path.join(out_dir, f"pairs_n{n}.csv")
                run_cpp_fast(pairs_csv, out_csv, eps, eta, threads)

            # aggregate this (eps, n)
            t, W, S = [], [], None
            with open(out_csv) as f:
                for r in csv.DictReader(f):
                    t.append(float(r["t_cpp_fast_ms"]))
                    W.append(int(r["W"]))
                    S = int(r["S"])
            summary.append(dict(
                n=n, method="cpp_fast", eps=f"{eps:g}", S=S,
                n_pairs=len(t),
                mean_ms=float(np.mean(t)), median_ms=float(np.median(t)),
                max_ms=float(np.max(t)), mean_W=float(np.mean(W))))
            
            print(f"  n={n:<4d}  S={S:<9d}  mean {np.mean(t):12.1f} ms   "
                  f"median {np.median(t):12.1f} ms   "
                  f"max {np.max(t):12.1f} ms   mean W={np.mean(W):.1f}",
                  flush=True)
    return summary


def run_exact(ns: list[int], eta: float, out_dir: str) -> list[dict]:
    summary = []
    print(f"=== cpp_exact: n={ns} ===", flush=True)
    for n in ns:
        t0 = time.perf_counter()
        out_csv = os.path.join(out_dir, f"kernels_n{n}_e0.1_exact.csv") #0.1 is here just for naming convention match
        pairs_csv = os.path.join(out_dir, f"pairs_n{n}.csv")
        run_cpp_exact(pairs_csv, out_csv, eta)
        rows = read_cpp(out_csv)
        t_ex = [c["t_cpp_exact_ms"] for c in rows]
        summary.append(dict(
            n=n, method="cpp_exact", eps="", S="", n_pairs=len(t_ex),
            mean_ms=float(np.mean(t_ex)), median_ms=float(np.median(t_ex)),
            max_ms=float(np.max(t_ex)),
            mean_W=float(np.mean([c["W"] for c in rows]))))
        print(f"  [n={n:>3}] cpp_exact mean {np.mean(t_ex)/1000:.1f}s "
              f"(wall {time.perf_counter()-t0:.1f}s)", flush=True)
    return summary

SUMMARY_FIELDS = ["n", "method", "eps", "mean_ms", "median_ms", "max_ms",
                  "mean_W", "S", "n_pairs"]


def write_summary(rows: list[dict], out_dir: str) -> None:
    path = os.path.join(out_dir, "summary.csv")

    #keeps rows in case there are already some in there
    methods = {r["method"] for r in rows}
    kept: list[dict] = []
    if os.path.exists(path):
        with open(path) as f:
            for r in csv.DictReader(f):
                if r.get("method") not in methods:
                    kept.append(r)
    all_rows = kept + rows
    all_rows.sort(key=lambda r: (int(r["n"]), r["method"], r["eps"]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS,
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    print(f"wrote {path}", flush=True)



def main() -> None:
    MODE = "both" # "fast" | "exact" | "both" (exact first, then fast)
    NS = [5, 7, 9]
    EPS = [0.1, 0.01] # eps list for sampler
    PAIRS = 20 # random pairs per n
    MIN_V, MAX_V = 0, 10 # integer feature range
    SEED_ = 154575
    ETA_ = 0.05
    THREADS_ = 20 # OMP_NUM_THREADS 
    OUT_DIR = os.path.join(HERE, "data", "runtime_output") # output dir

    out_dir = OUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    print(f"runtime_runner: mode={MODE}, pairs/n={PAIRS}, "
          f"features int[{MIN_V},{MAX_V}], delta=1, "
          f"seed={SEED_}, threads={THREADS_}, eta={ETA_:g}")
    print(f"n list: {NS}")
    if MODE in ("fast", "both"):
        print(f"eps list (fast, outer): {EPS}")
    print(flush=True)

    # Generate all pairs
    pairs_by_n: dict[int, list] = {}
    for n in NS:
        rng = np.random.default_rng(SEED_ + n)
        pairs = gen_pairs(n, PAIRS, MIN_V, MAX_V, rng)
        pairs_by_n[n] = pairs
        write_pairs_csv(os.path.join(out_dir, f"pairs_n{n}.csv"), n, pairs)

    summary: list[dict] = []

    if MODE in ("exact", "both"):
        summary.extend(run_exact(NS, ETA_, out_dir))

    if MODE in ("fast", "both"):
        summary.extend(run_fast(NS, EPS, PAIRS, ETA_, THREADS_, out_dir))

    write_summary(summary, out_dir)
    print("Done")


if __name__ == "__main__":
    main()