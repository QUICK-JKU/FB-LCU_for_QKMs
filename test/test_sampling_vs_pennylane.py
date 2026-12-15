"""
Compares sampling-based classical evaluation of IQP embedding kernel
(sampling_simulation.h) to statevector simulation with pennylane.
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys
import tempfile

import numpy as np
import pennylane as qml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
BIN = os.path.join(ROOT, "build", "sampling_simulation_cli")

N_LIST = list(range(2, 9))  # num features
P_PAIRS = 5 # number of test pairs
MIN_VAL, MAX_VAL = 0, 10 # integer features in [0, 10]
DELTA = 1.0 # influences runtime (keep at 1 for integer features)
SEED = 45454545
N_REPEATS = 2
EPS = 0.05 # sampling accuracy parameter (sets number of shots)
ETA = 0.01 # sampling confidence parameter
TOL = 0.15 # precision for comparison (sampling error, not exact)


def gen_pairs(n: int, p: int, rng: np.random.Generator
              ) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """p random (x, xp) pairs of distinct integer vectors in [MIN_VAL, MAX_VAL]."""
    pairs = []
    for k in range(p):
        x = rng.integers(MIN_VAL, MAX_VAL + 1, size=n).astype(float)
        xp = rng.integers(MIN_VAL, MAX_VAL + 1, size=n).astype(float)
        pairs.append((k, x, xp))
    return pairs


def make_prob_fn(n: int):
    """IQP embedding for x' followed by embedding for x (inverse)"""
    dev = qml.device("lightning.qubit", wires=n)

    @qml.qnode(dev)
    def circuit(x, xp):
        qml.IQPEmbedding(xp, wires=range(n), n_repeats=N_REPEATS)
        qml.adjoint(qml.IQPEmbedding)(x, wires=range(n), n_repeats=N_REPEATS)
        return qml.probs(wires=range(n))

    return circuit


def run_cpp(pairs: list[tuple[int, np.ndarray, np.ndarray]],
            workdir: str) -> dict[tuple[int, int], float]:
    """Runs C++ implementation using (precompiled) binary"""
    pairs_csv = os.path.join(workdir, "pairs.csv")
    out_csv = os.path.join(workdir, "out.csv")

    with open(pairs_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "n"] + [f"x{i}" for i in range(pairs[0][1].size)]
                   + [f"xp{i}" for i in range(pairs[0][1].size)])
        for pid, x, xp in pairs:
            w.writerow([pid, x.size] + [repr(float(v)) for v in x]
                       + [repr(float(v)) for v in xp])

    subprocess.run([BIN, pairs_csv, out_csv, repr(DELTA), repr(EPS),
                    repr(ETA), str(SEED)], check=True)

    result = {}
    with open(out_csv) as f:
        for row in csv.DictReader(f):
            result[(int(row["n"]), int(row["pair_id"]))] = float(row["k_simulated"])
    return result

if __name__ == "__main__":
    rng = np.random.default_rng(SEED)

    # Generate all pairs up front (one C++ subprocess run for all n).
    all_pairs: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for n in N_LIST:
        for pid, x, xp in gen_pairs(n, P_PAIRS, rng):
            all_pairs.append((n, pid, x, xp))

    with tempfile.TemporaryDirectory() as workdir:
        # The CLI driver infers n from the header, so run it per-n.
        k_sim: dict[tuple[int, int], float] = {}
        for n in N_LIST:
            n_pairs = [(pid, x, xp) for (nn, pid, x, xp) in all_pairs if nn == n]
            k_sim.update(run_cpp(n_pairs, workdir))

    print(f"IQP kernel: PennyLane IQPEmbedding (statevector) vs "
          f"iqp_kernel (sampling_simulation.h)")
    print(f"features [{MIN_VAL},{MAX_VAL}] integers, delta={DELTA}, "
          f"n_repeats={N_REPEATS}, seed={SEED}, eps={EPS}, eta={ETA}, "
          f"tol={TOL:g}")
    print("=" * 78)

    failures = 0
    for n, pid, x, xp in all_pairs:
        # Pennylane sim - extract probability for 0
        prob_fn = make_prob_fn(n)
        probs = np.asarray(prob_fn(x, xp), dtype=np.float64)
        k_pl = float(probs[0])

        # classical implementation (read result from csv)
        k_cpp = k_sim[(n, pid)]

        # evaluation
        err = abs(k_cpp - k_pl)
        status = "PASS" if err < TOL else "FAIL"
        if status == "FAIL":
            failures += 1
        print(f"  n={n:2d}  pair={pid}  k_pl={k_pl:.12f}  "
              f"k_simulated={k_cpp:.12f}  err={err:.2e}  [{status}]")

    print("=" * 78)
    total = len(all_pairs)
    if failures:
        print(f"{failures}/{total} pair(s) FAILED (tol={TOL:g})")
        sys.exit(1)
    else:
        print(f"All {total} pairs PASSED (tol={TOL:g})")