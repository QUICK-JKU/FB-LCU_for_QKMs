"""
Dataset kernel evaluation

For a dataset module (see datasets/ for the interface contract) it...
  1. draws M random (x, x') pairs by calling ``get_sample()``
  2. runs the C++ cpp_fast
  3. computes the statevector ground truth 
  4. runs a shot-based QC simulation with the same number of shots shots
  5. writes a three-way per-pair comparison 
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import multiprocessing as mp
import os
import pickle
import subprocess
import time
from datetime import datetime

import numpy as np
import pennylane as qml

import warnings
from pennylane.exceptions import PennyLaneDeprecationWarning

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
BIN = os.path.join(ROOT, "build", "dataset_runner")

N_REPEATS = 2
SHOT_SEED_BASE = 1000  # per-(pair,S) shot device seed base



def load_dataset_module(path: str):
    """Load a dataset module """
    path = os.path.abspath(path)

    spec = importlib.util.spec_from_file_location(
        "kernel_eval_dataset", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    return mod


def dataset_name(mod) -> str:
    """Label for outputs: the module's name() if defined, else its filename."""
    if hasattr(mod, "name") and callable(mod.name):
        return str(mod.name())
    return os.path.splitext(os.path.basename(mod.__file__))[0]


def draw_pairs(mod, M: int) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """M random (x, x') pairs: call get_sample() 2M times, x != x' enforced."""
    pairs: list[tuple[int, np.ndarray, np.ndarray]] = []
    n: int | None = None
    for k in range(M):
        x = np.asarray(mod.get_sample(), dtype=np.float64)

        if n is None:
            n = len(x)

        xp = np.asarray(mod.get_sample(), dtype=np.float64)
        while np.array_equal(x, xp):
            xp = np.asarray(mod.get_sample(), dtype=np.float64)
        pairs.append((k, x, xp))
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
    """Return prob_fn(x, xp) = prob distribtuion of all outputs"""
    dev = qml.device("lightning.qubit", wires=n)

    @qml.qnode(dev)
    def circuit(x, xp):
        qml.IQPEmbedding(xp, wires=range(n), n_repeats=N_REPEATS)
        qml.adjoint(qml.IQPEmbedding)(x, wires=range(n), n_repeats=N_REPEATS)
        return qml.probs(wires=range(n))

    return circuit


def shot_estimate(x: np.ndarray, xp: np.ndarray, n: int, S: int,
                  seed: int) -> float:
    dev = qml.device("lightning.qubit", wires=n, seed=seed)

    @qml.qnode(dev)
    def sample_circuit(x, xp):
        qml.IQPEmbedding(xp, wires=range(n), n_repeats=N_REPEATS)
        qml.adjoint(qml.IQPEmbedding)(x, wires=range(n), n_repeats=N_REPEATS)
        return qml.sample(wires=range(n))

    samples = np.asarray(sample_circuit(x, xp, shots=S))
    return float(np.all(samples == 0, axis=1).mean())



_WORKER_PROB_FN = None  # set in _worker_init


def _worker_init(n: int) -> None:
    """Run once per worker process: pin to 1 core, build the qnode."""
    global _WORKER_PROB_FN
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _WORKER_PROB_FN = make_prob_fn(n)


def _eval_truth(task: tuple) -> tuple:
    """task = (pid, x, xp) -> (pid, k_true)."""
    pid, x, xp = task
    probs = np.asarray(_WORKER_PROB_FN(x, xp), dtype=np.float64)
    return pid, float(probs[0])


def _eval_shot(task: tuple) -> tuple:
    """task = (pid, x, xp, n, S, seed) -> (pid, k_shot)."""
    pid, x, xp, n, S, seed = task
    return pid, shot_estimate(x, xp, n, S, seed)


def run_cpp_fast(pairs_csv: str, out_csv: str, S: int, delta: float,
                 seed_base: int) -> dict[int, float]:
    """Return {pair_id: k_hat} from cpp binary."""
    cmd = [BIN, pairs_csv, out_csv, str(S), repr(delta), str(seed_base)]

    subprocess.run(cmd, check=True)
    res: dict[int, float] = {}
    with open(out_csv) as f:
        for row in csv.DictReader(f):
            res[int(row["pair_id"])] = float(row["k_hat"])
    return res

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Dataset kernel evaluation")
    ap.add_argument("--dataset", type=str, required=True,
                    help="path to the dataset module")
    ap.add_argument("--pairs", type=int, default=20,
                    help="number of pairs M (default 20)")
    ap.add_argument("--shots", type=int, default=1024,
                    help="sample/shot count (default 1024)")
    ap.add_argument("--delta", type=float, default=0.001,
                    help="rounding grid for cpp_fast (default 0.001)")
    ap.add_argument("--n", type=int, default=None,
                    help="override num qubits qubits")
    ap.add_argument("--estimators", type=str,
                    default="statevector,shots,cpp")
    ap.add_argument("--workers", type=int, default=1,
                    help="statevector/shot worker processes")
    ap.add_argument("--out-dir", type=str, default=os.path.join(HERE, "data"),
                    help="output directory (default data)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    seed = 1234

    # ---- 1. draw pairs from the dataset module ----
    mod = load_dataset_module(args.dataset)
    if args.n is not None:
        mod.N = args.n
        if hasattr(mod, "_PREPROCESSED"):
            mod._PREPROCESSED = None
    name = dataset_name(mod)
    pairs = draw_pairs(mod, args.pairs)
    n = len(pairs[0][1])
    tag = f"{name}_n{n}_s{seed}"

    est = {e.strip() for e in args.estimators.split(",") if e.strip()}
    valid = {"statevector", "shots", "cpp"}
    bad = est - valid
    if bad:
        raise "Unknown estimator"

    print(f"=== Kernel evaluation: dataset={name}, n={n}, "
          f"M={len(pairs)}, S={args.shots}, delta={args.delta}, "
          f"seed={seed}, "
          f"estimators={sorted(est)} ===")

    # write pairs (will be read by subprocesses)
    pairs_csv = os.path.join(args.out_dir, f"{tag}_pairs.csv")
    write_pairs_csv(pairs_csv, n, pairs)
    print(f"  pairs -> {pairs_csv}")

    # sampling estimator
    if "cpp" in est:
        t0 = time.perf_counter()
        k_cpp = run_cpp_fast(pairs_csv, os.path.join(args.out_dir,
                                                     f"{tag}_cpp.csv"),
                             args.shots, args.delta, seed)
        print(f"  cpp_fast done in {time.perf_counter() - t0:.1f}s")
    else:
        k_cpp = {pid: float("nan") for pid, _, _ in pairs}

    # statevector ground truth
    k_true: dict[int, float] = {}
    if "statevector" in est:

        # check if it exists (e.g. from GPU runs made externaly)
        truth_cache = os.path.join(args.out_dir, f"{tag}_truth.pkl")
        if os.path.exists(truth_cache):
            with open(truth_cache, "rb") as f:
                cached = pickle.load(f)
            k_true = cached
            print(f"  loaded cached ground truth from {truth_cache}")

        if not k_true:
            t0 = time.perf_counter()
            if args.workers <= 1:
                prob_fn = make_prob_fn(n)
                for pid, x, xp in pairs:
                    probs = np.asarray(prob_fn(x, xp), dtype=np.float64)
                    k_true[pid] = float(probs[0])
                    print(f"  [pair {pid:>2}] k_true={k_true[pid]:.6f}  "
                          f"({time.perf_counter() - t0:.1f}s )")
            else:
                tasks = [(pid, x, xp) for pid, x, xp in pairs]
                print(f"  statevector: {len(tasks)} pairs with "
                      f"{args.workers} workers ...")
                with mp.Pool(args.workers, initializer=_worker_init,
                             initargs=(n,)) as pool:
                    for pid, k in pool.imap_unordered(_eval_truth, tasks,
                                                      chunksize=1):
                        k_true[pid] = k
                print(f"  statevector done in {time.perf_counter() - t0:.1f}s")
            with open(truth_cache, "wb") as f:
                pickle.dump(k_true, f)
    else:
        k_true = {pid: float("nan") for pid, _, _ in pairs}

    # shot based simulation
    k_shot: dict[int, float] = {}
    if "shots" in est:
        t0 = time.perf_counter()
        if args.workers <= 1:
            for pid, x, xp in pairs:
                k_shot[pid] = shot_estimate(x, xp, n, args.shots,
                                            SHOT_SEED_BASE + pid * 100000
                                            + args.shots)
                print(f"  [pair {pid:>2}] k_shot={k_shot[pid]:.6f}  "
                      f"({time.perf_counter() - t0:.1f}s )")
        else:
            tasks = [(pid, x, xp, n, args.shots,
                      SHOT_SEED_BASE + pid * 100000 + args.shots)
                     for pid, x, xp in pairs]
            print(f"  shots: {len(tasks)} pairs with "
                  f"{args.workers} workers ...")
            with mp.Pool(args.workers, initializer=_worker_init,
                         initargs=(n,)) as pool:
                for pid, k in pool.imap_unordered(_eval_shot, tasks,
                                                  chunksize=1):
                    k_shot[pid] = k
            print(f"  shots done in {time.perf_counter() - t0:.1f}s")
    else:
        k_shot = {pid: float("nan") for pid, _, _ in pairs}
        print("  shots: skipped (--estimators)")

    # ---- 5. results + summary ----
    results_csv = os.path.join(args.out_dir, f"{tag}_results.csv")
    with open(results_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "n", "k_true", "k_cpp", "k_shot",
                    "err_cpp", "abs_err_cpp", "err_shot", "abs_err_shot"])
        for pid, _, _ in pairs:
            ec = k_cpp[pid] - k_true[pid]
            es = k_shot[pid] - k_true[pid]
            w.writerow([pid, n,
                        f"{k_true[pid]:.10f}", f"{k_cpp[pid]:.10f}",
                        f"{k_shot[pid]:.10f}",
                        f"{ec:.6e}", f"{abs(ec):.6e}",
                        f"{es:.6e}", f"{abs(es):.6e}"])

    def mean(d):
        vals = np.array([d[pid] for pid, _, _ in pairs], dtype=float)
        return float(np.nanmean(vals)) if np.any(~np.isnan(vals)) \
            else float("nan")

    def mean_abs_err(d):
        vals = np.array([abs(d[pid] - k_true[pid]) for pid, _, _ in pairs],
                        dtype=float)
        return float(np.nanmean(vals)) if np.any(~np.isnan(vals)) \
            else float("nan")

    def max_abs_err(d):
        vals = np.array([abs(d[pid] - k_true[pid]) for pid, _, _ in pairs],
                        dtype=float)
        return float(np.nanmax(vals)) if np.any(~np.isnan(vals)) \
            else float("nan")
    summary = dict(dataset=name, n=n, M=len(pairs), S=args.shots,
                   delta=args.delta, seed=seed,
                   mean_k_true=mean(k_true), mean_k_cpp=mean(k_cpp),
                   mean_k_shot=mean(k_shot),
                   mean_abs_err_cpp=mean_abs_err(k_cpp),
                   max_abs_err_cpp=max_abs_err(k_cpp),
                   mean_abs_err_shot=mean_abs_err(k_shot),
                   max_abs_err_shot=max_abs_err(k_shot),
                   timestamp=datetime.now().isoformat(timespec="seconds"))
    summary_csv = os.path.join(args.out_dir, f"{tag}_summary.csv")
    with open(summary_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(summary.keys()))
        w.writerow(list(summary.values()))

    # ---- 6. console table ----
    print(f"\n{'pair':>5} {'k_true':>10} {'k_cpp':>10} {'k_shot':>10} "
          f"{'|err_cpp|':>10} {'|err_shot|':>10}")
    for pid, _, _ in pairs:
        print(f"{pid:>5} {k_true[pid]:>10.4f} {k_cpp[pid]:>10.4f} "
              f"{k_shot[pid]:>10.4f} "
              f"{abs(k_cpp[pid] - k_true[pid]):>10.4f} "
              f"{abs(k_shot[pid] - k_true[pid]):>10.4f}")
    print(f"\n  mean k_true={summary['mean_k_true']:.4f}  "
          f"mean k_cpp={summary['mean_k_cpp']:.4f}  "
          f"mean k_shot={summary['mean_k_shot']:.4f}")
    print(f"  mean |err_cpp|={summary['mean_abs_err_cpp']:.4f}  "
          f"max |err_cpp|={summary['max_abs_err_cpp']:.4f}")
    print(f"  mean |err_shot|={summary['mean_abs_err_shot']:.4f}  "
          f"max |err_shot|={summary['max_abs_err_shot']:.4f}")
    print(f"\nResults: {results_csv}")
    print(f"Summary: {summary_csv}")


if __name__ == "__main__":
    main()
