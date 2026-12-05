#!/usr/bin/env python
"""
Noisy (FakeTorino) VQA benchmark with parallel trials.

example usage

  python NoisyBenchmark.py --method EfficientSU2 --backends combined
  python NoisyBenchmark.py --method EfficientSU2 --backends combined --problems 9
  python NoisyBenchmark.py --task-from-slurm      # array id: backend = id//5, method = id%5
  python NoisyBenchmark.py --merge --outdir <results dir>

Output: <outdir>/<backend>/<method>/problem_XX_trial_Y.csv  (one row each, written atomically).
Re-running skips every trial whose file already exists.

Place this file next to noisy_methods.py and noiseless_methods.py
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import glob
import multiprocessing as mp
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# .../AnsatzPruning  (Evaluation -> AnsatzBenchmarking -> AnsatzPruning)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

COLUMNS = ["backend", "problem", "trial", "algorithm", "energy", "time", "params",
           "expected", "adapt_iterations", "termination_criterion"]


def trial_path(outdir, backend, method, idx, trial) -> Path:
    return Path(outdir) / backend / method / f"problem_{idx:02d}_trial_{trial}.csv"


def run_job(method, backend, idx, trial, h, exact, outdir):

    import noisy_methods as nm  # import inside worker (spawn-safe)

    path = trial_path(outdir, backend, method, idx, trial)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.random.seed(1000 + idx * 10 + (trial - 1))
    nm.reset_cache()

    tag = f"{backend}/{method}"
    print(f"[{tag}] START problem {idx:2d} trial {trial} ({h.num_qubits} qubits)", flush=True)

    try:
        e, t, p, it, term = nm.METHODS[method](h, backend)

    except Exception:
        traceback.print_exc()
        print(f"[{tag}] problem {idx} trial {trial} FAILED", flush=True)
        return backend, idx, trial, False
    
    tmp = path.with_suffix(".tmp")

    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerow([backend, idx, trial, method, e, t, p, exact, it, term])
    os.replace(tmp, path)  # atomic: a killed job never leaves a half-written result

    print(f"[{tag}] DONE  problem {idx:2d} trial {trial} | E={e:9.3f} gap={e - exact:8.3f} | {t:7.1f}s",
          flush=True)
    return backend, idx, trial, True


def run_method(method, backends, trials, workers, outdir, only_problems):
    from AnsatzBenchmarking.Problems.networkTrafficRouting.NetworkTrafficRoutingProblems import (
        NetworkTrafficRoutingProblemSet,
    )

    problems = NetworkTrafficRoutingProblemSet().getProblemSet()
    print(f"[{method}] backends={backends} | {len(problems)} problems x {trials} trials | {workers} workers", flush=True)

    jobs = []
    for backend in backends:
        for idx, (h, exact) in enumerate(problems):
            if only_problems is not None and idx not in only_problems:
                continue
            for trial in range(1, trials + 1):
                if trial_path(outdir, backend, method, idx, trial).exists():
                    continue
                jobs.append((h.num_qubits, backend, idx, trial, h, exact))

    jobs.sort(key=lambda j: (-j[0], j[1], -j[2], j[3]))
    print(f"[{method}] {len(jobs)} jobs to run (finished trials are skipped)", flush=True)
    if not jobs:
        return 0

    t0 = time.time()
    failed = []
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)),
                             mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(run_job, method, backend, idx, trial, h, exact, outdir)
                for _, backend, idx, trial, h, exact in jobs]
        for fut in as_completed(futs):
            backend, idx, trial, ok = fut.result()
            if not ok:
                failed.append((backend, idx, trial))

    print(f"[{method}] finished in {time.time() - t0:.0f}s; failed (backend, problem, trial): "
          f"{sorted(failed) or 'none'}", flush=True)
    
    return 1 if failed else 0


def merge(outdir):
    import pandas as pd

    files = sorted(glob.glob(str(Path(outdir) / "*" / "*" / "problem_*.csv")))

    if not files:
        sys.exit(f"No result files under {outdir}")

    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.drop_duplicates(subset=["backend", "algorithm", "problem", "trial"], keep="last")
    df["gap"] = df["energy"] - df["expected"]
    df["abs_gap"] = df["gap"].abs()
    out = Path(outdir) / "all_results.csv"
    df.sort_values(["backend", "algorithm", "problem", "trial"]).to_csv(out, index=False)

    print(f"Merged {len(df)} rows -> {out}")
    print(df.groupby(["backend", "algorithm"]).agg(abs_gap=("abs_gap", "mean"), time=("time", "mean"),
                                      params=("params", "mean"), n=("energy", "size")))


def main():
    from noisy_methods import BACKEND_ORDER, METHOD_ORDER

    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()

    g.add_argument("--method", choices=METHOD_ORDER)
    g.add_argument("--method-from-slurm", action="store_true", help="method = METHOD_ORDER[SLURM_PROCID]")
    g.add_argument("--task-from-slurm", action="store_true",
                   help="backend = BACKEND_ORDER[ID // 5], method = METHOD_ORDER[ID %% 5]; ID = SLURM_ARRAY_TASK_ID (or SLURM_PROCID)")
    g.add_argument("--merge", action="store_true")
    ap.add_argument("--backends", nargs="+", choices=BACKEND_ORDER, default=BACKEND_ORDER)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--problems", type=int, nargs="+", default=None,
                    help="only run these problem indices, e.g. --problems 9")
    ap.add_argument("--outdir", default="results_noisy")
    a = ap.parse_args()

    if a.merge:
        return merge(a.outdir)
    backends = a.backends
    if a.task_from_slurm:
        tid = int(os.environ.get("SLURM_ARRAY_TASK_ID", os.environ.get("SLURM_PROCID", "0")))
        method, backends = METHOD_ORDER[tid % len(METHOD_ORDER)], [BACKEND_ORDER[tid // len(METHOD_ORDER)]]
    elif a.method_from_slurm:
        method = METHOD_ORDER[int(os.environ["SLURM_PROCID"])]
    elif a.method:
        method = a.method
    else:
        ap.error("give --method, --method-from-slurm, --task-from-slurm or --merge")
        
    sys.exit(run_method(method, backends, a.trials, a.workers, a.outdir,
                        set(a.problems) if a.problems is not None else None))


if __name__ == "__main__":
    main()