#!/usr/bin/env python
"""
Load every problem_*.csv under one or more result folders (noiseless and/or noisy),
merge them, and make summary tables + graphs. Handles INCOMPLETE runs (timeouts):
missing trials are shown as gaps/crosses, and cross-method comparisons are also given
on the problems that EVERY method finished (otherwise slow/hard problems silently drop
out of some methods' averages and bias the comparison).

  python make_graphs.py noiseless_final noisy_final --out figures
Needs: pandas, numpy, matplotlib.
"""
import argparse
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm
import numpy as np
import pandas as pd

METHOD_ORDER = ["MomentumBuilder", "MomentumSA_Phased", "MomentumSA_Merged", "EfficientSU2", "ADAPT-VQE"]
BACKEND_ORDER = ["noiseless", "ideal", "readout", "gate", "combined"]
COLORS = dict(zip(METHOD_ORDER, ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"]))
LINTHRESH = 0.1


def load(dirs):
    files = []
    for d in dirs:
        files += glob.glob(str(Path(d) / "**" / "problem_*.csv"), recursive=True)
    if not files:
        raise SystemExit(f"No problem_*.csv files found under: {dirs}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.drop_duplicates(subset=["backend", "algorithm", "problem", "trial"], keep="last")
    df["gap"] = df["energy"] - df["expected"]
    df["abs_gap"] = df["gap"].abs()
    return df


def ordered(values, order):
    s = set(values)
    return [v for v in order if v in s] + sorted(s - set(order))


def common_problems(d, methods):
    """Problems on which every method in `methods` finished at least one trial."""
    sets = [set(d[d.algorithm == m].problem) for m in methods]
    return sorted(set.intersection(*sets)) if sets else []


# ---------------------------------------------------------------- figures
def completion_map(df, backend, probs, trials, outdir):
    d = df[df.backend == backend]
    methods = ordered(df.algorithm, METHOD_ORDER)
    t = d.groupby(["algorithm", "problem"]).size().unstack(fill_value=0).reindex(index=methods, columns=probs, fill_value=0)
    cmap = ListedColormap(["#d9d9d9"] + list(plt.cm.Greens(np.linspace(0.35, 0.9, trials))))
    fig, ax = plt.subplots(figsize=(10, 2.5 + 0.3 * len(methods)))
    ax.imshow(t.values, aspect="auto", cmap=cmap, vmin=-0.5, vmax=trials + 0.5)
    ax.set_xticks(range(len(probs))); ax.set_xticklabels(probs)
    ax.set_yticks(range(len(methods))); ax.set_yticklabels(methods)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            ax.text(j, i, int(t.values[i, j]), ha="center", va="center", fontsize=8)
    ax.set_xlabel("Problem"); ax.set_title(f"Trials completed (of {trials}) - {backend}   (0 = none finished / timed out)")
    fig.tight_layout(); fig.savefig(outdir / f"{backend}_completion.png", dpi=150); plt.close(fig)


def per_problem_gap(df, backend, probs, trials, outdir):
    d = df[df.backend == backend]
    methods = ordered(df.algorithm, METHOD_ORDER)
    w = 0.8 / len(methods)
    x = np.arange(len(probs))
    fig, ax = plt.subplots(figsize=(11, 5))
    for k, m in enumerate(methods):
        g = d[d.algorithm == m].groupby("problem").abs_gap
        mean, std, cnt = (g.mean().reindex(probs), g.std().reindex(probs).fillna(0),
                          g.size().reindex(probs).fillna(0).astype(int))
        ax.bar(x + k * w, mean.fillna(0), w, yerr=[np.minimum(std, mean.fillna(0)), std], capsize=2,
               label=m, color=COLORS.get(m), alpha=0.9)
        for j, p in enumerate(probs):
            if cnt[p] == 0:
                ax.plot(x[j] + k * w, 0, marker="x", color=COLORS.get(m), clip_on=False, markersize=6, zorder=5)
            elif cnt[p] < trials:
                ax.annotate(str(cnt[p]), (x[j] + k * w, mean[p]), xytext=(0, 3), textcoords="offset points",
                            ha="center", fontsize=6)
    ax.set_yscale("symlog", linthresh=LINTHRESH); ax.set_ylim(bottom=0)
    ax.set_xticks(x + 0.4 - w / 2); ax.set_xticklabels(probs)
    ax.set_xlabel("Problem"); ax.set_ylabel("|energy - exact|  (mean ± std over finished trials)")
    ax.set_title(f"Energy gap per problem ({backend})\n"
                 f"x = no trial finished; small number = only that many of {trials} trials finished", fontsize=10)
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(outdir / f"{backend}_gap_by_problem.png", dpi=150); plt.close(fig)


def heatmap(df, backend, probs, trials, outdir):
    d = df[df.backend == backend]
    methods = ordered(df.algorithm, METHOD_ORDER)
    val = d.pivot_table(index="algorithm", columns="problem", values="abs_gap", aggfunc="mean").reindex(index=methods, columns=probs)
    cnt = d.groupby(["algorithm", "problem"]).size().unstack(fill_value=0).reindex(index=methods, columns=probs, fill_value=0)
    cmap = plt.cm.viridis_r.copy(); cmap.set_bad("#d9d9d9")
    arr = np.ma.masked_invalid(val.clip(lower=1e-3).values)
    fig, ax = plt.subplots(figsize=(10, 2.5 + 0.3 * len(methods)))
    im = ax.imshow(arr, aspect="auto", cmap=cmap,
                   norm=LogNorm(vmin=1e-3, vmax=max(np.nanmax(val.values) if np.isfinite(val.values).any() else 1, 1)))
    ax.set_xticks(range(len(probs))); ax.set_xticklabels(probs)
    ax.set_yticks(range(len(methods))); ax.set_yticklabels(methods)
    for i in range(len(methods)):
        for j in range(len(probs)):
            v, c = val.values[i, j], cnt.values[i, j]
            txt = "-" if not np.isfinite(v) else f"{v:.2g}" + ("*" if c < trials else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=7, color="white" if np.isfinite(v) else "black")
    fig.colorbar(im, label="mean |gap| (log scale)")
    ax.set_xlabel("Problem")
    ax.set_title(f"Mean |gap|: method x problem ({backend})   grey '-' = none finished, * = fewer than {trials} trials", fontsize=9)
    fig.tight_layout(); fig.savefig(outdir / f"{backend}_gap_heatmap.png", dpi=150); plt.close(fig)


def line_by_problem(df, backend, col, ylabel, fname, outdir, log=True, note=""):
    d = df[df.backend == backend]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for m in ordered(d.algorithm, METHOD_ORDER):
        g = d[d.algorithm == m].groupby("problem")[col]
        mean, std = g.mean(), g.std().fillna(0)
        ax.errorbar(mean.index, mean, yerr=[np.minimum(std, mean * 0.999), std], marker="o", capsize=2,
                    label=m, color=COLORS.get(m))
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("Problem"); ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} per problem ({backend}){note}", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(outdir / f"{backend}_{fname}.png", dpi=150); plt.close(fig)


def backend_comparison(df, common, outdir):
    backends = ordered(df.backend, BACKEND_ORDER)
    methods = ordered(df.algorithm, METHOD_ORDER)
    w = 0.8 / len(backends)
    fig, ax = plt.subplots(figsize=(10, 5))
    for k, b in enumerate(backends):
        vals = []
        for m in methods:
            s = df[(df.backend == b) & (df.algorithm == m) & df.problem.isin(common)]
            vals.append(s.groupby("problem").abs_gap.mean().mean())
        ax.bar(np.arange(len(methods)) + k * w, vals, w, label=b)
    ax.set_yscale("symlog", linthresh=LINTHRESH)
    ax.set_xticks(np.arange(len(methods)) + 0.4 - w / 2); ax.set_xticklabels(methods, rotation=15)
    ax.set_ylabel("mean |gap| (averaged over the problems below)")
    ax.set_title(f"Effect of noise model per method\nonly problems finished by every method on every backend: {common}", fontsize=10)
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(outdir / "backend_comparison.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="result folder(s) containing problem_*.csv files")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--trials", type=int, default=3, help="trials per problem that were requested")
    ap.add_argument("--n-problems", type=int, default=10, help="problems in the set (so empty ones still appear)")
    a = ap.parse_args()
    outdir = Path(a.out); outdir.mkdir(parents=True, exist_ok=True)
    probs = list(range(max(a.n_problems, 1)))

    df = load(a.dirs)
    df.sort_values(["backend", "algorithm", "problem", "trial"]).to_csv(outdir / "all_results_merged.csv", index=False)
    methods_all = ordered(df.algorithm, METHOD_ORDER)

    # ---- completion table
    comp = (df.groupby(["backend", "algorithm", "problem"]).size().rename("trials_done").reset_index())
    comp.to_csv(outdir / "completion.csv", index=False)
    print("== Completion (trials finished, of %d requested) ==" % a.trials)
    for b in ordered(df.backend, BACKEND_ORDER):
        t = comp[comp.backend == b].pivot(index="algorithm", columns="problem", values="trials_done")
        print(f"[{b}]"); print(t.reindex(index=methods_all, columns=probs).fillna(0).astype(int).to_string(), "\n")

    # ---- summaries: everything finished, and common-problems-only
    agg = dict(abs_gap_mean=("abs_gap", "mean"), abs_gap_median=("abs_gap", "median"), abs_gap_std=("abs_gap", "std"),
               time_mean=("time", "mean"), params_mean=("params", "mean"), trials_done=("energy", "size"),
               problems_covered=("problem", "nunique"))
    summary = df.groupby(["backend", "algorithm"]).agg(**agg).round(3)
    summary.to_csv(outdir / "summary_all_finished.csv")
    print("== Summary over ALL finished trials (caution: methods may cover different problems) ==")
    print(summary.to_string(), "\n")

    rows, common_by_backend = [], {}
    for b in ordered(df.backend, BACKEND_ORDER):
        d = df[df.backend == b]
        present = ordered(d.algorithm, METHOD_ORDER)
        missing = [m for m in methods_all if m not in present]
        c = common_problems(d, present)
        common_by_backend[b] = c
        print(f"[{b}] problems finished by every method present ({len(present)} methods): {c}"
              + (f"   (no results at all for: {missing})" if missing else ""))
        if c:
            s = d[d.problem.isin(c)].groupby("algorithm").agg(**agg).round(3)
            s.insert(0, "backend", b); s.insert(1, "common_problems", str(c)); rows.append(s.reset_index())
    if rows:
        cs = pd.concat(rows); cs.to_csv(outdir / "summary_common_problems.csv", index=False)
        print("\n== Fair comparison: only problems every method finished ==")
        print(cs.to_string(index=False))

    # ---- figures
    for b in ordered(df.backend, BACKEND_ORDER):
        completion_map(df, b, probs, a.trials, outdir)
        per_problem_gap(df, b, probs, a.trials, outdir)
        heatmap(df, b, probs, a.trials, outdir)
        line_by_problem(df, b, "time", "Runtime (s)", "runtime_by_problem", outdir,
                        note="\nfinished trials only - timed-out runs are not shown (true cost is higher)")
        line_by_problem(df, b, "params", "Parameters", "params_by_problem", outdir, log=False)
    if df.backend.nunique() > 1:
        common_all = sorted(set.intersection(*[set(v) for v in common_by_backend.values()]))
        if common_all:
            backend_comparison(df, common_all, outdir)
        else:
            print("\nNo problem was finished by every method on every backend -> skipped backend_comparison.png")
    print(f"\nSaved figures and tables to {outdir.resolve()}")


if __name__ == "__main__":
    main()