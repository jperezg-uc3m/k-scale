#!/usr/bin/env python3
"""
k-scale pipeline results analysis.
Computes metrics if missing, prints all tables, and saves Fig. 5 plots.

Usage:
    python3 analyse_pipeline.py --base /path/to/pipeline_dir
    python3 analyse_pipeline.py --base pipeline_02
    python3 analyse_pipeline.py --base pipeline_02 --recompute   # force recompute metrics
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ── helpers ───────────────────────────────────────────────────────────────────

def load_metrics(base, k_values=(2,5,10), recompute=False):
    from kscale import calculate_metrics
    Sigma = base / "Sigma"
    out = {}
    for k in k_values:
        metrics_dir = base / f"k_{k}" / "metrics"
        if metrics_dir.exists() and not recompute:
            with open(metrics_dir / "metadata.json") as f:
                out[k] = json.load(f)
            print(f"k={k}: loaded existing metrics.")
        else:
            print(f"k={k}: computing metrics...")
            r = calculate_metrics(
                Sigma, base / f"k_{k}" / "Sigma_tilde", metrics_dir,
                verify_containment=True, trim_fraction=0.95)
            out[k] = r
            print(f"  spatial={r['mean_spatial_error_km']:.3f} km  "
                  f"time={r['mean_time_error_min']:.1f} min")
    return out


def load_temporal(base, k_values=(2,5,10)):
    durs = {}
    for k in k_values:
        seg_dir = base / f"k_{k}" / "metrics" / "segments"
        durs[k] = np.sort(np.concatenate([
            pd.read_parquet(f)["duration_min"].values
            for f in sorted(seg_dir.glob("*.parquet"))
        ]) / 60.0)
    return durs


# ── tables ────────────────────────────────────────────────────────────────────

def print_table2(base, metrics, run_info):
    print("\n" + "="*68)
    print("TABLE II  —  k-scale results")
    print(f"YJMob: {run_info['sample_users']} users, "
          f"T={int(run_info['time_window_seconds'])}s, K={run_info['K']}")
    print("="*68)
    print(f"{'Metric':<36}{'k=2':>10}{'k=5':>10}{'k=10':>10}")
    print("-"*68)
    rows = [
        ("Mean spatial error [km]",
            [round(metrics[k]["mean_spatial_error_km"],2) for k in [2,5,10]]),
        ("Mean time error [min]",
            [round(metrics[k]["mean_time_error_min"],1)   for k in [2,5,10]]),
        ("Generalized samples M",
            [metrics[k]["generalized_samples"]             for k in [2,5,10]]),
        ("Original samples N",
            [metrics[k]["original_samples"]                for k in [2,5,10]]),
        ("Compression ratio M/N",
            [round(metrics[k]["generalized_samples"]/metrics[k]["original_samples"],3)
             for k in [2,5,10]]),
        ("Created samples [%]",  [0, 0, 0]),
        ("Deleted samples [%]",  [0, 0, 0]),
    ]
    for label, vals in rows:
        print(f"{label:<36}{str(vals[0]):>10}{str(vals[1]):>10}{str(vals[2]):>10}")


def print_spatial_cdf(base):
    print("\n" + "="*60)
    print("SPATIAL ACCURACY CDF  (Fig. 5 convention, km²)")
    print("="*60)
    dfs = {k: pd.read_csv(base / f"k_{k}" / "metrics" /
                          "spatial_accuracy_repository_histogram.csv")
           for k in [2,5,10]}
    thresholds = sorted(set().union(*[set(df.spatial_accuracy_km2) for df in dfs.values()]))
    print(f"{'km2':>8}{'CDF k=2':>12}{'CDF k=5':>12}{'CDF k=10':>12}")
    print("-"*48)
    for t in thresholds:
        row = f"{t:>8.1f}"
        for k in [2,5,10]:
            df = dfs[k]
            m = df[df.spatial_accuracy_km2==t]["cdf_repository_histogram"]
            v = m.values[0] if len(m) else np.nan
            row += f"{v:>12.4f}" if not np.isnan(v) else f"{'N/A':>12}"
        print(row)


def print_temporal_cdf(durs):
    print("\n" + "="*50)
    print("TEMPORAL ACCURACY CDF  (Hr.)")
    print("="*50)
    print(f"{'Hr.':>6}{'CDF k=2':>12}{'CDF k=5':>12}{'CDF k=10':>12}")
    print("-"*46)
    for t in [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0]:
        row = f"{t:>6.1f}"
        for k in [2,5,10]:
            row += f"{np.mean(durs[k]<=t):>12.4f}"
        print(row)


def print_coverage(base):
    print("\n" + "="*68)
    print("NU-K-PICK COVERAGE STATS")
    print("="*68)
    print(f"{'Metric':<40}{'k=2':>9}{'k=5':>9}{'k=10':>9}")
    print("-"*68)
    cov = {k: pd.read_parquet(base/f"k_{k}"/"A"/"coverage.parquet") for k in [2,5,10]}
    for label, func in [
        ("Min generalization_count",   lambda k: int(cov[k].generalization_count.min())),
        ("Mean generalization_count",  lambda k: round(cov[k].generalization_count.mean(),2)),
        ("Max generalization_count",   lambda k: int(cov[k].generalization_count.max())),
        ("Users at exactly k-1 [%]",  lambda k: round(100*(cov[k].generalization_count==k-1).mean(),1)),
    ]:
        print(f"{label:<40}{str(func(2)):>9}{str(func(5)):>9}{str(func(10)):>9}")


# ── plots ─────────────────────────────────────────────────────────────────────

def plot_fig5(base, durs, out_dir, run_info):
    colors  = {2:"#1f77b4", 5:"#ff7f0e", 10:"#2ca02c"}
    markers = {2:"o", 5:"s", 10:"^"}
    ls_map  = {2:"-", 5:"--", 10:"-."}

    # Tick definitions — equispaced positions, custom labels
    spatial_ticks  = [0.2, 0.3, 0.5, 1, 2, 4, 7, 10, 25, 50, 100, 500]
    temporal_ticks = [1, 2, 5, 10, 15, 20]
    sx = np.arange(len(spatial_ticks))   # 0..11 evenly spaced
    tx = np.arange(len(temporal_ticks))  # 0..5  evenly spaced

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # ── Spatial: evenly spaced x, interpolated CDF at each tick ──
    ax = axes[0]
    for k in [2,5,10]:
        hist = pd.read_csv(base/f"k_{k}"/"metrics"/"spatial_accuracy_repository_histogram.csv")
        hist = hist.dropna(subset=["cdf_repository_histogram"])
        # interpolate CDF at exactly the requested tick values
        cdf_at_ticks = np.interp(
            spatial_ticks,
            hist.spatial_accuracy_km2.values,
            hist.cdf_repository_histogram.values,
            left=0.0,
            right=hist.cdf_repository_histogram.values[-1],
        )
        ax.plot(sx, cdf_at_ticks,
                marker=markers[k], ms=5, color=colors[k], ls=ls_map[k],
                label=f"k={k}", linewidth=1.8)
    ax.set_xticks(sx)
    ax.set_xticklabels([str(t) for t in spatial_ticks], fontsize=8.5)
    ax.set_xlim(sx[0]-0.3, sx[-1]+0.3)
    ax.set_xlabel(r"Spatial accuracy (km²)", fontsize=11)
    ax.set_ylabel("CDF", fontsize=11)
    ax.set_ylim(0, 1.02)
    ax.set_title("mob — Spatial accuracy", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.25)

    # ── Temporal: evenly spaced x, CDF evaluated at each tick ────
    ax = axes[1]
    for k in [2,5,10]:
        d = durs[k]
        cdf_at_ticks = np.array([np.mean(d <= t) for t in temporal_ticks])
        ax.plot(tx, cdf_at_ticks,
                marker=markers[k], ms=5, color=colors[k], ls=ls_map[k],
                label=f"k={k}", linewidth=1.8)
    ax.set_xticks(tx)
    ax.set_xticklabels([str(t) for t in temporal_ticks], fontsize=9)
    ax.set_xlim(tx[0]-0.3, tx[-1]+0.3)
    ax.set_xlabel("Temporal accuracy (Hr.)", fontsize=11)
    ax.set_ylabel("CDF", fontsize=11)
    ax.set_ylim(0, 1.02)
    ax.set_title("mob — Temporal accuracy", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.25)

    fig.suptitle(
        f"mob YJMob — {run_info['sample_users']} users, "
        f"T={int(run_info['time_window_seconds'])}s, K={run_info['K']}  [Fig. 5 style]",
        fontsize=10, style="italic", color="gray")
    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png","pdf"):
        plt.savefig(out_dir/f"fig5.{ext}", dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nFig. 5 saved to {out_dir}/fig5.png and fig5.pdf")


def export_csv(base, durs, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for k in [2,5,10]:
        # spatial histogram
        pd.read_csv(base/f"k_{k}"/"metrics"/"spatial_accuracy_repository_histogram.csv")\
          .to_csv(out_dir/f"spatial_cdf_k{k}.csv", index=False)
        # temporal
        d = durs[k]
        pd.DataFrame({"temporal_accuracy_hr": d,
                      "cdf": np.arange(1,len(d)+1)/len(d)})\
          .to_csv(out_dir/f"temporal_cdf_k{k}.csv", index=False)
    print(f"CDF CSVs exported to {out_dir}/")


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="pipeline_02", type=Path,
                   help="Path to pipeline output directory")
    p.add_argument("--recompute", action="store_true",
                   help="Force recompute metrics even if already present")
    args = p.parse_args()

    base = args.base
    out_dir = base / "analysis"

    with open(base / "_RUN_INFO.json") as f:
        run_info = json.load(f)

    print(f"\nAnalysing: {base}")
    print(f"Run info: {run_info['sample_users']} users, "
          f"T={run_info['time_window_seconds']}s, K={run_info['K']}, "
          f"seed={run_info['seed']}")

    metrics = load_metrics(base, recompute=args.recompute)
    durs    = load_temporal(base)

    print_table2(base, metrics, run_info)
    print_spatial_cdf(base)
    print_temporal_cdf(durs)
    print_coverage(base)
    plot_fig5(base, durs, out_dir, run_info)
    export_csv(base, durs, out_dir)

    print(f"\nAll outputs saved to {out_dir}/")
