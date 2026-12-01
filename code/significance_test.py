"""Paired bootstrap significance tests for retrieval methods on SciFact.

Uses the per-query scores saved by benchmark_scifact.py. Because every method
is evaluated on the same queries, we resample queries (with replacement) and
recompute the mean difference between two methods each time. This gives a
95% confidence interval for the difference and a two-sided p-value.

Run from the repository root:
    python code/significance_test.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# (method A, method B): test whether A differs from B
COMPARISONS = [
    ("Dense", "BM25"),
    ("Hybrid RRF", "BM25"),
    ("Hybrid RRF", "Dense"),
    ("Filtered Hybrid RRF", "Hybrid RRF"),
]

METRICS = ["nDCG@10", "MRR@10", "Recall@10"]


def paired_bootstrap(scores_a, scores_b, n_resamples=10000, seed=0):
    """Paired bootstrap test on per-query score differences.

    Returns the observed mean difference (A - B), a 95% percentile
    confidence interval, and a two-sided bootstrap p-value.
    """
    diffs = np.asarray(scores_a) - np.asarray(scores_b)
    n = len(diffs)
    rng = np.random.default_rng(seed)

    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)

    observed = diffs.mean()
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    # Two-sided p-value: how often the resampled difference falls on the
    # other side of zero. Floored at 1/n_resamples to avoid reporting 0.
    if np.all(diffs == 0):
        p_value = 1.0
    else:
        p_one_side = min((boot_means <= 0).mean(), (boot_means >= 0).mean())
        p_value = min(1.0, max(2 * p_one_side, 1 / n_resamples))

    return observed, ci_low, ci_high, p_value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/scifact_test_per_query.csv")
    parser.add_argument("--output", default="results/scifact_test_significance.csv")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    frame = pd.read_csv(args.input, dtype={"query_id": str})

    rows = []
    for metric in METRICS:
        # One row per query, one column per method (aligned by query_id)
        wide = frame.pivot(index="query_id", columns="method", values=metric)

        for method_a, method_b in COMPARISONS:
            pair = wide[[method_a, method_b]].dropna()
            a, b = pair[method_a].values, pair[method_b].values

            diff, ci_low, ci_high, p = paired_bootstrap(
                a, b, n_resamples=args.resamples, seed=args.seed
            )

            rows.append({
                "metric": metric,
                "comparison": f"{method_a} vs {method_b}",
                "mean_A": a.mean(),
                "mean_B": b.mean(),
                "diff_A_minus_B": diff,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "p_value": p,
                "significant_0.05": p < 0.05,
                "A_wins": int((a > b).sum()),
                "ties": int((a == b).sum()),
                "B_wins": int((a < b).sum()),
                "n_queries": len(a),
            })

    results = pd.DataFrame(rows)
    Path(args.output).parent.mkdir(exist_ok=True)
    results.to_csv(args.output, index=False)

    pd.set_option("display.width", 200)
    print(f"Paired bootstrap ({args.resamples} resamples, seed {args.seed})\n")
    show = results[["metric", "comparison", "diff_A_minus_B",
                    "ci95_low", "ci95_high", "p_value",
                    "A_wins", "ties", "B_wins"]]
    print(show.round(4).to_string(index=False))
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
