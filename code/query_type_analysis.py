"""When does each retrieval method win? Analysis by query-document word overlap.

For each test query we measure lexical overlap: the fraction of the query's
content words (stopwords removed) that appear in its relevant abstract(s).
Queries are split into three equal-sized groups (Low / Medium / High overlap),
and retrieval quality is compared within each group.

Hypothesis (vocabulary gap): BM25 should do best when overlap is high,
while dense retrieval should be relatively stronger when overlap is low.
Both dense models (MiniLM, BGE) are compared so we can see where the
stronger model gains over BM25.

Run from the repository root (after benchmark_scifact.py and
optimize_retrieval.py):
    python code/query_type_analysis.py
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from bm25_search import tokenize
from load_scifact import load_scifact, doc_to_text

# Per-query score files produced by benchmark_scifact.py and optimize_retrieval.py
INPUTS = [
    "results/scifact_test_per_query.csv",
    "results/scifact_bge_test_per_query.csv",
]
RENAME = {"Dense": "Dense MiniLM"}
METHODS = ["BM25", "Dense MiniLM", "Dense BGE", "Tuned Hybrid BGE RRF"]
DENSE_MODELS = ["Dense MiniLM", "Dense BGE"]
GROUPS = ["Low", "Medium", "High"]


def content_words(text):
    """Lowercase tokens with English stopwords removed."""
    return {t for t in tokenize(text) if t not in ENGLISH_STOP_WORDS}


def query_overlap(query, relevant_docs):
    """Fraction of query content words found in the relevant document(s)."""
    q_words = content_words(query)
    if not q_words:
        return 0.0
    doc_words = set().union(*(content_words(d) for d in relevant_docs))
    return len(q_words & doc_words) / len(q_words)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", default=INPUTS)
    parser.add_argument("--metric", default="nDCG@10")
    parser.add_argument("--out-prefix", default="results/scifact_test_query_type")
    args = parser.parse_args()

    corpus, queries, qrels = load_scifact(split="test")
    per_query = pd.concat(
        [pd.read_csv(p, dtype={"query_id": str}) for p in args.inputs]
    )
    per_query["method"] = per_query["method"].replace(RENAME)
    # BM25 appears in more than one file with identical scores; keep one copy
    per_query = per_query.drop_duplicates(["query_id", "method"])
    per_query = per_query[per_query["method"].isin(METHODS)]

    # 1. Lexical overlap for every query
    overlap = pd.DataFrame([
        {
            "query_id": qid,
            "query": queries[qid],
            "overlap": query_overlap(
                queries[qid],
                [doc_to_text(corpus[d]) for d, rel in qrels[qid].items() if rel > 0],
            ),
        }
        for qid in per_query["query_id"].unique()
    ])

    # 2. Split into three equal-sized groups by overlap (rank-based tertiles)
    overlap["group"] = pd.qcut(
        overlap["overlap"].rank(method="first"), q=3, labels=GROUPS
    )

    # 3. Scores per method, aligned by query
    wide = per_query.pivot(index="query_id", columns="method", values=args.metric)
    data = overlap.set_index("query_id").join(wide[METHODS])

    # 4. Summary table: mean score per group, plus dense-vs-BM25 win counts
    summary = data.groupby("group", observed=True).agg(
        n_queries=("overlap", "size"),
        overlap_min=("overlap", "min"),
        overlap_max=("overlap", "max"),
        **{m: (m, "mean") for m in METHODS},
    )
    for model in DENSE_MODELS:
        tag = model.replace("Dense ", "")
        summary[f"{tag}_minus_BM25"] = summary[model] - summary["BM25"]
        wins = data.groupby("group", observed=True).apply(
            lambda g: pd.Series({
                f"{tag}_wins": int((g[model] > g["BM25"]).sum()),
                f"{tag}_ties": int((g[model] == g["BM25"]).sum()),
                f"{tag}_BM25_wins": int((g[model] < g["BM25"]).sum()),
            }),
            include_groups=False,
        )
        summary = summary.join(wins)

    # 5. Save outputs
    Path(args.out_prefix).parent.mkdir(exist_ok=True)
    data.reset_index().to_csv(f"{args.out_prefix}_per_query.csv", index=False)
    summary.to_csv(f"{args.out_prefix}_summary.csv")

    # 6. Grouped bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.2
    x = range(len(GROUPS))
    for i, method in enumerate(METHODS):
        values = summary[method].reindex(GROUPS)
        offset = (i - (len(METHODS) - 1) / 2) * width
        bars = ax.bar([p + offset for p in x], values, width, label=method)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(list(x))
    ax.set_xticklabels([
        f"{g} overlap\n(n={summary.loc[g, 'n_queries']})" for g in GROUPS
    ])
    ax.set_ylabel(args.metric)
    ax.set_ylim(0, 1.12)
    ax.set_title(f"SciFact {args.metric} by query-document word overlap")
    ax.legend(loc="upper center", ncol=len(METHODS), fontsize=9, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{args.out_prefix}_by_overlap.png", dpi=200)

    pd.set_option("display.width", 200)
    print(summary.round(3).to_string())
    print(f"\nSaved {args.out_prefix}_summary.csv, _per_query.csv, _by_overlap.png")


if __name__ == "__main__":
    main()
