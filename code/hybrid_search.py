
"""Hybrid retrieval using Reciprocal Rank Fusion (RRF).

Combines BM25 lexical retrieval and Transformer-based
dense retrieval.
"""

from bm25_search import bm25_search
from dense_retrieval import dense_search


def reciprocal_rank_fusion(rankings, k=60):
    """Combine multiple document rankings using RRF."""

    fused_scores = {}

    for ranking in rankings:
        for rank, (document, score) in enumerate(ranking, 1):

            if document not in fused_scores:
                fused_scores[document] = 0.0

            fused_scores[document] += 1 / (k + rank)

    return sorted(
        fused_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )


def hybrid_search(query, documents, top_k=3,
                  candidate_k=3, k=60):
    """Combine lexical and semantic retrieval results."""

    # Step 1: Keyword retrieval
    bm25_results = bm25_search(
        query, documents, top_k=candidate_k
    )

    # Step 2: Semantic retrieval
    dense_results = dense_search(
        query, documents, top_k=candidate_k
    )

    # Step 3: Combine rankings
    fused_results = reciprocal_rank_fusion(
        [bm25_results, dense_results], k=k
    )

    return fused_results[:top_k]


if __name__ == "__main__":

    documents = [
        "Protein palmitoylation regulates membrane localization.",
        "Protein degradation controls cellular protein abundance.",
        "Neural networks learn contextualized representations.",
        "Lipid modification influences receptor trafficking.",
        "Ubiquitination can regulate protein turnover."
    ]

    query = "protein palmitoylation"

    results = hybrid_search(query, documents)

    print(f"Query: {query}\n")

    for rank, (document, score) in enumerate(results, 1):
        print(f"{rank}. {document}")
        print(f"RRF score: {score:.4f}\n")
