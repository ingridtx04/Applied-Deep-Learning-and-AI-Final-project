
"""Compare lexical, dense, and hybrid retrieval methods."""

from bm25_search import bm25_search
from dense_retrieval import dense_search
from hybrid_search import hybrid_search


documents = [
    "Protein palmitoylation regulates membrane localization.",
    "Protein degradation controls cellular protein abundance.",
    "Neural networks learn contextualized representations.",
    "Lipid modification influences receptor trafficking.",
    "Ubiquitination can regulate protein turnover."
]

queries = [
    "protein palmitoylation",
    "lipid modification",
    "protein breakdown",
    "how proteins are transported to membranes"
]

methods = {
    "BM25": bm25_search,
    "Dense": dense_search,
    "Hybrid": hybrid_search
}


for query in queries:

    print("\n" + "=" * 70)
    print(f"QUERY: {query}")
    print("=" * 70)

    for method_name, search_function in methods.items():

        print(f"\n--- {method_name} Retrieval ---")

        results = search_function(
            query, documents, top_k=3
        )

        for rank, (document, score) in enumerate(results, 1):
            print(f"{rank}. {document}")
            print(f"   Score: {score:.4f}")
