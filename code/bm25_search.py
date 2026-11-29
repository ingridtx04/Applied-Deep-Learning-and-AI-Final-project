
import re
from rank_bm25 import BM25Okapi


def tokenize(text):
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b\w+\b", text.lower())


def bm25_search(query, documents, top_k=3):
    """Rank documents using BM25 keyword retrieval."""

    tokenized_corpus = [
        tokenize(doc) for doc in documents
    ]

    model = BM25Okapi(tokenized_corpus)

    scores = model.get_scores(tokenize(query))

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    return [
        (documents[i], float(scores[i]))
        for i in ranked_indices[:top_k]
    ]


if __name__ == "__main__":

    documents = [
        "Protein palmitoylation regulates membrane localization.",
        "Protein degradation controls cellular protein abundance.",
        "Neural networks learn contextualized representations.",
        "Lipid modification influences receptor trafficking.",
        "Ubiquitination can regulate protein turnover."
    ]

    query = "protein palmitoylation"

    results = bm25_search(query, documents)

    print(f"Query: {query}\n")

    for rank, (document, score) in enumerate(results, 1):
        print(f"{rank}. {document}")
        print(f"BM25 score: {score:.4f}\n")
