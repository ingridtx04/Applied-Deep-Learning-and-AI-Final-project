"""Dense (semantic) retrieval using pretrained Transformer sentence embeddings.

Mirrors the interface of bm25_search.py so the two methods can be compared
on identical inputs.
"""

from sentence_transformers import SentenceTransformer, util

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_model = None


def load_model(model_name=MODEL_NAME):
    """Load the embedding model once and reuse it."""
    global _model
    if _model is None:
        _model = SentenceTransformer(model_name)
    return _model


def dense_search(query, documents, top_k=3):
    """Rank documents by cosine similarity between query and document embeddings."""
    model = load_model()

    doc_embeddings = model.encode(documents, convert_to_tensor=True,
                                  normalize_embeddings=True)
    query_embedding = model.encode(query, convert_to_tensor=True,
                                   normalize_embeddings=True)

    scores = util.cos_sim(query_embedding, doc_embeddings)[0]

    ranked_indices = sorted(
        range(len(documents)),
        key=lambda i: float(scores[i]),
        reverse=True
    )

    return [
        (documents[i], float(scores[i]))
        for i in ranked_indices[:top_k]
    ]


if __name__ == "__main__":

    # Same toy corpus and query as bm25_search.py, for a direct comparison.
    documents = [
        "Protein palmitoylation regulates membrane localization.",
        "Protein degradation controls cellular protein abundance.",
        "Neural networks learn contextualized representations.",
        "Lipid modification influences receptor trafficking.",
        "Ubiquitination can regulate protein turnover."
    ]

    query = "protein palmitoylation"

    results = dense_search(query, documents)

    print(f"Query: {query}\n")

    for rank, (document, score) in enumerate(results, 1):
        print(f"{rank}. {document}")
        print(f"Cosine similarity: {score:.4f}\n")
