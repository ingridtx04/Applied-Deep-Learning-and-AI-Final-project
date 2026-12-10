"""Lightweight retrieval engine for the hosted demo (no PyTorch).

Dense models run through fastembed (ONNX builds of the same BGE and MiniLM
models used in the benchmark). Abstract embeddings are pre-computed by
demo/precompute_embeddings.py and stored in demo/embeddings/, so the app only
has to encode the query.
"""

import json
import sys
from pathlib import Path

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
ROOT = DEMO_DIR.parent
sys.path.insert(0, str(ROOT / "code"))

from bm25_search import tokenize  # noqa: E402
from load_scifact import load_scifact, doc_to_text  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

EMB_DIR = DEMO_DIR / "embeddings"
BGE_PREFIX = "Represent this sentence for searching relevant passages: "
MODELS = {
    "bge": ("BAAI/bge-base-en-v1.5", BGE_PREFIX),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""),
}


def load_corpus():
    corpus, queries, qrels = load_scifact(split="test")
    doc_ids = list(corpus)
    documents = [doc_to_text(corpus[d]) for d in doc_ids]
    return corpus, queries, qrels, doc_ids, documents


def build_bm25(documents):
    return BM25Okapi([tokenize(doc) for doc in documents])


def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def get_model(key):
    from fastembed import TextEmbedding
    return TextEmbedding(MODELS[key][0], threads=2)


def encode_documents(model, documents, batch_size=64):
    return normalize(np.stack(list(model.embed(documents, batch_size=batch_size))))


def encode_query(model, key, query):
    return normalize(next(iter(model.embed([MODELS[key][1] + query]))))


def load_embeddings(key, doc_ids):
    """Pre-computed abstract embeddings, checked against the corpus order."""
    path, ids_path = EMB_DIR / f"{key}.npy", EMB_DIR / "doc_ids.json"
    if not path.exists() or not ids_path.exists():
        return None
    if json.loads(ids_path.read_text()) != doc_ids:
        return None
    return np.load(path).astype(np.float32)


def weighted_rrf(lexical, dense, dense_weight=0.5, k=60):
    """Reciprocal rank fusion of two rankings; equal weights = standard RRF."""
    scores = {}
    for ranking, weight in [(lexical, 1 - dense_weight), (dense, dense_weight)]:
        if weight == 0:
            continue
        for rank, (doc_id, _) in enumerate(ranking, 1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
