"""Lazy live retrieval backend. Run from repository root to prewarm BGE:
    python code/demo_live_engine.py
Optional: --minilm also prewarms MiniLM. No test labels used for retrieval.
"""
import argparse
import hashlib
import os
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / 'data' / 'cache'


def load_corpus_data():
    from load_scifact import load_scifact, doc_to_text
    corpus, queries, qrels = load_scifact(split='test')
    ids = list(corpus)
    documents = [doc_to_text(corpus[d]) for d in ids]
    digest = hashlib.sha256()
    for doc_id, doc in zip(ids, documents):
        for value in (str(doc_id), doc):
            data = value.encode('utf-8')
            digest.update(len(data).to_bytes(8, 'big'))
            digest.update(data)
    return corpus, ids, documents, digest.hexdigest()


def build_bm25(documents):
    from rank_bm25 import BM25Okapi
    from bm25_search import tokenize
    return BM25Okapi([tokenize(doc) for doc in documents])


def load_dense(model_name, documents, fingerprint, batch_size=16):
    import numpy as np
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    key = hashlib.sha256(f'{model_name}|{fingerprint}|{model.max_seq_length}|normalized-f32-v1'.encode()).hexdigest()[:24]
    path = CACHE / f'demo-{key}.npy'
    CACHE.mkdir(parents=True, exist_ok=True)
    shape = (len(documents), model.get_sentence_embedding_dimension())
    if path.exists():
        try:
            embeddings = np.load(path, allow_pickle=False)
            if embeddings.shape == shape and embeddings.dtype == np.float32 and np.isfinite(embeddings).all():
                return model, embeddings, 'disk cache'
        except (OSError, ValueError):
            pass
    embeddings = model.encode(documents, batch_size=batch_size, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
    if embeddings.shape != shape or not np.isfinite(embeddings).all():
        raise ValueError('Invalid document embeddings')
    # Atomic replacement prevents an interrupted write leaving a partial index.
    with tempfile.NamedTemporaryFile(dir=CACHE, suffix='.npy', delete=False) as f:
        tmp = Path(f.name)
        try:
            np.save(f, embeddings, allow_pickle=False)
            f.flush()
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return model, embeddings, 'new embeddings'


def search(query, ids, bm25, bge, weight, k, minilm=None, candidate_k=100):
    from bm25_search import tokenize
    from optimize_retrieval import PREFIX, weighted_rrf
    import numpy as np

    def rank(scores):
        order = np.argsort(-scores, kind='stable')[:candidate_k]
        return [(ids[i], float(scores[i])) for i in order]

    start = time.perf_counter()
    lexical_scores = bm25.get_scores(tokenize(query))
    lexical = rank(lexical_scores)
    bm_ms = (time.perf_counter() - start) * 1000

    def dense_rank(resource, text):
        model, embeddings, _ = resource
        start = time.perf_counter()
        qe = model.encode(text, normalize_embeddings=True, convert_to_numpy=True)
        result = rank(embeddings @ qe)
        return result, (time.perf_counter() - start) * 1000

    dense, dense_ms = dense_rank(bge, PREFIX + query)
    out = {}
    def add(name, ranking, ms):
        out[name] = {'top10': [{'doc_id': str(d), 'score': float(s)} for d,s in ranking[:10]], 'latency_ms': ms}
    add('BM25', lexical, bm_ms)
    add('Dense BGE', dense, dense_ms)
    for name, w, rk in [('Hybrid BGE RRF', .5, 60), ('Tuned Hybrid BGE RRF', weight, k)]:
        start = time.perf_counter()
        fused = weighted_rrf(lexical, dense, w, rk)
        add(name, fused, bm_ms + dense_ms + (time.perf_counter() - start)*1000)
    if minilm is not None:
        ranked, ms = dense_rank(minilm, query)
        add('Dense MiniLM', ranked, ms)
    return out, bool(np.all(lexical_scores == 0))


if __name__ == '__main__':
    from optimize_retrieval import MODEL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--minilm', action='store_true')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    _, ids, docs, fingerprint = load_corpus_data()
    print(f'{len(ids)} abstracts; corpus fingerprint {fingerprint[:12]}', flush=True)
    models = [MODEL]
    if args.minilm:
        from dense_retrieval import MODEL_NAME
        models.append(MODEL_NAME)
    for name in models:
        t = time.perf_counter()
        model, emb, source = load_dense(name, docs, fingerprint, args.batch_size)
        print(f'{name}: {source}; {emb.shape}; {time.perf_counter()-t:.1f}s', flush=True)
        del model, emb
