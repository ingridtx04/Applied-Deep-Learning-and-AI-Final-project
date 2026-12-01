"""Benchmark BM25, dense, original RRF and token-overlap-filtered RRF.

Run from the repository root. Reuses the existing SciFact loader, tokenizer,
model loader, and RRF implementation. Indexes and embeddings are built once.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from load_scifact import load_scifact, doc_to_text
from bm25_search import tokenize
from dense_retrieval import load_model, MODEL_NAME
from hybrid_search import reciprocal_rank_fusion
from retrieval_metrics import retrieval_metrics


def rank_scores(scores, doc_ids, candidate_k, eligible=None):
    """Stable descending score order; ties use fixed corpus order."""
    order = np.argsort(-scores, kind='stable')
    if eligible is not None:
        order = order[eligible[order]]
    return [(doc_ids[i], float(scores[i])) for i in order[:candidate_k]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['train', 'test'], default='train')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--candidate-k', type=int, default=100)
    parser.add_argument('--rrf-k', type=int, default=60)
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    if args.candidate_k < 10 or args.rrf_k < 0 or args.batch_size < 1:
        parser.error('candidate-k must be >= 10; rrf-k >= 0; batch-size >= 1')
    if args.limit is not None and args.limit < 1:
        parser.error('limit must be positive')

    corpus, queries, qrels = load_scifact(split=args.split)
    doc_ids = list(corpus)
    documents = [doc_to_text(corpus[d]) for d in doc_ids]
    query_ids = [q for q in queries if any(v > 0 for v in qrels[q].values())]
    if args.limit is not None:
        query_ids = query_ids[:args.limit]
    if not query_ids or not documents:
        raise ValueError('No evaluable queries or documents')
    assert all(d in corpus for q in query_ids for d in qrels[q]), 'Unknown qrel document ID'
    print(f'{len(documents)} documents; {len(query_ids)} {args.split} queries', flush=True)

    start = time.perf_counter()
    tokens = [tokenize(doc) for doc in documents]
    bm25 = BM25Okapi(tokens)
    token_sets = [set(t) for t in tokens]
    bm25_build_s = time.perf_counter() - start
    print('BM25 index built.', flush=True)

    model = load_model()
    start = time.perf_counter()
    doc_embeddings = model.encode(documents, batch_size=args.batch_size,
                                  normalize_embeddings=True, convert_to_numpy=True,
                                  show_progress_bar=True)
    dense_build_s = time.perf_counter() - start
    print('Document embeddings built once.', flush=True)

    rows, rankings = [], []
    for number, qid in enumerate(query_ids, 1):
        query = queries[qid]
        start = time.perf_counter()
        qt = tokenize(query)
        bm_scores = bm25.get_scores(qt)
        lexical = rank_scores(bm_scores, doc_ids, args.candidate_k)
        bm_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        qe = model.encode(query, normalize_embeddings=True, convert_to_numpy=True)
        dense = rank_scores(doc_embeddings @ qe, doc_ids, args.candidate_k)
        dense_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        hybrid = reciprocal_rank_fusion([lexical, dense], k=args.rrf_k)
        fusion_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        # Test exact token overlap rather than assuming BM25 > 0 always means a match.
        qset = set(qt)
        eligible = np.array([not qset.isdisjoint(t) for t in token_sets])
        filtered_lexical = rank_scores(bm_scores, doc_ids, args.candidate_k, eligible)
        filtered = reciprocal_rank_fusion([filtered_lexical, dense], k=args.rrf_k)
        filtered_ms = (time.perf_counter() - start) * 1000

        methods = {'BM25': (lexical, bm_ms), 'Dense': (dense, dense_ms),
                   'Hybrid RRF': (hybrid, bm_ms + dense_ms + fusion_ms),
                   'Filtered Hybrid RRF': (filtered, bm_ms + dense_ms + filtered_ms)}
        for name, (ranking, elapsed_ms) in methods.items():
            top10 = ranking[:10]
            ids = [d for d, _ in top10]
            rows.append({'query_id': qid, 'method': name,
                         **retrieval_metrics(ids, qrels[qid]), 'latency_ms': elapsed_ms})
            rankings.append({'query_id': qid, 'query': query, 'method': name,
                             'top10': [{'doc_id': d, 'score': s} for d, s in top10],
                             'relevant_ids': [d for d, v in qrels[qid].items() if v > 0],
                             'lexical_candidates_with_overlap': len(filtered_lexical)})
        if number % 25 == 0 or number == len(query_ids):
            print(f'Evaluated {number}/{len(query_ids)} queries', flush=True)

    suffix = f'{args.split}_smoke{args.limit}' if args.limit else args.split
    out = Path('results')
    out.mkdir(exist_ok=True)
    frame = pd.DataFrame(rows)
    metrics = ['Recall@5', 'Recall@10', 'MRR@10', 'nDCG@10', 'latency_ms']
    summary = frame.groupby('method', sort=False)[metrics].mean()
    frame.to_csv(out / f'scifact_{suffix}_per_query.csv', index=False)
    summary.to_csv(out / f'scifact_{suffix}_summary.csv')
    with (out / f'scifact_{suffix}_rankings.jsonl').open('w') as f:
        for row in rankings:
            f.write(json.dumps(row) + '\n')
    metadata = {**vars(args), 'model': MODEL_NAME, 'device': str(model.device),
                'documents': len(doc_ids), 'queries': len(query_ids),
                'bm25_index_seconds': bm25_build_s, 'dense_encoding_seconds': dense_build_s,
                'latency_definition': 'Mean per-query retrieval time, excluding setup/model load; hybrid estimated by summing measured shared stages',
                'max_seq_length': model.max_seq_length,
                'numpy_version': np.__version__, 'pandas_version': pd.__version__}
    (out / f'scifact_{suffix}_metadata.json').write_text(json.dumps(metadata, indent=2))
    print('\n' + summary.round(4).to_string())


if __name__ == "__main__":
    main()
