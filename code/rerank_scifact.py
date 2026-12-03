"""Evaluate a fixed cross-encoder reranking stage on SciFact.
Run from repository root after the full BGE optimization benchmark.
Smoke runs have separate outputs; no test-label tuning is performed.
"""
import argparse
import json
import time
from pathlib import Path

from optimize_retrieval import MODEL, PREFIX, METRICS, weighted_rrf

RERANKER = 'BAAI/bge-reranker-base'
DEPTH = 50


def rerank_candidates(candidates, scores):
    """Stable descending order; preserve initial order for ties."""
    if len(candidates) != len(scores):
        raise ValueError('Candidate/score count mismatch')
    return sorted(zip(candidates, map(float, scores)), key=lambda p: -p[1])


def main():
    import numpy as np
    import pandas as pd
    import torch
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer, CrossEncoder
    from load_scifact import load_scifact, doc_to_text
    from bm25_search import tokenize
    from benchmark_scifact import rank_scores
    from retrieval_metrics import retrieval_metrics

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error('batch-size and limit must be positive')
    out = Path('results')
    meta = json.loads((out / 'scifact_bge_metadata.json').read_text())
    if meta['limit'] is not None or meta['model'] != MODEL or meta['query_prefix'] != PREFIX:
        raise ValueError('Expected metadata from the full BGE optimization run')
    w, k, candidate_k = meta['dense_weight'], meta['rrf_k'], meta['candidate_k']
    if candidate_k < DEPTH:
        raise ValueError('Candidate pool must be at least 50')
    corpus, queries, qrels = load_scifact(split='test')
    doc_ids = list(corpus)
    documents = [doc_to_text(corpus[d]) for d in doc_ids]
    texts = dict(zip(doc_ids, documents))
    query_ids = [q for q in queries if any(v > 0 for v in qrels[q].values())]
    if args.limit is not None:
        query_ids = query_ids[:args.limit]
    if not query_ids or len(documents) != meta['documents']:
        raise ValueError('Dataset does not match expected benchmark')
    if args.limit is None and len(query_ids) != meta['test_queries']:
        raise ValueError('Test query count differs from previous run')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'{len(doc_ids)} documents; {len(query_ids)} queries; device={device}', flush=True)
    t = time.perf_counter()
    bm25 = BM25Okapi([tokenize(d) for d in documents])
    bm25_build_s = time.perf_counter() - t
    encoder = SentenceTransformer(MODEL, device=device)
    encoder.max_seq_length = meta['max_seq_length']
    t = time.perf_counter()
    embeddings = encoder.encode(documents, batch_size=args.batch_size,
                                normalize_embeddings=True, convert_to_numpy=True,
                                show_progress_bar=True)
    embedding_s = time.perf_counter() - t
    cross = CrossEncoder(RERANKER, max_length=512, device=device)

    # Compare regenerated baseline to the previously saved top-ten ranking.
    previous = {}
    with (out / 'scifact_bge_test_rankings.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            if row['method'] == 'Tuned Hybrid BGE RRF':
                previous[str(row['query_id'])] = [str(x['doc_id']) for x in row['top10']]
    if not all(str(q) in previous for q in query_ids):
        raise ValueError('Missing previously saved test rankings')

    rows, ranking_rows, candidate_rows = [], [], []
    for i, qid in enumerate(query_ids, 1):
        query = queries[qid]
        start = time.perf_counter()
        lexical = rank_scores(bm25.get_scores(tokenize(query)), doc_ids, candidate_k)
        qe = encoder.encode(PREFIX + query, normalize_embeddings=True, convert_to_numpy=True)
        dense = rank_scores(embeddings @ qe, doc_ids, candidate_k)
        fused = weighted_rrf(lexical, dense, w, k)
        base_ms = (time.perf_counter() - start) * 1000
        candidates = [d for d, _ in fused[:DEPTH]]
        relevant = {d for d, grade in qrels[qid].items() if grade > 0}
        candidate_rows.append({'query_id': qid, 'candidate_recall_at_50': len(relevant & set(candidates)) / len(relevant),
                               'matches_previous_top10': [str(d) for d in candidates[:10]] == previous[str(qid)]})
        start = time.perf_counter()
        scores = np.asarray(cross.predict([(query, texts[d]) for d in candidates],
                                          batch_size=args.batch_size,
                                          show_progress_bar=False)).reshape(-1)
        if not np.isfinite(scores).all():
            raise ValueError('Non-finite cross-encoder scores')
        reranked = rerank_candidates(candidates, scores)
        rerank_ms = (time.perf_counter() - start) * 1000
        for name, ranking, ms in [('Tuned Hybrid BGE RRF', fused, base_ms),
                                  ('Cross-Encoder Rerank', reranked, base_ms + rerank_ms)]:
            top = ranking[:10]
            rows.append({'query_id': qid, 'method': name,
                         **retrieval_metrics([d for d, _ in top], qrels[qid]), 'latency_ms': ms})
            ranking_rows.append({'query_id': qid, 'query': query, 'method': name,
                                 'top10': [{'doc_id': d, 'score': s} for d, s in top],
                                 'relevant_ids': sorted(relevant)})
        if i % 10 == 0 or i == len(query_ids):
            print(f'Test: {i}/{len(query_ids)} queries', flush=True)
    tag = 'scifact_rerank' if args.limit is None else f'scifact_rerank_smoke{args.limit}'
    frame = pd.DataFrame(rows)
    candidates_df = pd.DataFrame(candidate_rows)
    summary = frame.groupby('method', sort=False)[METRICS + ['latency_ms']].mean()
    frame.to_csv(out / f'{tag}_test_per_query.csv', index=False)
    summary.to_csv(out / f'{tag}_test_summary.csv')
    candidates_df.to_csv(out / f'{tag}_candidate_diagnostics.csv', index=False)
    with (out / f'{tag}_test_rankings.jsonl').open('w') as f:
        for row in ranking_rows:
            f.write(json.dumps(row) + '\n')
    diagnostics = {'candidate_recall_at_50': float(candidates_df['candidate_recall_at_50'].mean()),
                   'previous_top10_match_rate': float(candidates_df['matches_previous_top10'].mean())}
    metadata = {**vars(args), 'model': MODEL, 'query_prefix': PREFIX, 'reranker': RERANKER,
                'reranker_max_length': 512, 'rerank_depth': DEPTH, 'dense_weight': w,
                'rrf_k': k, 'candidate_k': candidate_k, 'device': device,
                'documents': len(doc_ids), 'test_queries': len(query_ids),
                'bm25_build_seconds': bm25_build_s, 'embedding_seconds': embedding_s,
                'latency_definition': 'Measured per query including retrieval and reranking; excludes setup',
                **diagnostics}
    (out / f'{tag}_metadata.json').write_text(json.dumps(metadata, indent=2))
    print('\n' + summary.round(4).to_string())
    print('\nCandidate Recall@50:', diagnostics['candidate_recall_at_50'])
    print('Previous baseline top10 match rate:', diagnostics['previous_top10_match_rate'])


if __name__ == '__main__':
    main()
