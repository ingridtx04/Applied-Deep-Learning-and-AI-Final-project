"""Compare BGE with the existing SciFact baselines; tune weighted RRF on train only.
Run from repository root: python code/optimize_retrieval.py --batch-size 16
Outputs use a separate scifact_bge_* prefix and do not overwrite old results.
"""
import argparse
import json
import time
from pathlib import Path

MODEL = 'BAAI/bge-base-en-v1.5'
PREFIX = 'Represent this sentence for searching relevant passages: '
WEIGHTS = (0.25, 0.5, 0.75)
RRF_KS = (10, 30, 60)
METRICS = ['Recall@5', 'Recall@10', 'MRR@10', 'nDCG@10']


def weighted_rrf(lexical, dense, dense_weight=0.5, k=60):
    """Fuse rankings; half weights reproduce equal-weight RRF ordering."""
    if not 0 <= dense_weight <= 1 or k < 0:
        raise ValueError('dense_weight must be in [0,1] and k >= 0')
    scores = {}
    for ranking, weight in [(lexical, 1 - dense_weight), (dense, dense_weight)]:
        if weight == 0:
            continue
        for rank, (doc_id, _) in enumerate(ranking, 1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


def main():
    import numpy as np
    import pandas as pd
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    from load_scifact import load_scifact, doc_to_text
    from bm25_search import tokenize
    from retrieval_metrics import retrieval_metrics
    from benchmark_scifact import rank_scores

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--candidate-k', type=int, default=100)
    parser.add_argument('--limit', type=int, default=None,
                        help='Smoke test only: limit each split; uses separate output names')
    args = parser.parse_args()
    if args.batch_size < 1 or args.candidate_k < 10 or (args.limit is not None and args.limit < 1):
        parser.error('batch-size >= 1, candidate-k >= 10, limit >= 1')
    out = Path('results')
    out.mkdir(exist_ok=True)
    tag = 'scifact_bge' if args.limit is None else f'scifact_bge_smoke{args.limit}'

    corpus, train_queries, train_qrels = load_scifact(split='train')
    doc_ids = list(corpus)
    documents = [doc_to_text(corpus[d]) for d in doc_ids]
    print(f'Corpus: {len(documents)} documents', flush=True)
    start = time.perf_counter()
    bm25 = BM25Okapi([tokenize(doc) for doc in documents])
    bm25_build_s = time.perf_counter() - start
    model = SentenceTransformer(MODEL)
    start = time.perf_counter()
    embeddings = model.encode(documents, batch_size=args.batch_size,
                              normalize_embeddings=True, convert_to_numpy=True,
                              show_progress_bar=True)
    dense_build_s = time.perf_counter() - start
    print(f'BGE index ready on {model.device}', flush=True)

    def candidates(queries, qrels, split):
        ids = [q for q in queries if any(v > 0 for v in qrels[q].values())]
        if args.limit is not None:
            ids = ids[:args.limit]
        if not ids:
            raise ValueError(f'No evaluable {split} queries')
        for n, qid in enumerate(ids, 1):
            query = queries[qid]
            t = time.perf_counter()
            lexical = rank_scores(bm25.get_scores(tokenize(query)), doc_ids, args.candidate_k)
            bm_ms = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            qe = model.encode(PREFIX + query, normalize_embeddings=True, convert_to_numpy=True)
            dense = rank_scores(embeddings @ qe, doc_ids, args.candidate_k)
            dense_ms = (time.perf_counter() - t) * 1000
            if n % 25 == 0 or n == len(ids):
                print(f'{split}: {n}/{len(ids)} queries', flush=True)
            yield qid, query, lexical, dense, bm_ms, dense_ms

    # Choose settings using TRAIN relevance labels only.
    grid = [(w, k) for w in WEIGHTS for k in RRF_KS]
    train_rows = []
    for qid, _, lexical, dense, _, _ in candidates(train_queries, train_qrels, 'train'):
        for w, k in grid:
            ids = [d for d, _ in weighted_rrf(lexical, dense, w, k)[:10]]
            train_rows.append({'dense_weight': w, 'rrf_k': k,
                               **retrieval_metrics(ids, train_qrels[qid])})
    train_frame = pd.DataFrame(train_rows)
    tuning = train_frame.groupby(['dense_weight', 'rrf_k'], as_index=False)[METRICS].mean()
    # Recall@10 is primary; nDCG@10 breaks ties; prefer baseline-like settings if still tied.
    tuning['weight_distance'] = (tuning['dense_weight'] - 0.5).abs()
    tuning = tuning.sort_values(['Recall@10', 'nDCG@10', 'weight_distance', 'rrf_k'],
                                ascending=[False, False, True, False], kind='stable').drop(columns='weight_distance')
    tuning.to_csv(out / f'{tag}_train_tuning.csv', index=False)
    best = tuning.iloc[0]
    w, k = float(best['dense_weight']), int(best['rrf_k'])
    print('\nTRAIN grid:\n' + tuning.round(4).to_string(index=False), flush=True)
    print(f'Frozen setting: dense_weight={w}; rrf_k={k}', flush=True)

    # Evaluate the frozen setting on TEST. Do not tune based on this output.
    test_corpus, test_queries, test_qrels = load_scifact(split='test')
    if test_corpus != corpus:
        raise ValueError('Train and test corpora differ')
    rows, rankings = [], []
    for qid, query, lexical, dense, bm_ms, dense_ms in candidates(test_queries, test_qrels, 'test'):
        t = time.perf_counter()
        equal = weighted_rrf(lexical, dense, 0.5, 60)
        equal_ms = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        tuned = weighted_rrf(lexical, dense, w, k)
        tuned_ms = (time.perf_counter() - t) * 1000
        methods = [('BM25', lexical, bm_ms), ('Dense BGE', dense, dense_ms),
                   ('Hybrid BGE RRF', equal, bm_ms + dense_ms + equal_ms),
                   ('Tuned Hybrid BGE RRF', tuned, bm_ms + dense_ms + tuned_ms)]
        for name, ranking, elapsed in methods:
            top = ranking[:10]
            rows.append({'query_id': qid, 'method': name,
                         **retrieval_metrics([d for d, _ in top], test_qrels[qid]),
                         'latency_ms': elapsed})
            rankings.append({'query_id': qid, 'query': query, 'method': name,
                             'top10': [{'doc_id': d, 'score': s} for d, s in top],
                             'relevant_ids': [d for d, v in test_qrels[qid].items() if v > 0]})
    frame = pd.DataFrame(rows)
    summary = frame.groupby('method', sort=False)[METRICS + ['latency_ms']].mean()
    frame.to_csv(out / f'{tag}_test_per_query.csv', index=False)
    summary.to_csv(out / f'{tag}_test_summary.csv')
    with (out / f'{tag}_test_rankings.jsonl').open('w', encoding='utf-8') as f:
        for row in rankings:
            f.write(json.dumps(row) + '\n')
    metadata = {**vars(args), 'model': MODEL, 'query_prefix': PREFIX,
                'device': str(model.device), 'max_seq_length': model.max_seq_length,
                'documents': len(doc_ids), 'train_queries': len(train_frame) // len(grid),
                'test_queries': frame['query_id'].nunique(), 'dense_weight': w, 'rrf_k': k,
                'selection_metric': 'train Recall@10; tie-break train nDCG@10 then baseline-like settings',
                'bm25_index_seconds': bm25_build_s, 'dense_encoding_seconds': dense_build_s,
                'latency_definition': 'Mean per-query retrieval time excluding setup; hybrid sums shared stages',
                'numpy_version': np.__version__, 'pandas_version': pd.__version__}
    (out / f'{tag}_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('\nTEST results:\n' + summary.round(4).to_string())


if __name__ == '__main__':
    main()
