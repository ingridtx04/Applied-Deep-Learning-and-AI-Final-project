"""Analyze saved SciFact top-10 rankings without rerunning retrieval.

Run from repository root: python code/analyze_retrieval_errors.py
Hit@10 means at least one annotated relevant document is retrieved.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

METHODS = ('BM25', 'Dense', 'Hybrid RRF', 'Filtered Hybrid RRF')


def first_relevant_rank(record):
    relevant = set(record['relevant_ids'])
    return next((i for i, doc in enumerate(record['top10'], 1)
                 if doc['doc_id'] in relevant), None)


def analyze(records, candidate_k):
    by_query = {}
    for rec in records:
        key = str(rec['query_id'])
        group = by_query.setdefault(key, {})
        method = rec['method']
        if method not in METHODS or method in group:
            raise ValueError(f'Unexpected or duplicate method: {key}, {method}')
        group[method] = rec
    if not by_query:
        raise ValueError('No ranking records')
    patterns = Counter()
    candidate_counts = Counter()
    rows = []
    for qid, group in by_query.items():
        if set(group) != set(METHODS):
            raise ValueError(f'Missing method for query {qid}')
        a, b, h, f = [group[m] for m in METHODS]
        if any(r['query'] != h['query'] or set(r['relevant_ids']) != set(h['relevant_ids'])
               for r in group.values()):
            raise ValueError(f'Inconsistent query or qrels: {qid}')
        ranks = [first_relevant_rank(r) for r in (a, b, h, f)]
        pattern = ''.join('1' if rank is not None else '0' for rank in ranks[:3])
        patterns[pattern] += 1
        n_candidates = h['lexical_candidates_with_overlap']
        candidate_counts[n_candidates] += 1
        rank_changed = [d['doc_id'] for d in h['top10']] != [d['doc_id'] for d in f['top10']]
        scores_or_ranks_changed = h['top10'] != f['top10']
        rows.append(dict(query_id=qid, query=h['query'],
                         relevant_ids=';'.join(h['relevant_ids']),
                         bm25_first_rank=ranks[0], dense_first_rank=ranks[1],
                         hybrid_first_rank=ranks[2], filtered_first_rank=ranks[3],
                         hit_pattern=pattern,
                         filtered_candidate_count=n_candidates,
                         filtered_top10_changed=rank_changed,
                         filtered_scores_or_ranks_changed=scores_or_ranks_changed))
    n = len(rows)
    pattern_rows = []
    for i in range(8):
        p = f'{i:03b}'
        pattern_rows.append(dict(hit_pattern=p, bm25_hit=int(p[0]),
                                 dense_hit=int(p[1]), hybrid_hit=int(p[2]),
                                 queries=patterns[p], fraction=patterns[p]/n))
    diagnostics = dict(
        queries=n, candidate_k=candidate_k,
        filtered_candidate_count_histogram=dict(sorted(candidate_counts.items())),
        queries_with_full_filtered_candidate_pool=candidate_counts[candidate_k],
        queries_with_changed_top10=sum(r['filtered_top10_changed'] for r in rows),
        queries_with_changed_top10_scores_or_ranks=sum(r['filtered_scores_or_ranks_changed'] for r in rows),
        hybrid_recovers_both_baseline_misses=patterns['001'],
        hybrid_misses_both_baseline_hits=patterns['110'],
        hybrid_loses_single_baseline_hit=patterns['100']+patterns['010'],
        all_three_miss=patterns['000'],
        hit_pattern_definition='BM25, Dense, Hybrid; 1=at least one annotated relevant document in top 10',
        limitation='Saved rankings contain top 10 only, not complete original candidate pools.'
    )
    return pd.DataFrame(rows), pd.DataFrame(pattern_rows), diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='results/scifact_test_rankings.jsonl')
    parser.add_argument('--metadata', default='results/scifact_test_metadata.json')
    parser.add_argument('--output-dir', default='results')
    args = parser.parse_args()
    metadata = json.loads(Path(args.metadata).read_text())
    records = [json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()]
    cases, patterns, diagnostics = analyze(records, metadata['candidate_k'])
    if diagnostics['queries'] != metadata['queries']:
        raise ValueError('Query count does not match metadata')
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cases.to_csv(out / 'scifact_test_error_cases.csv', index=False)
    patterns.to_csv(out / 'scifact_test_error_patterns.csv', index=False)
    (out / 'scifact_test_filter_diagnostics.json').write_text(json.dumps(diagnostics, indent=2)+'\n')
    print(patterns.to_string(index=False))
    print('\n' + json.dumps(diagnostics, indent=2))
    print(f'\nSaved three analysis files in {out}')


if __name__ == '__main__':
    main()
