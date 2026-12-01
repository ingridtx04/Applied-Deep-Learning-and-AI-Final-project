"""Per-query information retrieval metrics using document IDs."""
import math


def retrieval_metrics(ranked_ids, judgments):
    """Return Recall@5/10, MRR@10, and nDCG@10 for one query."""
    relevant = {doc_id for doc_id, grade in judgments.items() if grade > 0}
    if not relevant:
        raise ValueError('Query has no positively judged documents')
    if len(ranked_ids) != len(set(ranked_ids)):
        raise ValueError('Ranking contains duplicate document IDs')

    def recall(k):
        return len(relevant.intersection(ranked_ids[:k])) / len(relevant)

    def dcg(grades):
        return sum((2 ** grade - 1) / math.log2(rank + 1)
                   for rank, grade in enumerate(grades, 1))

    top10 = ranked_ids[:10]
    rr = next((1 / rank for rank, doc_id in enumerate(top10, 1)
               if doc_id in relevant), 0.0)
    actual = dcg([max(0, judgments.get(doc_id, 0)) for doc_id in top10])
    ideal = dcg(sorted((judgments[d] for d in relevant), reverse=True)[:10])
    return {'Recall@5': recall(5), 'Recall@10': recall(10),
            'MRR@10': rr, 'nDCG@10': actual / ideal}


if __name__ == '__main__':
    judgments = {'A': 1, 'B': 1}
    perfect = retrieval_metrics(['A', 'B', 'C'], judgments)
    assert all(value == 1.0 for value in perfect.values())
    partial = retrieval_metrics(['C', 'A'], judgments)
    assert partial['Recall@5'] == 0.5
    assert partial['MRR@10'] == 0.5
    assert abs(partial['nDCG@10'] - (1 / math.log2(3)) / (1 + 1 / math.log2(3))) < 1e-12
    assert all(value == 0.0 for value in retrieval_metrics(['C'], judgments).values())
    print('Metric sanity checks passed.')
