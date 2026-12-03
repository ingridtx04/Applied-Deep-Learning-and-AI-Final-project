# SciFact Benchmark: Results and Error Analysis

Date: December 2, 2026

## Objective

Investigate whether hybrid retrieval improves scientific literature retrieval compared with individual lexical and semantic retrieval methods, and determine whether lexical candidate filtering further improves hybrid retrieval.

## Main Quantitative Results

| Method | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.7284 | 0.7740 | 0.6186 | 0.6519 |
| Dense | 0.7413 | 0.7883 | 0.6068 | 0.6484 |
| Hybrid RRF | 0.7539 | 0.7992 | 0.6542 | 0.6849 |
| Filtered Hybrid RRF | 0.7539 | 0.7992 | 0.6542 | 0.6849 |

Hybrid retrieval achieved the highest aggregate scores across all four evaluation metrics.

## Statistical Analysis

Paired bootstrap analysis with 10,000 resamples indicated that hybrid retrieval improved MRR@10 and nDCG@10 relative to both BM25 and dense retrieval at an unadjusted significance threshold of 0.05.

However, the improvements in Recall@10 were not statistically significant at this threshold. These findings suggest that hybrid retrieval primarily improves ranking quality, with less conclusive evidence for improved recall.

The reported bootstrap p-values are approximate and have not been adjusted for multiple comparisons.

## Filtered Hybrid Retrieval

Lexical candidate filtering did not improve aggregate retrieval performance. Further inspection of all 300 test queries revealed:

- All 300 queries retained a full pool of 100 eligible lexical candidates.
- The original and filtered hybrid methods produced identical top-ten document rankings and RRF scores for every test query.
- Mean retrieval latency increased from 48.03 ms to 52.36 ms, representing approximately 9.0% additional computational overhead.

These observations suggest that lexical candidate filtering is redundant for final top-ten retrieval under the current experimental conditions. However, the complete intermediate candidate lists were not saved, preventing direct comparison of all top-100 candidates.

## Query-Level Error Analysis

Success was defined as retrieving at least one annotated relevant document within the top ten results.

| BM25 | Dense | Hybrid | Number of Queries |
|---|---|---|---:|
| Success | Success | Success | 217 |
| Success | Failure | Success | 17 |
| Failure | Success | Success | 5 |
| Failure | Failure | Success | 5 |
| Success | Failure | Failure | 5 |
| Failure | Success | Failure | 18 |
| Success | Success | Failure | 0 |
| Failure | Failure | Failure | 33 |

Hybrid retrieval successfully recovered five queries for which both individual retrieval methods failed. However, it also failed on 23 queries for which one individual method succeeded.

Therefore, the aggregate advantages of hybrid retrieval do not guarantee improved performance for every individual query.

## Limitations

- Evaluation was performed on a single scientific retrieval benchmark.
- SciFact queries are scientific claims rather than general literature search questions.
- The general-purpose MiniLM embedding model may not fully capture specialized biomedical terminology.
- Dense retrieval uses a maximum sequence length of 256 tokens, which may truncate longer scientific abstracts.
- Statistical comparisons have not been adjusted for multiple testing.
- Retrieval latency excludes index construction and model loading.

## Conclusion

Combining lexical and semantic retrieval through reciprocal rank fusion improved aggregate retrieval performance on SciFact, particularly ranking quality. Additional lexical candidate filtering did not improve the final results under the tested conditions and introduced computational overhead.

The query-level analysis demonstrates that hybrid retrieval provides complementary benefits but also introduces trade-offs, motivating further investigation into query-dependent retrieval strategies.
