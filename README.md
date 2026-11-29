# Beyond Keywords: Comparing Lexical, Semantic, and Hybrid Retrieval for Scientific Literature Search

STAT UN3108 — Applied Deep Learning and AI  
Columbia University | Fall 2026

## Introduction

Efficient retrieval of relevant scientific literature is essential for academic research. Traditional keyword-based search methods rely on lexical overlap between queries and documents, which may limit their ability to retrieve relevant literature when different terminology is used. Transformer-based embedding models provide an alternative approach by capturing semantic relationships between queries and documents.

This project investigates the effectiveness of lexical, semantic, and hybrid retrieval methods for scientific literature search.

## Research Questions

1. How does semantic retrieval perform compared with traditional keyword-based retrieval?
2. Can hybrid retrieval combine the advantages of lexical and semantic search?
3. Under what circumstances does each retrieval method perform better?

## Hypothesis

Semantic retrieval may outperform lexical retrieval when queries and relevant documents use different terminology. However, lexical retrieval may be more effective for queries containing specific scientific terms. Hybrid retrieval may improve overall retrieval performance by combining these complementary signals.

## Reference Paper and Chosen Result

Our project is inspired by Thakur et al. (2021), *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*.

We aim to investigate the relative retrieval performance of lexical and dense retrieval methods on the SciFact benchmark and extend this comparison to hybrid retrieval.

## Methodology

We plan to compare three retrieval approaches:

- **Lexical retrieval:** BM25 keyword-based search.
- **Semantic retrieval:** Pretrained Transformer embeddings with cosine similarity.
- **Hybrid retrieval:** Combining lexical and semantic rankings using reciprocal rank fusion.

All methods will be evaluated using the same document corpus and test queries.

## Dataset

We will use the SciFact dataset from the BEIR benchmark, which contains scientific claims, research abstracts, and relevance annotations.

## Evaluation Metrics

- Recall@5 and Recall@10
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (nDCG@10)
- Retrieval latency

We will also conduct qualitative error analysis to identify the strengths and limitations of each retrieval method.

## Repository Structure

- `code/`: Retrieval algorithms and evaluation scripts.
- `data/`: Dataset documentation and preparation instructions.
- `results/`: Experimental results, figures, and tables.
- `poster/`: Final presentation materials.
- `report/`: Final project report.
- `docs/`: Experimental design and research notes.

## Reproduction Steps

Detailed installation instructions and execution commands will be added as implementation progresses.

## Results and Insights

Experiments are currently in development. Quantitative results and qualitative analysis will be added after evaluation.

## Live Demo

We plan to develop an interactive interface that displays scientific literature retrieved by each search method for the same input query.

## Conclusion

Pending experimental evaluation.

## References

1. Thakur et al. (2021). BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models. https://arxiv.org/abs/2104.08663
2. Wadden et al. (2020). Fact or Fiction: Verifying Scientific Claims. https://aclanthology.org/2020.emnlp-main.609/

## Acknowledgements

This project is conducted as part of STAT UN3108: Applied Deep Learning and AI at Columbia University. AI-assisted development tools used throughout the project will be documented and acknowledged.
