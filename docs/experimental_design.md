# Experimental Design

## Objective

Evaluate the effectiveness of lexical, semantic, and hybrid retrieval methods for scientific literature search.

## Experimental Groups

| Group | Retrieval Method | Description |
|---|---|---|
| Baseline | BM25 | Keyword-based document ranking |
| Experiment 1 | Dense Retrieval | Transformer embeddings and cosine similarity |
| Experiment 2 | Hybrid Retrieval | Reciprocal rank fusion of BM25 and dense retrieval |

## Independent Variable

Retrieval algorithm.

## Dependent Variables

- Recall@5
- Recall@10
- MRR@10
- nDCG@10
- Retrieval latency

## Controlled Variables

- Document corpus
- Test queries
- Ground-truth relevance annotations
- Number of retrieved documents
- Hardware environment

## Proposed Models and Tools

- BM25: rank-bm25
- Semantic embeddings: sentence-transformers/all-MiniLM-L6-v2
- Similarity: cosine similarity
- Hybrid retrieval: reciprocal rank fusion
- Evaluation: Python, NumPy, pandas
- Visualization: Matplotlib
- Interactive demonstration: Streamlit

## Additional Experiments

Investigate whether retrieval performance differs between queries containing specialized scientific terminology and queries with less direct lexical overlap with relevant documents.

## Statistical Analysis

Compare retrieval metrics across identical test queries. Where appropriate, use paired bootstrap confidence intervals to assess differences between retrieval methods.

## Potential Limitations

- Pretrained embedding models may not fully capture specialized scientific terminology.
- SciFact queries may not represent all real-world literature search behavior.
- Results from a single dataset may not generalize to other scientific domains.
- Retrieval relevance does not necessarily indicate the scientific validity of a document.
