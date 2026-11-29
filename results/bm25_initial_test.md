# Initial BM25 Retrieval Experiment

Date: November 29, 2026

## Objective

Validate the initial implementation of BM25 keyword-based retrieval using a small synthetic scientific document corpus.

## Experimental Setup

- Algorithm: BM25Okapi
- Library: rank-bm25
- Environment: Google Colab
- Corpus size: 5 example documents
- Query: "protein palmitoylation"

## Results

| Rank | Document | BM25 Score |
|---|---|---:|
| 1 | Protein palmitoylation regulates membrane localization. | 1.3816 |
| 2 | Protein degradation controls cellular protein abundance. | 0.3526 |
| 3 | Ubiquitination can regulate protein turnover. | 0.2636 |

## Analysis

BM25 successfully ranked the document containing both query terms first. Documents containing only the term "protein" received lower scores.

However, the document "Lipid modification influences receptor trafficking" was not retrieved among the top three results despite its biological relevance to the query. This demonstrates a potential limitation of lexical retrieval when related scientific concepts are expressed using different terminology.

## Conclusion

The initial BM25 implementation successfully executed and produced interpretable document rankings. This establishes a functional prototype for subsequent comparison with semantic and hybrid retrieval methods.

## Limitations

The experiment uses a small synthetic corpus and does not establish retrieval performance on real scientific literature.

## Next Steps

- Download and preprocess the SciFact dataset.
- Apply BM25 to real scientific abstracts.
- Implement Transformer-based semantic retrieval.
- Compare lexical, semantic, and hybrid retrieval performance.
