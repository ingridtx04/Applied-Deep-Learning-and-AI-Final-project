# Preliminary Comparison of Retrieval Methods

Date: November 30, 2026

## Objective

Compare BM25 lexical retrieval, Transformer-based dense retrieval, and hybrid retrieval using reciprocal rank fusion (RRF).

## Experimental Setup

- Corpus: Five synthetic scientific documents.
- Lexical retrieval: BM25Okapi.
- Dense retrieval: all-MiniLM-L6-v2.
- Hybrid retrieval: Reciprocal Rank Fusion (k = 60).
- Candidate documents per retrieval method: 3.
- Number of final retrieved documents: 3.
- Environment: Google Colab.

## Research Hypothesis

Lexical retrieval is expected to perform well when queries contain exact scientific terminology, while dense retrieval may better capture semantic relationships and synonyms. Hybrid retrieval aims to combine these complementary strengths.

## Document Corpus

| ID | Document |
|---|---|
| D1 | Protein palmitoylation regulates membrane localization. |
| D2 | Protein degradation controls cellular protein abundance. |
| D3 | Neural networks learn contextualized representations. |
| D4 | Lipid modification influences receptor trafficking. |
| D5 | Ubiquitination can regulate protein turnover. |

## Results

| Query | Method | Rank 1 | Rank 2 | Rank 3 |
|---|---|---|---|---|
| Protein palmitoylation | BM25 | D1 (1.3816) | D2 (0.3526) | D5 (0.2636) |
| Protein palmitoylation | Dense | D1 (0.7684) | D2 (0.3649) | D5 (0.3397) |
| Protein palmitoylation | Hybrid | D1 (0.0328) | D2 (0.0323) | D5 (0.0317) |
| Lipid modification | BM25 | D4 (2.2359) | D1 (0.0000) | D2 (0.0000) |
| Lipid modification | Dense | D4 (0.6500) | D1 (0.3275) | D5 (0.2254) |
| Lipid modification | Hybrid | D4 (0.0328) | D1 (0.0323) | D2 (0.0159) |
| Protein breakdown | BM25 | D2 (0.3526) | D1 (0.2636) | D5 (0.2636) |
| Protein breakdown | Dense | D2 (0.6128) | D5 (0.5118) | D1 (0.2780) |
| Protein breakdown | Hybrid | D2 (0.0328) | D1 (0.0320) | D5 (0.0320) |
| How proteins are transported to membranes | BM25 | D1 (0.0000) | D2 (0.0000) | D3 (0.0000) |
| How proteins are transported to membranes | Dense | D1 (0.5484) | D4 (0.4096) | D5 (0.3802) |
| How proteins are transported to membranes | Hybrid | D1 (0.0328) | D2 (0.0161) | D4 (0.0161) |

Scores represent BM25 relevance, cosine similarity, and RRF scores, respectively. Scores from different retrieval methods are not directly comparable.

## Qualitative Analysis

### Exact Keyword Matching

For the query "protein palmitoylation," all three retrieval methods produced identical document rankings. This suggests that lexical retrieval can be effective when relevant documents contain specific query terms.

### Semantic Relationships

For the query "lipid modification," dense retrieval assigned a positive similarity score of 0.3275 to the document discussing protein palmitoylation, whereas BM25 assigned a score of zero. This illustrates the ability of pretrained Transformer embeddings to potentially recognize related scientific concepts without exact lexical overlap.

### Synonym Recognition

For the query "protein breakdown," BM25 assigned identical scores to documents describing protein palmitoylation and protein turnover. In contrast, dense retrieval assigned a higher similarity score to protein turnover (0.5118) than protein palmitoylation (0.2780), reflecting a more biologically meaningful ranking in this example.

### Natural Language Queries

For the query "how proteins are transported to membranes," all BM25 scores were zero due to the absence of exact matching tokens. Dense retrieval identified documents describing membrane localization and receptor trafficking as its two highest-ranked results.

### Limitations of Hybrid Retrieval

The current hybrid retrieval implementation incorporates BM25 candidates even when their original scores are zero. Because RRF considers ranking positions rather than original relevance scores, documents with no lexical matches can receive misleading contributions.

For the natural language query, the hybrid method ranked the protein degradation document ahead of the receptor trafficking document, although their RRF scores were identical.

This observation motivates an additional investigation into whether filtering unmatched lexical candidates before rank fusion improves hybrid retrieval performance.

## Conclusion

The preliminary experiment demonstrates potential complementary strengths of lexical and semantic retrieval. BM25 can effectively identify exact scientific terminology, while dense retrieval can capture some semantic relationships and alternative terminology. However, hybrid retrieval does not necessarily improve rankings when one retrieval method produces uninformative candidates.

## Limitations

The experiment uses a small synthetic corpus and four queries without formal relevance annotations. These results illustrate retrieval behavior but do not establish statistically significant differences or overall retrieval accuracy.

## Next Steps

- Implement lexical candidate filtering before reciprocal rank fusion.
- Compare original and filtered hybrid retrieval.
- Download and preprocess the SciFact dataset.
- Cache document embeddings and construct reusable retrieval indexes.
- Evaluate retrieval performance using Recall@K, MRR, and nDCG.
- Investigate differences across query types.
