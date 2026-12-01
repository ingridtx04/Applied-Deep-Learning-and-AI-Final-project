# Preliminary Comparison of Retrieval Methods

Date: November 30, 2026

## Objective

Compare BM25 lexical retrieval, Transformer-based dense retrieval, and hybrid retrieval using reciprocal rank fusion.

## Experimental Setup

- Corpus: Five synthetic scientific documents.
- Lexical retrieval: BM25Okapi.
- Dense retrieval: all-MiniLM-L6-v2.
- Hybrid retrieval: Reciprocal Rank Fusion (k = 60).
- Candidate documents per retrieval method: 3.
- Number of final retrieved documents: 3.

## Research Hypothesis

Lexical retrieval is expected to perform well when queries contain exact scientific terminology, while dense retrieval may better capture semantic relationships and synonyms. Hybrid retrieval aims to combine these complementary strengths.

## Test Queries

1. Protein palmitoylation.
2. Lipid modification.
3. Protein breakdown.
4. How proteins are transported to membranes.

## Results

To be completed following execution of the comparative retrieval experiment.

## Qualitative Analysis

We will investigate differences in document rankings, particularly for queries that use alternative terminology or natural language descriptions.

## Limitations

The current experiment uses a small synthetic corpus without formal relevance annotations. Consequently, these preliminary results demonstrate retrieval behavior but do not establish comparative retrieval accuracy.

## Next Steps

- Download and preprocess the SciFact dataset.
- Evaluate all retrieval methods using annotated relevance judgments.
- Calculate Recall@K, MRR, and nDCG.
- Investigate differences in retrieval performance across query types.
