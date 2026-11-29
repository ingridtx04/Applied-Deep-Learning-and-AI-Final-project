# Dataset

## SciFact

This project will use the SciFact dataset provided through the BEIR benchmark.

SciFact was originally developed to evaluate scientific claim verification using evidence retrieved from scientific literature. It is suitable for our project because it includes document-level relevance annotations that enable quantitative evaluation of retrieval performance.

## Dataset Structure

The BEIR version of SciFact contains:

- 5,183 scientific research abstracts.
- 300 test queries.
- Relevance annotations linking queries to relevant documents.

The dataset is organized into the following files:

- `corpus.jsonl`: Document IDs, titles, and abstracts.
- `queries.jsonl`: Query IDs and query texts.
- `qrels/test.tsv`: Ground-truth document relevance annotations.

## Data Source

BEIR repository: https://github.com/beir-cellar/beir

SciFact repository: https://github.com/allenai/scifact

## Data Processing Plan

1. Load scientific abstracts and corresponding document IDs.
2. Combine document titles and abstracts for retrieval.
3. Tokenize documents for BM25 retrieval.
4. Generate document embeddings for semantic retrieval.
5. Evaluate all retrieval methods using the same test queries and relevance annotations.

Any hyperparameter selection will be performed separately from the final test evaluation.

## Reference

Wadden et al. (2020). Fact or Fiction: Verifying Scientific Claims. EMNLP 2020.
