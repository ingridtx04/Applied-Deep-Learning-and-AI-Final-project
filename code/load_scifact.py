"""Download and load the SciFact dataset from the BEIR benchmark.

Returns three objects in the standard BEIR format:
    corpus  : {doc_id: {"title": str, "text": str}}
    queries : {query_id: str}
    qrels   : {query_id: {doc_id: relevance}}

Usage:
    from load_scifact import load_scifact
    corpus, queries, qrels = load_scifact(split="test")
"""

import csv
import json
import os
import urllib.request
import zipfile

SCIFACT_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/"
    "thakur/BEIR/datasets/scifact.zip"
)

# Default location: <repo>/data/scifact (raw data is git-ignored)
DEFAULT_DATA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "data"
)


def download_scifact(data_dir=DEFAULT_DATA_DIR):
    """Download and unzip SciFact into data_dir if not already present."""
    dataset_dir = os.path.join(data_dir, "scifact")

    if os.path.exists(os.path.join(dataset_dir, "corpus.jsonl")):
        return dataset_dir

    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, "scifact.zip")

    print(f"Downloading SciFact from {SCIFACT_URL} ...")
    urllib.request.urlretrieve(SCIFACT_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)

    os.remove(zip_path)
    print(f"Saved to {dataset_dir}")
    return dataset_dir


def load_corpus(dataset_dir):
    """Load scientific abstracts: {doc_id: {"title": ..., "text": ...}}."""
    corpus = {}
    with open(os.path.join(dataset_dir, "corpus.jsonl"), encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            corpus[str(doc["_id"])] = {
                "title": doc.get("title", ""),
                "text": doc.get("text", ""),
            }
    return corpus


def load_queries(dataset_dir):
    """Load all queries (scientific claims): {query_id: text}."""
    queries = {}
    with open(os.path.join(dataset_dir, "queries.jsonl"), encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            queries[str(q["_id"])] = q["text"]
    return queries


def load_qrels(dataset_dir, split="test"):
    """Load relevance judgments: {query_id: {doc_id: relevance}}."""
    qrels = {}
    path = os.path.join(dataset_dir, "qrels", f"{split}.tsv")
    with open(path, encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # skip header: query-id, corpus-id, score
        for query_id, doc_id, score in reader:
            qrels.setdefault(str(query_id), {})[str(doc_id)] = int(score)
    return qrels


def load_scifact(split="test", data_dir=DEFAULT_DATA_DIR):
    """Download (if needed) and load SciFact for one split.

    Only queries that have relevance judgments in the chosen split
    are returned, so every query can be evaluated.
    """
    dataset_dir = download_scifact(data_dir)

    corpus = load_corpus(dataset_dir)
    all_queries = load_queries(dataset_dir)
    qrels = load_qrels(dataset_dir, split)

    queries = {qid: all_queries[qid] for qid in qrels if qid in all_queries}

    return corpus, queries, qrels


def doc_to_text(doc):
    """Combine title and abstract into one string for retrieval."""
    return (doc["title"] + ". " + doc["text"]).strip()


if __name__ == "__main__":

    corpus, queries, qrels = load_scifact(split="test")

    n_rel = [len(docs) for docs in qrels.values()]

    print("\n===== SciFact (BEIR) test split =====")
    print(f"Documents in corpus:      {len(corpus)}")
    print(f"Test queries:             {len(queries)}")
    print(f"Relevance judgments:      {sum(n_rel)}")
    print(f"Avg relevant docs/query:  {sum(n_rel) / len(n_rel):.2f}")
    print(f"Max relevant docs/query:  {max(n_rel)}")

    # Show one example query with its relevant abstract
    qid = next(iter(queries))
    print("\n===== Example =====")
    print(f"Query [{qid}]: {queries[qid]}")
    for doc_id in qrels[qid]:
        print(f"\nRelevant doc [{doc_id}]: {doc_to_text(corpus[doc_id])[:300]}...")
