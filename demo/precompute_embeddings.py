"""Pre-compute abstract embeddings for the hosted demo (run once, e.g. in Colab).

    pip install fastembed rank-bm25
    python demo/precompute_embeddings.py

Writes demo/embeddings/{bge,minilm}.npy (float16) and doc_ids.json.
"""

import json
import time

import numpy as np

from engine_lite import EMB_DIR, MODELS, encode_documents, get_model, load_corpus

if __name__ == "__main__":
    corpus, queries, qrels, doc_ids, documents = load_corpus()
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    (EMB_DIR / "doc_ids.json").write_text(json.dumps(doc_ids))
    for key in MODELS:
        t = time.time()
        emb = encode_documents(get_model(key), documents)
        np.save(EMB_DIR / f"{key}.npy", emb.astype(np.float16))
        print(f"{key}: {emb.shape} in {time.time() - t:.0f}s")
    print("Saved to", EMB_DIR)
