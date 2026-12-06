"""Live demo: compare lexical, semantic and hybrid retrieval on SciFact.

Enter a research question (or pick a SciFact test claim) and see the top
results from each retrieval method side by side. For SciFact claims, the
expert-annotated relevant abstracts are highlighted in green.

Run from the repository root:
    streamlit run code/demo_app.py
"""

import html
import json
import re
import time
from pathlib import Path

import numpy as np
import streamlit as st
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from bm25_search import tokenize
from dense_retrieval import MODEL_NAME as MINILM_MODEL
from load_scifact import load_scifact, doc_to_text
from optimize_retrieval import MODEL as BGE_MODEL, PREFIX as BGE_PREFIX, weighted_rrf
from retrieval_metrics import retrieval_metrics

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cache"
CANDIDATE_K = 100  # candidates per method passed to fusion (same as benchmark)

# Tuned hybrid settings were frozen on the TRAIN split by optimize_retrieval.py
try:
    _meta = json.loads((ROOT / "results" / "scifact_bge_metadata.json").read_text())
    TUNED_WEIGHT, TUNED_K = float(_meta["dense_weight"]), int(_meta["rrf_k"])
except (OSError, KeyError, ValueError):
    TUNED_WEIGHT, TUNED_K = 0.75, 10

# Test claims where the methods disagree (from saved benchmark rankings)
EXAMPLES = {
    "Semantic search wins": ["1088", "1140", "1241", "1368"],
    "BM25 wins": ["1363", "674", "3"],
}
FREE_TEXT_EXAMPLES = [
    "Does vitamin E supplementation reduce prostate cancer risk?",
    "How do cells break down damaged proteins?",
    "Heart muscle cells come from which embryonic tissue?",
]


# ---------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading SciFact and building the BM25 index...")
def load_index():
    corpus, queries, qrels = load_scifact(split="test")
    doc_ids = list(corpus)
    documents = [doc_to_text(corpus[d]) for d in doc_ids]
    bm25 = BM25Okapi([tokenize(doc) for doc in documents])
    return corpus, queries, qrels, doc_ids, documents, bm25


@st.cache_resource(show_spinner="Loading embedding model and document embeddings "
                                "(first run encodes 5,183 abstracts; cached afterwards)...")
def load_dense(model_name, _documents):
    model = SentenceTransformer(model_name)
    cache = CACHE_DIR / f"{model_name.replace('/', '__')}.npy"
    if cache.exists():
        embeddings = np.load(cache)
        if embeddings.shape[0] == len(_documents):
            return model, embeddings
    embeddings = model.encode(_documents, batch_size=32, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache, embeddings.astype(np.float32))
    return model, embeddings


# ---------------------------------------------------------------- retrieval
def top_k(scores, doc_ids, k):
    order = np.argsort(-scores, kind="stable")[:k]
    return [(doc_ids[i], float(scores[i])) for i in order]


def run_search(query, show_minilm, show_equal_rrf):
    corpus, queries, qrels, doc_ids, documents, bm25 = load_index()
    results = {}

    t = time.perf_counter()
    bm_scores = bm25.get_scores(tokenize(query))
    lexical = top_k(bm_scores, doc_ids, CANDIDATE_K)
    bm_ms = (time.perf_counter() - t) * 1000
    results["BM25 (keyword)"] = (lexical, bm_ms, "BM25 score",
                                 "No keyword matches" if bm_scores.max() == 0 else None)

    if show_minilm:
        model, emb = load_dense(MINILM_MODEL, documents)
        t = time.perf_counter()
        qe = model.encode(query, normalize_embeddings=True, convert_to_numpy=True)
        results["Dense MiniLM"] = (top_k(emb @ qe, doc_ids, CANDIDATE_K),
                                   (time.perf_counter() - t) * 1000, "cosine", None)

    model, emb = load_dense(BGE_MODEL, documents)
    t = time.perf_counter()
    qe = model.encode(BGE_PREFIX + query, normalize_embeddings=True, convert_to_numpy=True)
    dense = top_k(emb @ qe, doc_ids, CANDIDATE_K)
    bge_ms = (time.perf_counter() - t) * 1000
    results["Dense BGE (semantic)"] = (dense, bge_ms, "cosine", None)

    if show_equal_rrf:
        t = time.perf_counter()
        fused = weighted_rrf(lexical, dense, 0.5, 60)
        results["Hybrid RRF (equal)"] = (fused, bm_ms + bge_ms + (time.perf_counter() - t) * 1000,
                                         "RRF score", None)

    t = time.perf_counter()
    tuned = weighted_rrf(lexical, dense, TUNED_WEIGHT, TUNED_K)
    results["Tuned Hybrid"] = (tuned, bm_ms + bge_ms + (time.perf_counter() - t) * 1000,
                               "RRF score", None)
    return results


# ---------------------------------------------------------------- display
def highlight(text, words):
    """Escape HTML and mark query content words, to show lexical overlap."""
    escaped = html.escape(text)
    if not words:
        return escaped
    pattern = r"\b(" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")\b"
    return re.sub(pattern, r"<mark>\1</mark>", escaped, flags=re.IGNORECASE)


def result_card(rank, doc, score, score_label, relevant, words):
    title = highlight(doc["title"], words)
    snippet = doc["text"][:260] + ("..." if len(doc["text"]) > 260 else "")
    border = "#2e7d32" if relevant else "rgba(128,128,128,0.35)"
    bg = "rgba(46,125,50,0.12)" if relevant else "transparent"
    tag = " &nbsp;✅ <b>relevant</b>" if relevant else ""
    return (
        f"<div style='border:2px solid {border};background:{bg};border-radius:8px;"
        f"padding:8px 10px;margin-bottom:8px;font-size:0.86rem;line-height:1.35'>"
        f"<div style='opacity:0.7;font-size:0.75rem'>#{rank} · {score_label} {score:.3f}{tag}</div>"
        f"<div style='font-weight:600;margin:2px 0 4px'>{title}</div>"
        f"<div style='opacity:0.85'>{highlight(snippet, words)}</div></div>"
    )


def main():
    st.set_page_config(page_title="Beyond Keywords: SciFact search demo", layout="wide")
    st.title("Beyond Keywords: Lexical vs Semantic vs Hybrid Search")
    st.caption("SciFact corpus: 5,183 biomedical abstracts. Highlighted words appear in the query; "
               "green cards are expert-annotated relevant abstracts (SciFact test claims only).")

    corpus, queries, qrels, *_ = load_index()

    with st.sidebar:
        st.header("Query")
        mode = st.radio("Source", ["SciFact test claim", "Type your own"], label_visibility="collapsed")
        if mode == "SciFact test claim":
            options = [(group, qid) for group, ids in EXAMPLES.items() for qid in ids]
            options += [("All test claims", qid) for qid in queries
                        if qid not in {q for ids in EXAMPLES.values() for q in ids}]
            group, qid = st.selectbox(
                "Claim", options,
                format_func=lambda o: f"[{o[0]}] {queries[o[1]][:90]}",
            )
            query, relevant = queries[qid], {d for d, r in qrels[qid].items() if r > 0}
        else:
            example = st.selectbox("Examples", ["(write your own)"] + FREE_TEXT_EXAMPLES)
            query = st.text_area("Question",
                                 value="" if example == "(write your own)" else example,
                                 height=90, placeholder="e.g. protein degradation in neurons")
            relevant = set()

        st.header("Settings")
        top_n = st.slider("Results per method", 3, 10, 5)
        show_minilm = st.checkbox("Add Dense MiniLM (small general model)", value=False)
        show_equal_rrf = st.checkbox("Add equal-weight Hybrid RRF", value=False)
        st.caption(f"Tuned Hybrid = weighted RRF (dense weight {TUNED_WEIGHT}, k = {TUNED_K}), "
                   "settings chosen on the SciFact train split.")

    if not query.strip():
        st.info("Enter a question in the sidebar.")
        return

    st.subheader(f"“{query}”")
    words = {w for w in tokenize(query) if w not in ENGLISH_STOP_WORDS and len(w) > 2}

    if relevant:
        with st.expander(f"Expert-annotated relevant abstract(s): {len(relevant)}"):
            for d in relevant:
                st.markdown(f"**{corpus[d]['title']}**  \n{corpus[d]['text'][:500]}...")

    results = run_search(query, show_minilm, show_equal_rrf)
    columns = st.columns(len(results))

    for col, (name, (ranking, ms, score_label, warning)) in zip(columns, results.items()):
        with col:
            st.markdown(f"#### {name}")
            ids10 = [d for d, _ in ranking[:10]]
            if relevant:
                m = retrieval_metrics(ids10, qrels[qid])
                first = next((i for i, d in enumerate(ids10, 1) if d in relevant), None)
                st.markdown(f"First relevant: **{'#' + str(first) if first else 'not in top 10'}**"
                            f" · nDCG@10 **{m['nDCG@10']:.2f}**")
            st.caption(f"{ms:.0f} ms")
            if warning:
                st.warning(warning + ": ranking is arbitrary.")
            cards = [result_card(r, corpus[d], s, score_label, d in relevant, words)
                     for r, (d, s) in enumerate(ranking[:top_n], 1)]
            st.markdown("".join(cards), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
