"""Beyond Keywords — live demo.

Compare lexical (BM25), semantic (dense embeddings) and hybrid retrieval on the
SciFact benchmark: search live, see where the expert-labelled paper lands in
each ranking, and explore the full evaluation results.

Run from the repository root:  streamlit run demo/streamlit_app.py
Hosted on Streamlit Community Cloud (no PyTorch: dense models run via fastembed/ONNX).
"""

import html
import json
import random
import re
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from engine_lite import (MODELS, ROOT, build_bm25, encode_documents, encode_query, get_model,
                         load_corpus, load_embeddings, tokenize, weighted_rrf)
from retrieval_metrics import retrieval_metrics

RESULTS = ROOT / "results"
REPO_URL = "https://github.com/ingridtx04/Applied-Deep-Learning-and-AI-Final-project"
CANDIDATE_K = 100

try:
    _meta = json.loads((RESULTS / "scifact_bge_metadata.json").read_text())
    TUNED_W, TUNED_K = float(_meta["dense_weight"]), int(_meta["rrf_k"])
except (OSError, KeyError, ValueError):
    TUNED_W, TUNED_K = 0.75, 10

COLORS = {"BM25": "#E3A21A", "Dense MiniLM": "#BBAEF7", "Dense BGE": "#6D4AFF",
          "Hybrid (equal RRF)": "#CFC9D3", "Tuned Hybrid": "#1D1B2E"}

PRESETS = [
    ("💊 Vitamin E", "1140", "Vocabulary gap: the claim names α-tocopheryl acetate; the paper says vitamin E."),
    ("🩸 Venules", "1363", "Exact anatomy terms: keyword search wins, embeddings miss."),
    ("🧬 Bcl2 silencing", "1088", "Gene name plus paraphrase: BM25 finds nothing in its top 10."),
    ("🎲 Random claim", None, "Any of the 300 SciFact test claims."),
]

# ------------------------------------------------------------------ styling
st.set_page_config(page_title="Beyond Keywords · SciFact search demo", page_icon="🔎", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1500px;}
.stat-strip {display:flex; gap:28px; flex-wrap:wrap; color:#6F6A7D; font-size:0.92rem;
  border-bottom:1px solid #E8E1DC; padding-bottom:10px; margin-bottom:6px;}
.stat-strip b {color:#1D1B2E;}
.rcard {border:2px solid #E8E1DC; border-radius:14px; padding:10px 12px; margin-bottom:10px;
  font-size:0.86rem; line-height:1.38; background:#FFFDFA;}
.rcard.rel {border-color:#2E7D32; background:rgba(46,125,50,0.08);}
.rcard .meta {opacity:0.7; font-size:0.75rem;}
.rcard .title {font-weight:600; margin:2px 0 4px;}
.chip {display:inline-block; padding:1px 8px; margin:3px 4px 0 0; border-radius:999px;
  background:#FCEBBE; color:#5E4100; font-size:0.72rem; font-weight:600;}
.chip.none {background:#EEE8E3; color:#6F6A7D;}
mark {background:#FCEBBE; padding:0 2px; border-radius:3px;}
.method-h {font-weight:700; font-size:1.05rem; margin-bottom:0.2rem;}
.dot {display:inline-block; width:12px; height:12px; border-radius:6px; margin-right:6px; vertical-align:middle;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data
@st.cache_resource(show_spinner="Loading SciFact and the BM25 index…")
def get_index():
    corpus, queries, qrels, doc_ids, documents = load_corpus()
    bm25 = build_bm25(documents)
    doc_tokens = [set(tokenize(d)) for d in documents]
    return corpus, queries, qrels, doc_ids, documents, bm25, doc_tokens


@st.cache_resource(show_spinner="Loading embedding model…")
def get_dense(key):
    _, _, _, doc_ids, documents, _, _ = get_index()
    model = get_model(key)
    emb = load_embeddings(key, doc_ids)
    if emb is None:  # fallback: encode all abstracts here (slow, a few minutes)
        emb = encode_documents(model, documents)
    return model, emb


@st.cache_data
def read_csv(name):
    return pd.read_csv(RESULTS / name, dtype={"query_id": str})


def content_words(text):
    return {w for w in tokenize(text) if w not in ENGLISH_STOP_WORDS and len(w) > 2}


def ranked(scores, doc_ids, k):
    order = np.argsort(-scores, kind="stable")[:k]
    return [(doc_ids[i], float(scores[i])) for i in order]


def full_rank(scores, idx):
    """1-based rank of document idx among all documents."""
    return int((scores > scores[idx]).sum()) + 1


def run_search(query, use_minilm, use_equal):
    corpus, queries, qrels, doc_ids, documents, bm25, _ = get_index()
    out = {}
    t = time.perf_counter()
    bm_scores = bm25.get_scores(tokenize(query))
    lexical = ranked(bm_scores, doc_ids, CANDIDATE_K)
    bm_ms = (time.perf_counter() - t) * 1000
    out["BM25"] = dict(rank=lexical, ms=bm_ms, scores=bm_scores, label="BM25 score",
                       warn="No keyword in the query appears in any abstract." if bm_scores.max() == 0 else None)

    if use_minilm:
        model, emb = get_dense("minilm")
        t = time.perf_counter()
        qe = encode_query(model, "minilm", query)
        s = emb @ qe
        out["Dense MiniLM"] = dict(rank=ranked(s, doc_ids, CANDIDATE_K), ms=(time.perf_counter() - t) * 1000,
                                   scores=s, label="cosine", warn=None)

    model, emb = get_dense("bge")
    t = time.perf_counter()
    qe = encode_query(model, "bge", query)
    bge_scores = emb @ qe
    dense = ranked(bge_scores, doc_ids, CANDIDATE_K)
    bge_ms = (time.perf_counter() - t) * 1000
    out["Dense BGE"] = dict(rank=dense, ms=bge_ms, scores=bge_scores, label="cosine", warn=None)

    if use_equal:
        t = time.perf_counter()
        out["Hybrid (equal RRF)"] = dict(rank=weighted_rrf(lexical, dense, 0.5, 60),
                                         ms=bm_ms + bge_ms + (time.perf_counter() - t) * 1000,
                                         scores=None, label="RRF score", warn=None)
    t = time.perf_counter()
    out["Tuned Hybrid"] = dict(rank=weighted_rrf(lexical, dense, TUNED_W, TUNED_K),
                               ms=bm_ms + bge_ms + (time.perf_counter() - t) * 1000,
                               scores=None, label="RRF score", warn=None)
    return out


def highlight(text, words):
    escaped = html.escape(text)
    if not words:
        return escaped
    pattern = r"\b(" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")\b"
    return re.sub(pattern, r"<mark>\1</mark>", escaped, flags=re.IGNORECASE)


def card(rank, doc, score, label, relevant, qwords, doc_words):
    matched = sorted(qwords & doc_words)
    chips = "".join(f"<span class='chip'>{html.escape(w)}</span>" for w in matched[:8]) or \
        "<span class='chip none'>no shared keywords</span>"
    snippet = doc["text"][:230] + ("…" if len(doc["text"]) > 230 else "")
    tag = " · ✅ <b>relevant</b>" if relevant else ""
    return (f"<div class='rcard{' rel' if relevant else ''}'>"
            f"<div class='meta'>#{rank} · {label} {score:.3f}{tag}</div>"
            f"<div class='title'>{highlight(doc['title'], qwords)}</div>"
            f"<div>{highlight(snippet, qwords)}</div><div>{chips}</div></div>")


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### About this demo")
    st.markdown(
        "Search **5,183 biomedical abstracts** (SciFact) with three retrieval families "
        "and watch where they agree and disagree:\n\n"
        "- 🟡 **BM25**: keyword matching\n"
        "- 🟣 **Dense BGE / MiniLM**: meaning, via sentence embeddings\n"
        "- ⚫ **Tuned Hybrid**: weighted rank fusion of both")
    st.markdown("### Settings")
    top_n = st.slider("Results shown per method", 3, 10, 5)
    use_minilm = st.toggle("Add Dense MiniLM (small model)", value=False,
                           help="The small general model that only ties BM25 in our benchmark.")
    use_equal = st.toggle("Add equal-weight hybrid", value=False,
                          help="Standard RRF with equal weights; worse than BGE alone on SciFact.")
    st.caption(f"Tuned Hybrid = weighted RRF, dense weight {TUNED_W}, k = {TUNED_K}, "
               "chosen on the 809 SciFact train claims only.")
    st.divider()
    st.markdown(f"📂 [Code and results on GitHub]({REPO_URL})  \n"
                f"📊 [Results table (CSV)]({REPO_URL}/blob/main/results/scifact_final_comparison.csv)  \n"
                "📄 BEIR (Thakur et al., 2021) · SciFact (Wadden et al., 2020)")
    st.caption("The demo runs ONNX builds of the same models on a small free server, "
               "so ranks can differ slightly from the benchmark run.")
    st.caption("STAT UN3108 · Ingrid Wu · Jeff Shan")

# ------------------------------------------------------------------ header
st.markdown("## 🔎 Beyond Keywords: lexical vs semantic vs hybrid search")
st.markdown(
    "<div class='stat-strip'><span><b>5,183</b> abstracts</span><span><b>300</b> expert-labelled test claims</span>"
    "<span><b>7</b> retrieval configurations</span><span>nDCG@10 · Recall · MRR</span>"
    "<span>paired bootstrap · Holm</span></div>", unsafe_allow_html=True)

tab_search, tab_results, tab_when = st.tabs(
    ["🔎 Search lab — live retrieval", "📊 Results explorer", "🧪 When does each method win?"])

corpus, queries, qrels, doc_ids, documents, bm25, doc_tokens = get_index()
text_to_qid = {v.strip(): k for k, v in queries.items()}
id_to_idx = {d: i for i, d in enumerate(doc_ids)}

if "query" not in st.session_state:
    st.session_state.query = queries["1140"]

# ------------------------------------------------------------------ tab 1
with tab_search:
    st.markdown(
        "Type a research question or pick an example. Every method searches the same 5,183 abstracts. "
        "For SciFact claims, the **expert-labelled answer is outlined in green**, and the strip below shows "
        "**where that paper lands in each ranking**. Yellow words are shared with the query: that is all BM25 can see.")

    cols = st.columns(len(PRESETS))
    for col, (label, qid, help_text) in zip(cols, PRESETS):
        if col.button(label, help=help_text, use_container_width=True):
            st.session_state.query = queries[qid] if qid else queries[random.choice(list(queries))]

    with st.expander("…or choose any of the 300 SciFact test claims"):
        pick = st.selectbox("Claim", ["—"] + sorted(queries.values()), label_visibility="collapsed")
        if pick != "—" and st.button("Use this claim"):
            st.session_state.query = pick

    query = st.text_area("Query", key="query", height=80, label_visibility="collapsed")

    if query.strip():
        qid = text_to_qid.get(query.strip())
        relevant = {d for d, r in qrels[qid].items() if r > 0} if qid else set()
        qwords = content_words(query)
        res = run_search(query, use_minilm, use_equal)

        if relevant:
            st.markdown("##### Where does the expert-labelled paper land?")
            gold_idx = [id_to_idx[d] for d in relevant]
            mcols = st.columns(len(res))
            for mc, (name, r) in zip(mcols, res.items()):
                if r["scores"] is not None:
                    best = min(full_rank(r["scores"], i) for i in gold_idx)
                    shown = f"#{best:,}"
                else:
                    pos = [i for i, (d, _) in enumerate(r["rank"], 1) if d in relevant]
                    best = min(pos) if pos else None
                    shown = f"#{best}" if best else "> 100"
                ids10 = [d for d, _ in r["rank"][:10]]
                ndcg = retrieval_metrics(ids10, qrels[qid])["nDCG@10"]
                mc.metric(name, shown, f"nDCG@10 {ndcg:.2f}", delta_color="off",
                          help="Rank of the best-placed labelled paper among all 5,183 abstracts "
                               "(hybrids: among the fused top-100 candidates).")
        else:
            st.info("Free-text question: no expert labels, so judge the results yourself.", icon="💡")

        top_bm = {d for d, _ in res["BM25"]["rank"][:10]}
        top_bge = {d for d, _ in res["Dense BGE"]["rank"][:10]}
        st.caption(f"BM25 and Dense BGE share **{len(top_bm & top_bge)} of 10** papers in their top 10, "
                   "so the two methods often “think” differently.")

        rcols = st.columns(len(res))
        for rc, (name, r) in zip(rcols, res.items()):
            with rc:
                st.markdown(f"<div class='method-h'><span class='dot' style='background:{COLORS[name]}'></span>"
                            f"{name}</div>", unsafe_allow_html=True)
                st.caption(f"{r['ms']:.0f} ms")
                if r["warn"]:
                    st.warning(r["warn"])
                html_cards = "".join(
                    card(i, corpus[d], s, r["label"], d in relevant, qwords, doc_tokens[id_to_idx[d]])
                    for i, (d, s) in enumerate(r["rank"][:top_n], 1))
                st.markdown(html_cards, unsafe_allow_html=True)

        if relevant:
            with st.expander(f"Show the expert-labelled paper{'s' if len(relevant) > 1 else ''}"):
                for d in relevant:
                    st.markdown(f"**{corpus[d]['title']}**")
                    st.write(corpus[d]["text"][:900] + "…")

# ------------------------------------------------------------------ tab 2
with tab_results:
    st.markdown("All seven configurations on the **300 SciFact test claims**. "
                "Dashed line: the BEIR paper’s BM25 result (0.665), which we reproduce within 0.013.")
    fc = read_csv("scifact_final_comparison.csv")
    fc = fc[fc["method"] != "Filtered Hybrid MiniLM"]
    metric = st.radio("Metric", ["nDCG@10", "Recall@10", "MRR@10", "Recall@5"], horizontal=True)
    palette = {"BM25": "#E3A21A", "Dense MiniLM": "#BBAEF7", "Dense BGE": "#6D4AFF",
               "Tuned Hybrid BGE RRF": "#1D1B2E"}
    fc["color"] = fc["method"].map(palette).fillna("#CFC9D3")
    chart = alt.Chart(fc).mark_bar(cornerRadiusEnd=6).encode(
        x=alt.X(f"{metric}:Q", scale=alt.Scale(zero=False, domain=[fc[metric].min() - 0.08, fc[metric].max() + 0.03])),
        y=alt.Y("method:N", sort="-x", title=None),
        color=alt.Color("color:N", scale=None),
        tooltip=["method", alt.Tooltip(f"{metric}:Q", format=".3f"), alt.Tooltip("latency_ms:Q", format=".0f")])
    labels = chart.mark_text(align="left", dx=6, fontWeight="bold").encode(text=alt.Text(f"{metric}:Q", format=".3f"))
    layers = chart + labels
    if metric == "nDCG@10":
        layers += alt.Chart(pd.DataFrame({"x": [0.665]})).mark_rule(strokeDash=[6, 4], color="#8F5B00").encode(x="x:Q")
    st.altair_chart(layers.properties(height=320), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Full table")
        st.dataframe(fc.drop(columns="color").set_index("method").round(3), use_container_width=True)
    with c2:
        st.markdown("##### Is the gap real? Paired bootstrap, nDCG@10")
        sig = read_csv("scifact_test_significance.csv")
        sig = sig[sig["metric"] == "nDCG@10"][["comparison", "diff_A_minus_B", "ci95_low", "ci95_high", "p_value"]]
        bge = read_csv("scifact_bge_significance.csv")
        bge = bge[bge["Metric"] == "nDCG@10"]
        bge = pd.DataFrame({"comparison": "Tuned Hybrid BGE vs " + bge["Baseline"],
                            "diff_A_minus_B": bge["Mean improvement"], "ci95_low": bge["CI lower"],
                            "ci95_high": bge["CI upper"], "p_value": bge["Holm adjusted p"]})
        table = pd.concat([sig, bge]).rename(columns={"diff_A_minus_B": "difference", "ci95_low": "95% CI low",
                                                      "ci95_high": "95% CI high", "p_value": "p"})
        table["significant"] = np.where(table["p"] < 0.05, "yes", "no")
        st.dataframe(table.set_index("comparison").round(3), use_container_width=True)
        st.caption("Rows comparing the tuned hybrid use Holm-adjusted p-values.")

# ------------------------------------------------------------------ tab 3
with tab_when:
    st.markdown("We split the 300 claims into three equal groups by **word overlap**: the share of a claim’s "
                "content words that appear in its labelled abstract. Low overlap = the vocabulary gap.")
    qs = read_csv("scifact_test_query_type_summary.csv")
    methods = ["BM25", "Dense MiniLM", "Dense BGE", "Tuned Hybrid BGE RRF"]
    long = qs.melt(id_vars="group", value_vars=methods, var_name="method", value_name="nDCG@10")
    bars = alt.Chart(long).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("group:N", sort=["Low", "Medium", "High"], title="Word overlap group"),
        xOffset=alt.XOffset("method:N", sort=methods),
        y=alt.Y("nDCG@10:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("method:N", sort=methods,
                        scale=alt.Scale(domain=methods, range=["#E3A21A", "#BBAEF7", "#6D4AFF", "#1D1B2E"])),
        tooltip=["group", "method", alt.Tooltip("nDCG@10:Q", format=".2f")])
    st.altair_chart(bars.properties(height=340), use_container_width=True)
    k1, k2, k3 = st.columns(3)
    k1.metric("Low overlap · BM25", "0.26", "BGE 0.49", delta_color="off")
    k2.metric("High overlap · BM25", "0.92", "BGE 0.92", delta_color="off")
    k3.metric("MiniLM vs BM25 per claim", "71 vs 71", "158 ties", delta_color="off")

    st.markdown("##### Browse the claims in a group")
    pq = read_csv("scifact_test_query_type_per_query.csv")
    grp = st.radio("Group", ["Low", "Medium", "High"], horizontal=True)
    view = pq[pq["group"] == grp][["query", "overlap"] + methods].sort_values("overlap")
    st.dataframe(view.rename(columns={"Tuned Hybrid BGE RRF": "Tuned Hybrid"}).round(2),
                 use_container_width=True, hide_index=True, height=320)
    st.caption("Copy any claim into the Search lab to see the rankings live. "
               "Overlap uses the labelled abstract, so it explains results rather than routing queries.")
