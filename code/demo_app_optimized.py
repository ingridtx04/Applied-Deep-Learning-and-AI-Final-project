"""Presentation demo: instant benchmark replay + optional live retrieval.
From repo root: streamlit run code/demo_app_optimized.py
Pre-download corpus (titles/abstracts): python code/load_scifact.py
Precompute persistent BGE index: python code/demo_live_engine.py
"""
import html
import json
import re
import time
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / 'results'
CORPUS_FILE = ROOT / 'data' / 'scifact' / 'corpus.jsonl'
REPO = 'https://github.com/ingridtx04/Applied-Deep-Learning-and-AI-Final-project'
PRIMARY = ['BM25', 'Dense BGE', 'Tuned Hybrid BGE RRF']
METHODS = {'BM25': 'BM25 · keyword', 'Dense BGE': 'BGE · semantic',
           'Tuned Hybrid BGE RRF': 'Tuned hybrid', 'Dense MiniLM': 'MiniLM · semantic',
           'Hybrid BGE RRF': 'Equal-weight hybrid'}
SCORE_LABEL = {'BM25': 'BM25', 'Dense BGE': 'cosine', 'Dense MiniLM': 'cosine',
               'Hybrid BGE RRF': 'RRF', 'Tuned Hybrid BGE RRF': 'RRF'}
# Checked against committed BGE top-10 rankings, not invented examples.
EXAMPLES = {'Semantic advantage': '1088', 'Hybrid improves ranking': '269',
            'Exact-term advantage': '674', 'Only hybrid finds evidence': '768',
            'All methods miss evidence': '132'}


def stamp(path):
    return path.stat().st_mtime_ns if path.exists() else 0


@st.cache_data(show_spinner=False)
def read_table(filename, version):
    return pd.read_csv(RESULTS / filename, dtype={'query_id': str})


def table(filename):
    return read_table(filename, stamp(RESULTS / filename))


@st.cache_data(show_spinner=False)
def load_saved(bge_version, mini_version, bge_csv_version, mini_csv_version):
    cases = {}
    for filename, allowed, rename in [
        ('scifact_bge_test_rankings.jsonl', set(PRIMARY + ['Hybrid BGE RRF']), {}),
        ('scifact_test_rankings.jsonl', {'Dense'}, {'Dense':'Dense MiniLM'})]:
        with (RESULTS / filename).open(encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                row = json.loads(line)
                if row['method'] not in allowed: continue
                qid = str(row['query_id'])
                case = cases.setdefault(qid, {'query': row['query'], 'relevant_ids': row['relevant_ids'], 'methods': {}})
                if case['query'] != row['query'] or set(case['relevant_ids']) != set(row['relevant_ids']):
                    raise ValueError(f'Inconsistent saved labels for query {qid}')
                case['methods'][rename.get(row['method'], row['method'])] = {'top10': row['top10']}
    for filename, allowed, rename in [
        ('scifact_bge_test_per_query.csv', set(PRIMARY + ['Hybrid BGE RRF']), {}),
        ('scifact_test_per_query.csv', {'Dense'}, {'Dense':'Dense MiniLM'})]:
        frame = pd.read_csv(RESULTS / filename, dtype={'query_id': str})
        for row in frame.to_dict('records'):
            if row['method'] not in allowed: continue
            method = rename.get(row['method'], row['method'])
            cases[row['query_id']]['methods'][method].update({k: float(row[k]) for k in ['latency_ms','nDCG@10','Recall@10']})
    if len(cases) != 300 or any(set(v['methods']) != set(METHODS) for v in cases.values()):
        raise ValueError('Expected 300 complete benchmark cases; check committed result files')
    return cases


def get_saved():
    return load_saved(*(stamp(RESULTS / f) for f in ['scifact_bge_test_rankings.jsonl','scifact_test_rankings.jsonl','scifact_bge_test_per_query.csv','scifact_test_per_query.csv']))


@st.cache_resource(show_spinner=False)
def local_corpus(version):
    # No network, no embedding model and no BM25 index in replay mode.
    if not version: return {}
    from load_scifact import load_corpus
    return load_corpus(str(CORPUS_FILE.parent))


@st.cache_resource(show_spinner=False)
def live_corpus():
    from demo_live_engine import load_corpus_data, build_bm25
    corpus, ids, docs, fingerprint = load_corpus_data()
    return corpus, ids, docs, fingerprint, build_bm25(docs)


@st.cache_resource(show_spinner=False)
def live_model(name, fingerprint, _docs):
    from demo_live_engine import load_dense
    return load_dense(name, _docs, fingerprint)


def tuned_settings():
    meta = json.loads((RESULTS / 'scifact_bge_metadata.json').read_text())
    return float(meta['dense_weight']), int(meta['rrf_k']), int(meta['candidate_k'])


def first_rank(items, relevant):
    return next((i for i, row in enumerate(items, 1) if str(row['doc_id']) in relevant), None)


def highlighted(text, words):
    if not words: return html.escape(text)
    pattern = re.compile(r'\b(?:' + '|'.join(re.escape(w) for w in sorted(words, key=lambda w:(-len(w),w))) + r')\b', re.I)
    parts, end = [], 0
    for m in pattern.finditer(text):
        parts.extend([html.escape(text[end:m.start()]), '<mark>'+html.escape(m.group())+'</mark>'])
        end = m.end()
    return ''.join(parts) + html.escape(text[end:])


def display_results(query, results, relevant, corpus, methods, top_n, replay, show_full=False):
    st.subheader(query)
    if relevant is not None:
        st.caption('Green = annotated relevant evidence; unmarked documents are not necessarily irrelevant. A claim is not necessarily true.')
        with st.expander(f'Annotated evidence ({len(relevant)} documents)'):
            for doc_id in sorted(relevant):
                doc = corpus.get(doc_id, {})
                st.markdown('**' + doc.get('title', 'Document '+doc_id) + '**')
                if doc.get('text'): st.write(doc['text'])
    else:
        st.caption('Custom query: no benchmark relevance labels. Retrieval is not scientific claim verification.')
    words = {w.lower() for w in re.findall(r'[A-Za-z0-9]+', query) if len(w)>3}
    words -= {'which','that','this','with','from','have','does','were','what','when','into','there','their','more','than','will'}
    # Use the actual top ten for metrics, regardless of display length.
    for batch in [methods[:3], methods[3:]]:
        if not batch: continue
        for col, method in zip(st.columns(len(batch)), batch):
            with col:
                row = results[method]; ranked = row['top10']
                st.markdown('#### '+METHODS[method])
                if relevant is not None:
                    rank = first_rank(ranked, relevant)
                    st.metric('First annotated evidence (top 10)', f'#{rank}' if rank else 'Not found')
                    if replay and 'nDCG@10' in row:
                        st.caption(f"nDCG@10 {row['nDCG@10']:.3f} · Recall@10 {row['Recall@10']:.2f}")
                st.caption(f"{'Recorded benchmark' if replay else 'Live retrieval'}: {row['latency_ms']:.1f} ms (excludes setup)")
                cards = []
                for i, item in enumerate(ranked[:top_n], 1):
                    d = str(item['doc_id']); doc = corpus.get(d, {})
                    title = doc.get('title', 'Document '+d)
                    abstract = doc.get('text', '')
                    snippet = abstract[:280] + ('…' if len(abstract)>280 else '')
                    hit = relevant is not None and d in relevant
                    border = '#2e7d32' if hit else '#8b95a5'
                    tag = ' · <b>Annotated evidence</b>' if hit else ''
                    cards.append(f"<div style='border:1px solid {border};border-left:4px solid {border};border-radius:7px;padding:10px;margin-bottom:8px'>"
                                f"<small>#{i} · {SCORE_LABEL[method]} {item['score']:.4f}{tag}</small><br>"
                                f"<b>{highlighted(title, words)}</b><br><small>{highlighted(snippet, words)}</small></div>")
                st.markdown("".join(cards), unsafe_allow_html=True)
                if show_full:
                    for item in ranked[:top_n]:
                        d = str(item['doc_id']); abstract = corpus.get(d, {}).get('text', '')
                        if abstract:
                            with st.expander(f'Full abstract · {d}'):
                                st.write(abstract)
    st.caption('BM25, cosine and RRF scores use different scales and should not be compared numerically across methods.')


def replay_page():
    st.info('Benchmark replay — displays saved test rankings. No model inference or embedding construction is performed.')
    cases = get_saved()
    top_n = st.slider('Results per method',3,10,5,key='replay_n')
    labels = {qid: label for label,qid in EXAMPLES.items() if qid in cases}
    order = list(labels) + [qid for qid in cases if qid not in labels]
    qid = st.selectbox('Choose an example or any of the 300 test claims',order,
                        format_func=lambda q: f"{labels.get(q,'Test claim')} · {cases[q]['query']}")
    methods = PRIMARY.copy()
    if st.checkbox('Show additional baselines',key='replay_extra'): methods += ['Dense MiniLM','Hybrid BGE RRF']
    if not CORPUS_FILE.exists():
        st.warning('Abstract text is not on this server yet. Saved rankings are available immediately by document ID.')
        if st.button('Download SciFact titles and abstracts (one time)'):
            try:
                from load_scifact import download_scifact
                with st.spinner('Downloading dataset (no model inference)…'): download_scifact()
                st.rerun()
            except Exception as exc: st.error(f'Dataset download failed: {exc}')
    corpus = local_corpus(stamp(CORPUS_FILE))
    case = cases[qid]
    show_full = st.checkbox('Include full abstracts',key='replay_full')
    display_results(case['query'],case['methods'],set(map(str,case['relevant_ids'])),corpus,methods,top_n,True,show_full)


def live_page():
    st.warning('Live search uses actual model inference. The first run may download models or encode the corpus; prewarm before presenting.')
    examples = ['How do cells break down damaged proteins?', 'How does Bcl2 influence tumor progression?', 'Does vitamin E supplementation prevent prostate cancer?']
    if 'live_text' not in st.session_state: st.session_state.live_text=examples[0]
    picked = st.selectbox('Example question', ['(custom query)']+examples)
    if st.button('Use example',disabled=picked=='(custom query)'):
        st.session_state.live_text=picked
    with st.form('live_search_form'):
        query = st.text_area('Scientific question',key='live_text',max_chars=1000)
        extra = st.checkbox('Also compute MiniLM baseline (slower)')
        submitted = st.form_submit_button('Run live search',type='primary')
    if submitted:
        query=query.strip()
        if not query: st.error('Enter a non-empty question.')
        else:
            try:
                from optimize_retrieval import MODEL
                from demo_live_engine import search
                t=time.perf_counter()
                with st.spinner('Preparing corpus and BGE model…'):
                    _, ids, docs, fingerprint, bm25 = live_corpus()
                    bge = live_model(MODEL,fingerprint,docs)
                    mini=None
                    if extra:
                        from dense_retrieval import MODEL_NAME
                        mini=live_model(MODEL_NAME,fingerprint,docs)
                setup=(time.perf_counter()-t)*1000
                w,k,candidate_k=tuned_settings()
                t=time.perf_counter()
                with st.spinner('Searching all methods…'):
                    output, zero = search(query,ids,bm25,bge,w,k,mini,candidate_k)
                search_ms=(time.perf_counter()-t)*1000
                st.session_state.live_result={'query':query,'output':output,'setup_ms':setup,'search_ms':search_ms,'zero':zero,'cache':bge[2]}
            except Exception as exc:
                st.error(f'Live search failed: {exc}. Benchmark replay remains available.')
    result=st.session_state.get('live_result')
    if result:
        st.caption(f"Last successful search · preparation {result['setup_ms']/1000:.2f} s · server search {result['search_ms']:.0f} ms · embedding source when loaded: {result['cache']}")
        if result['zero']: st.warning('BM25 scores are all zero; its ranking is determined by corpus order.')
        top_n=st.slider('Results per method',3,10,5,key='live_n')
        methods=PRIMARY.copy()
        if st.checkbox('Show equal-weight hybrid',key='live_equal'): methods.append('Hybrid BGE RRF')
        if 'Dense MiniLM' in result['output']: methods.append('Dense MiniLM')
        show_full = st.checkbox('Include full abstracts',key='live_full')
        display_results(result['query'],result['output'],None,local_corpus(stamp(CORPUS_FILE)),methods,top_n,False,show_full)


def benchmark_page():
    st.subheader('Benchmark results')
    frame=table('scifact_final_comparison.csv')
    metric=st.selectbox('Evaluation metric',['nDCG@10','Recall@10','Recall@5','MRR@10'])
    st.bar_chart(frame.set_index('method')[metric])
    st.dataframe(frame.round(4),hide_index=True,use_container_width=True)
    st.caption('Mean test scores. Latency excludes setup; runs may use different runtime conditions.')
    st.subheader('Vocabulary gap')
    overlap=table('scifact_test_query_type_summary.csv').set_index('group').reindex(['Low','Medium','High'])
    st.bar_chart(overlap[['BM25','Dense MiniLM','Dense BGE','Tuned Hybrid BGE RRF']])
    st.caption('Retrospective groups based on overlap with annotated relevant abstracts; 100 queries each.')
    st.subheader('Statistical evidence')
    st.dataframe(table('scifact_bge_significance.csv').round(4),hide_index=True,use_container_width=True)
    st.caption('Holm-adjusted comparisons: tuned hybrid improves over original MiniLM hybrid; differences versus BGE dense are not significant at 0.05.')


def main():
    st.set_page_config(page_title='Beyond Keywords | SciFact',layout='wide')
    st.title('Beyond Keywords')
    st.caption('Scientific literature retrieval · STAT UN3108 · Columbia University')
    frame=table('scifact_final_comparison.csv'); best=frame.loc[frame['nDCG@10'].idxmax()]
    for col,(label,val) in zip(st.columns(4),[('Abstracts','5,183'),('Test claims','300'),('Best nDCG@10',f"{best['nDCG@10']:.4f}"),('Best Recall@10',f"{frame['Recall@10'].max():.2%}")]):
        col.metric(label,val)
    with st.sidebar:
        st.header('Explore the system')
        page=st.radio('Mode',['Benchmark replay','Live search','Research results'])
        w,k,_=tuned_settings()
        st.caption(f'Tuned RRF: dense weight {w:.2f}, lexical weight {1-w:.2f}, k={k}; chosen on training data.')
        st.markdown(f'[Source code and data results]({REPO})  \n[BEIR reference paper](https://arxiv.org/abs/2104.08663)  \n[SciFact reference paper](https://aclanthology.org/2020.emnlp-main.609/)')
        st.caption('No API key required. Replay uses saved results; live uses pretrained models.')
    try:
        if page=='Benchmark replay': replay_page()
        elif page=='Live search': live_page()
        else: benchmark_page()
    except Exception as exc:
        st.error(f'Unable to load this view: {exc}')


if __name__=='__main__': main()
