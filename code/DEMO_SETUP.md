# Optimized live demo

Place `demo_app_optimized.py`, `demo_live_engine.py`, and `test_demo_smoke.py` in `code/`. Keep the original `demo_app.py` intact until the new app is tested. The optimized application reads the existing committed benchmark results; it does not overwrite them.

## Setup from the repository root

```bash
pip install -r requirements.txt
python code/test_demo_smoke.py
python code/load_scifact.py
streamlit run code/demo_app_optimized.py --server.port 8502 --server.headless true
```

The default **Benchmark replay** page reads saved top-ten rankings and per-query scores for 300 test claims, without neural model inference. Download the corpus once before the session if you want titles and abstracts instead of document IDs. The **Research results** page uses committed CSV files. Select **Live search**, enter a question, and click **Run live search** to execute real retrieval. Changing the number of displayed results or showing full abstracts does not rerun retrieval. Custom queries have no relevance labels.

## Optional live prewarm (recommended before presenting)

```bash
python code/demo_live_engine.py
# optional: also cache MiniLM
python code/demo_live_engine.py --minilm
```

The first command may need to download the BGE model and encode all 5,183 abstracts. Use a GPU if available. It writes a new fingerprinted embedding cache under the existing ignored `data/cache/` path. A separate Streamlit process must still load the model into memory, so run one actual live search in the app before class. Keep that runtime alive. Never upload the raw dataset or model caches to GitHub just to avoid a first-run delay.

## Presentation test

1. Open replay; choose **Semantic advantage** (query 1088). BM25 misses in the top ten; BGE and tuned hybrid rank annotated evidence first.
2. Choose **Hybrid improves ranking** (269). First annotated ranks: BM25 #2, BGE #2, tuned hybrid #1.
3. Choose **Exact-term advantage** (674). First annotated ranks: BM25 #1, BGE misses, tuned hybrid #9.
4. Open **Live search**; submit a custom query after prewarming. Repeat once and record server-side preparation and search times. Adjust results per method; no new search should be triggered.
5. Open **Research results**. Check plots and the Holm-adjusted significance table.
6. If using a Cloudflare tunnel, compare local and tunneled loading. Keep a screenshot or screen recording as backup. Recorded benchmark latencies are not current browser response times.

## Validation status

Python syntax and offline smoke tests passed (synthetic records and mock retrieval). The existing GitHub ranking files were separately checked for 300 complete five-method replay cases. A real Streamlit session, network download, model inference, tunnel speed and browser rendering still need to be tested in the team's deployment environment.
