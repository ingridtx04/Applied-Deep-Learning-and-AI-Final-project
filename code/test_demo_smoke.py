"""Offline smoke tests for replay parsing, highlighting and live fusion.
Run from directory containing the optimized demo files (or repository code/).
Uses synthetic data, no model downloads or Streamlit runtime required.
"""
import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent

def load_file(name):
    spec=importlib.util.spec_from_file_location(name,HERE/(name+'.py'))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_replay():
    fake=types.SimpleNamespace(cache_data=lambda **kw: lambda f:f,
                               cache_resource=lambda **kw: lambda f:f)
    with patch.dict(sys.modules,{'streamlit':fake}):
        app=load_file('demo_app_optimized')
    with tempfile.TemporaryDirectory() as td:
        app.RESULTS=Path(td)
        for tag, methods in [('scifact_bge_test',app.PRIMARY+['Hybrid BGE RRF']),('scifact_test',['Dense'])]:
            rankings=[]; metrics=[]
            for i in range(300):
                for method in methods:
                    rankings.append({'query_id':str(i),'query':f'Claim {i}','method':method,'relevant_ids':['a'],
                                     'top10':[{'doc_id':'a','score':0.5}]})
                    metrics.append({'query_id':str(i),'method':method,'latency_ms':12,'nDCG@10':1,'Recall@10':1})
            (app.RESULTS/(tag+'_rankings.jsonl')).write_text('\n'.join(map(json.dumps,rankings)))
            pd.DataFrame(metrics).to_csv(app.RESULTS/(tag+'_per_query.csv'),index=False)
        cases=app.get_saved()
        assert len(cases)==300 and set(cases['0']['methods'])==set(app.METHODS)
        assert cases['0']['methods']['Dense MiniLM']['nDCG@10']==1
        assert app.first_rank(cases['0']['methods']['BM25']['top10'],{'a'})==1
        assert app.first_rank([],{'a'}) is None
        assert app.highlighted('<script> protein & protein',{'protein'})=='&lt;script&gt; <mark>protein</mark> &amp; <mark>protein</mark>'


def test_live():
    engine=load_file('demo_live_engine')
    def weighted_rrf(lexical,dense,w,k):
        s={}
        for rows,weight in [(lexical,1-w),(dense,w)]:
            for rank,(d,_) in enumerate(rows,1): s[d]=s.get(d,0)+weight/(k+rank)
        return sorted(s.items(),key=lambda p:-p[1])
    bm25=types.SimpleNamespace(get_scores=lambda q:np.array([2.,1.,0.]))
    model=types.SimpleNamespace(encode=lambda *a,**kw:np.array([1.,0.]))
    resource=(model,np.array([[0.,1.],[1.,0.],[.5,.5]]),'fake')
    with patch.dict(sys.modules,{'bm25_search':types.SimpleNamespace(tokenize=lambda q:q.split()),
                               'optimize_retrieval':types.SimpleNamespace(PREFIX='prefix ',weighted_rrf=weighted_rrf)}):
        out, zero=engine.search('test',['a','b','c'],bm25,resource,.75,10)
    assert not zero
    assert out['BM25']['top10'][0]['doc_id']=='a'
    assert out['Dense BGE']['top10'][0]['doc_id']=='b'
    assert out['Tuned Hybrid BGE RRF']['top10'][0]['doc_id']=='b'
    assert set(out)=={'BM25','Dense BGE','Hybrid BGE RRF','Tuned Hybrid BGE RRF'}

if __name__=='__main__':
    test_replay(); test_live(); print('Offline synthetic smoke tests passed.')
