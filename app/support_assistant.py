"""Importable support assistant functions using transparent TF-IDF/local stubs."""
from pathlib import Path
import json,re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from guardrails.input_guard import check_input
from guardrails.output_guard import sanitize
ROOT=Path(__file__).resolve().parents[1]
REFUSAL="I don't have information about that. Please contact support."
DOCS=json.loads((ROOT/'data/help_center.json').read_text())
INDEX_TEXT=[f"{d['doc_id']}: {d['text']}" for d in DOCS]
VEC=TfidfVectorizer(token_pattern=r"(?u)\b\w+\b",lowercase=True,ngram_range=(1,2))
MATRIX=VEC.fit_transform(INDEX_TEXT)
DOC_BY_ID={d['doc_id']:d for d in DOCS}
def dense_rank(q):
    v=VEC.transform([q]); sims=cosine_similarity(v,MATRIX)[0]
    return sorted(range(len(DOCS)),key=lambda i:(-sims[i],DOCS[i]['doc_id'])),sims

def bm25_rank(q):
    tok=lambda s: re.findall(r"[a-z0-9]+",s.lower())
    corpus=[tok(s) for s in INDEX_TEXT]; query=tok(q); n=len(corpus); avg=sum(map(len,corpus))/n
    df={t:sum(t in set(doc) for doc in corpus) for t in set(query)}; scores=[]
    for i,doc in enumerate(corpus):
        tf={t:doc.count(t) for t in set(query)}; score=0.0
        for t in set(query):
            if tf[t]:
                idf=np.log(1+(n-df[t]+.5)/(df[t]+.5)); denom=tf[t]+1.5*(1-.75+.75*len(doc)/(avg or 1))
                score+=idf*tf[t]*2.5/denom
        scores.append(score)
    order=sorted([i for i,s in enumerate(scores) if s>0],key=lambda i:(-scores[i],DOCS[i]['doc_id']))
    return order,np.asarray(scores)

def hybrid_rank(q):
    d,_=dense_rank(q); b,_=bm25_rank(q); scores={}
    for rank,i in enumerate(d[:10],1): scores[i]=scores.get(i,0)+1/(60+rank)
    for rank,i in enumerate(b[:10],1): scores[i]=scores.get(i,0)+1/(60+rank)
    return sorted(scores,key=lambda i:(-scores[i],DOCS[i]['doc_id']))
def retrieve(q,top_k=5):
    # Cross-encoder unavailable; the documented fallback is hybrid order unchanged.
    order=hybrid_rank(q)[:top_k]
    return [{**DOCS[i],"score":float(cosine_similarity(VEC.transform([q]),MATRIX[i])[0,0])} for i in order]
def answer(question,threshold=0.30):
    guard=check_input(question)
    if guard['blocked']:
        return {"answer":REFUSAL,"refused":True,"sources":[],"input_guard":guard,"reason":"prompt_injection"}
    order,sims=dense_rank(question); top=float(sims[order[0]]) if order else 0.0
    if top<threshold:
        return {"answer":REFUSAL,"refused":True,"sources":[],"input_guard":guard,"similarity":top,"reason":"similarity_threshold"}
    docs=retrieve(question,top_k=3)
    # Deterministic grounded stub: returns policy text verbatim, not free-form invention.
    best=docs[0] if docs else None
    raw=(f"According to {best['doc_id']}: {best['text']}" if best else "I do not know.")
    return {"answer":sanitize(raw),"refused":False,"sources":[d['doc_id'] for d in docs],"input_guard":guard,"similarity":top,"reason":"answered_from_policy"}
