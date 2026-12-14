"""Rebuild the persisted cosine retrieval index from help_center.json.
Uses ChromaDB when installed; otherwise writes the documented local TF-IDF fallback.
"""
from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from app.support_assistant import DOCS,INDEX_TEXT,VEC,MATRIX
out=ROOT/'vector_store'; out.mkdir(exist_ok=True)
try:
    import chromadb
    client=chromadb.PersistentClient(path=str(out/'chroma'))
    try: client.delete_collection('zomato_policy')
    except Exception: pass
    collection=client.create_collection(name='zomato_policy',metadata={'hnsw:space':'cosine'})
    embeddings=MATRIX.toarray().astype(float).tolist()
    collection.add(ids=[d['doc_id'] for d in DOCS],documents=INDEX_TEXT,embeddings=embeddings,
        metadatas=[{'category':d['doc_id'].split('-')[1]} for d in DOCS])
    assert collection.count()==len(DOCS)
    filtered=collection.query(query_texts=None,query_embeddings=[VEC.transform(['refund cancelled order']).toarray()[0].tolist()],
        n_results=10,where={'category':'RF'})
    print(f'Chroma cosine collection rebuilt: count={collection.count()}')
    print('Metadata-filtered RF query:',filtered['ids'][0])
except ImportError:
    np.save(out/'tfidf_matrix.npy',MATRIX.toarray())
    (out/'documents.json').write_text(json.dumps([{'id':d['doc_id'],'text':t,'category':d['doc_id'].split('-')[1]} for d,t in zip(DOCS,INDEX_TEXT)],indent=2))
    import pickle
    with open(out/'tfidf_vectorizer.pkl','wb') as f: pickle.dump(VEC,f)
    print(f'ChromaDB unavailable; local TF-IDF fallback rebuilt: count={len(DOCS)}; dimension={MATRIX.shape[1]}; vectors L2-normalised')
    print('Metadata-filtered RF query:',[d['doc_id'] for d in DOCS if d['doc_id'].split('-')[1]=='RF'])
