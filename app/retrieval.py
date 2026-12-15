"""Corpus, embeddings and the persisted Chroma collection for the help-centre policies."""
import json
import os

import numpy as np

DOCS_PATH = "data/help_center.json"
CHROMA_PATH = "chroma_store"
COLLECTION = "help_center"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_docs(path=DOCS_PATH):
    return json.load(open(path, encoding="utf-8"))


def index_string(doc):
    """What every retriever and the guardrail index: '<doc_id>: <text>'."""
    return f"{doc['doc_id']}: {doc['text']}"


def category_of(doc_id):
    return doc_id.split("-")[1]            # ZPOL-RF-01 -> RF


class Embedder:
    """Sentence embeddings with normalised output; the same model embeds documents and queries.
    Falls back to TF-IDF cosine vectors (labelled in `name`) if the model cannot be downloaded."""

    def __init__(self, fit_texts):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(EMBED_MODEL)
            self.name, self.kind = EMBED_MODEL, "dense"
        except Exception as e:                                   # network blocked or package missing
            from sklearn.feature_extraction.text import TfidfVectorizer
            print(f"WARNING: sentence-transformer unavailable ({type(e).__name__}); using TF-IDF stand-in")
            self.model = TfidfVectorizer(token_pattern=r"[a-z0-9]+").fit(fit_texts)
            self.name, self.kind = "TF-IDF (dense stand-in)", "tfidf"

    def encode(self, texts):
        if self.kind == "dense":
            v = self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        else:
            v = self.model.transform(list(texts)).toarray()
            v = v / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-12)
        return np.asarray(v, dtype=np.float64)


def get_client(path=CHROMA_PATH):
    import chromadb
    return chromadb.PersistentClient(path=path)


def build_collection(docs, embedder, path=CHROMA_PATH):
    """(Re)create a persisted collection that uses cosine distance. Returns (collection, vectors)."""
    os.makedirs(path, exist_ok=True)
    client = get_client(path)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    try:
        col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
    except Exception:                                            # older Chroma versions
        col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    texts = [index_string(d) for d in docs]
    vecs = embedder.encode(texts)
    col.add(ids=[d["doc_id"] for d in docs], embeddings=vecs.tolist(), documents=texts,
            metadatas=[{"category": category_of(d["doc_id"])} for d in docs])
    return col, vecs


def query(col, embedder, question, n=3, category=None):
    """Dense query. Returns [(doc_id, similarity)] where similarity = 1 - cosine distance."""
    kw = {"where": {"category": category}} if category else {}
    r = col.query(query_embeddings=embedder.encode([question]).tolist(), n_results=n, **kw)
    return [(i, 1 - d) for i, d in zip(r["ids"][0], r["distances"][0])]
