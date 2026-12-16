"""The four retrievers: (a) dense, (b) BM25, (c) hybrid with reciprocal rank fusion, (d) hybrid + cross-encoder."""
import math
import re
from collections import Counter

from app.retrieval import Embedder, build_collection, index_string, load_docs, query

TOKEN = re.compile(r"[a-z0-9]+")
RRF_K = 60
CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
NAMES = {"a": "dense", "b": "bm25", "c": "hybrid", "d": "hybrid+rerank"}


def tokenize(text):
    return TOKEN.findall(text.lower())          # ZPOL-GC-04 -> zpol, gc, 04


class BM25:
    """Okapi BM25 (k1 = 1.5, b = 0.75): term frequency, inverse document frequency, length normalisation."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(t)) for t in texts]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / len(texts)
        n = len(texts)
        df = Counter(t for c in self.tf for t in c)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, q):
        out = []
        for tf, dl in zip(self.tf, self.len):
            s = 0.0
            for t in tokenize(q):
                if t in tf:
                    s += self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * dl / self.avg))
            out.append(s)
        return out


class Retrievers:
    def __init__(self):
        self.docs = load_docs()
        self.ids = [d["doc_id"] for d in self.docs]
        self.texts = [index_string(d) for d in self.docs]
        self.text_of = dict(zip(self.ids, self.texts))
        self.emb = Embedder(self.texts)
        self.col, self.vecs = build_collection(self.docs, self.emb)
        self.bm25 = BM25(self.texts)
        self.cross, self.cross_name = None, None
        try:
            from sentence_transformers import CrossEncoder
            self.cross, self.cross_name = CrossEncoder(CROSS_ENCODER), CROSS_ENCODER
        except Exception as e:
            print(f"WARNING: cross-encoder unavailable ({type(e).__name__}); re-ranked row (d) will equal row (c)")

    # (a) dense: cosine similarity from the Chroma collection (similarity = 1 - distance)
    def dense(self, q, n=10):
        return query(self.col, self.emb, q, n=n)

    # (b) BM25: only documents with a positive score
    def bm25_rank(self, q, n=10):
        sc = self.bm25.scores(q)
        order = sorted((i for i, s in enumerate(sc) if s > 0), key=lambda i: (-sc[i], i))[:n]
        return [(self.ids[i], sc[i]) for i in order]

    # (c) hybrid: reciprocal rank fusion of the two top-10 lists, k = 60
    def hybrid(self, q, n=10):
        score = {}
        for ranking in (self.dense(q, 10), self.bm25_rank(q, 10)):
            for r, (doc_id, _) in enumerate(ranking, start=1):
                score[doc_id] = score.get(doc_id, 0.0) + 1.0 / (RRF_K + r)
        order = sorted(score, key=lambda d: (-score[d], self.ids.index(d)))[:n]
        return [(d, score[d]) for d in order]

    # (d) hybrid top 10 re-ordered by a cross-encoder
    def rerank(self, q, n=10):
        cand = self.hybrid(q, 10)
        if self.cross is None:
            return cand[:n]
        s = self.cross.predict([(q, self.text_of[d]) for d, _ in cand])
        order = sorted(range(len(cand)), key=lambda i: (-float(s[i]), i))
        return [(cand[i][0], float(s[i])) for i in order][:n]

    def retrieve(self, name, q, n=10):
        return {"dense": self.dense, "bm25": self.bm25_rank, "hybrid": self.hybrid,
                "hybrid+rerank": self.rerank}[name](q, n)
