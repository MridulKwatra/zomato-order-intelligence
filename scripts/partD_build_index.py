"""Part D task 2: build the persisted cosine Chroma collection from help_center.json.
Run: PYTHONPATH=. python scripts/partD_build_index.py"""
import numpy as np
import pandas as pd

from app.chunking import recursive_split
from app.retrieval import (CHROMA_PATH, COLLECTION, Embedder, build_collection, category_of, index_string,
                           load_docs, query)
from src.report_sections import update_section
from src.reporting import md_table

np.random.seed(42)
REPORT, TITLE = "reports/partD_support_assistant.md", "# Part D: support assistant"

docs = load_docs()
texts = [index_string(d) for d in docs]
assert len(docs) == 18 and all(t.startswith(d["doc_id"] + ": ") for t, d in zip(texts, docs))

emb = Embedder(texts)
col, vecs = build_collection(docs, emb)
dim = vecs.shape[1]
norms = np.linalg.norm(vecs, axis=1)
assert vecs.shape == (18, dim) and np.abs(norms - 1).max() < 1e-6, np.abs(norms - 1).max()
if emb.kind == "dense":
    assert dim == 384, dim
print(f"embedding: {emb.name}; vectors {vecs.shape}; largest |norm - 1| = {np.abs(norms - 1).max():.2e}")

# the collection really uses cosine distance: Chroma's distance must equal 1 - cosine similarity
r = col.query(query_embeddings=[vecs[0].tolist()], n_results=3)
for i, dist in zip(r["ids"][0], r["distances"][0]):
    j = [d["doc_id"] for d in docs].index(i)
    assert abs(dist - (1 - float(vecs[0] @ vecs[j]))) < 1e-4, (i, dist)
print("Chroma distances equal 1 - cosine similarity (cosine collection confirmed)")

# lengths and chunking
max_text = max(len(d["text"]) for d in docs)
max_idx = max(len(t) for t in texts)
chunks_text = [len(recursive_split(d["text"], 300)) for d in docs]
chunks_idx = [len(recursive_split(t, 300)) for t in texts]
assert max_text == 130 and max_idx == 142, (max_text, max_idx)
assert all(c == 1 for c in chunks_text + chunks_idx)
print(f"longest policy text {max_text} chars, longest indexed string {max_idx} chars; all 18 documents are one chunk at size 300")

count = col.count()
assert count == 18
demo_q = "How long are gift cards valid?"
filt = query(col, emb, demo_q, n=3, category="RF")
unfilt = query(col, emb, demo_q, n=3)
assert all(category_of(i) == "RF" for i, _ in filt)
print("collection count:", count)
print("filtered (RF only):", [(i, round(s, 4)) for i, s in filt])
print("unfiltered:", [(i, round(s, 4)) for i, s in unfilt])

lookup = {d["doc_id"]: d["text"] for d in docs}
tab = pd.DataFrame([{"rank": k + 1, "doc_id": i, "similarity": s, "text": lookup[i]} for k, (i, s) in enumerate(filt)])
body = f"""## Task 2: retrieval index

Corpus: {len(docs)} policy documents from `data/help_center.json`, each indexed as the string `<doc_id>: <text>` (for example `{texts[0]}`). Embedding model: `{emb.name}`, normalised embeddings, the same model for documents and queries. Asserted: vector dimension {dim}, and every vector has unit length (largest deviation {np.abs(norms - 1).max():.1e}, limit 1e-6).

**Chunking.** Longest policy text: **{max_text}** characters; longest indexed string: **{max_idx}** characters. A recursive character splitter with chunk size 300 leaves all {len(docs)} documents as a single chunk, in both forms, so one document is one chunk. Each policy is one self-contained rule, so splitting it would separate a condition from its time limit or amount and could only damage retrieval.

**Store.** Persisted ChromaDB collection `{COLLECTION}` in `{CHROMA_PATH}/` (listed in `.gitignore`; rebuilt by `scripts/partD_build_index.py`), created with cosine distance; similarity = 1 - distance. Verified by checking that Chroma's distance equals 1 minus the cosine similarity computed by hand. Metadata: `category` = the two letters after `ZPOL-`. Collection count: **{count}**.

**Metadata-filtered query** (only refund policies, `where={{"category": "RF"}}`) for "{demo_q}":

{md_table(tab)}"""
update_section(REPORT, "index", body, TITLE)
print("report section written: index")
