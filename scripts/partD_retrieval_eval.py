"""Part D task 3: four retrievers over the 16 golden questions (rank table, Hit Rate at 3, MRR, failure candidates).
Run: PYTHONPATH=. python scripts/partD_retrieval_eval.py"""
import json
import os

import numpy as np
import pandas as pd

from app.retrievers import NAMES, RRF_K, Retrievers, tokenize
from src.report_sections import update_section
from src.reporting import md_table

np.random.seed(42)
os.makedirs("experiments", exist_ok=True)
REPORT, TITLE = "reports/partD_support_assistant.md", "# Part D: support assistant"

golden = json.load(open("data/golden_set.json"))
assert len(golden) == 16
R = Retrievers()
order = ["dense", "bm25", "hybrid", "hybrid+rerank"]
ranks = {n: [] for n in order}
for g in golden:
    for n in order:
        ids = [d for d, _ in R.retrieve(n, g["question"], 10)]
        ranks[n].append(ids.index(g["expected_doc_id"]) + 1 if g["expected_doc_id"] in ids else None)

table = pd.DataFrame({"#": range(1, 17), "question": [g["question"] for g in golden],
                      "expected": [g["expected_doc_id"] for g in golden]})
for n, label in zip(order, "abcd"):
    table[f"({label}) {n}"] = ["miss" if r is None else r for r in ranks[n]]
hr3 = {n: float(np.mean([r is not None and r <= 3 for r in ranks[n]])) for n in order}
mrr = {n: float(np.mean([0.0 if r is None else 1 / r for r in ranks[n]])) for n in order}
summary = pd.DataFrame([{"retriever": f"({l}) {n}", "Hit Rate@3": hr3[n], "MRR": mrr[n],
                         "misses (not in top 10)": sum(r is None for r in ranks[n])} for n, l in zip(order, "abcd")])
print(table.drop(columns=["question"]).to_string(index=False))
print(summary.round(4).to_string(index=False))

# best retriever: highest MRR, then Hit Rate@3, then the earlier one in the list (a, b, c, d)
best = max(order, key=lambda n: (round(mrr[n], 10), round(hr3[n], 10), -order.index(n)))
json.dump({"retriever": best, "mrr": mrr[best], "hit_rate_at_3": hr3[best]},
          open("experiments/partD_best_retriever.json", "w"), indent=1)
print("best retriever:", best)

# failure candidates: any retriever with the expected document outside the top 3 (or missing)
fails = []
for i, g in enumerate(golden):
    bad = {n: ranks[n][i] for n in order if ranks[n][i] is None or ranks[n][i] > 3}
    if bad:
        qtok, dtok = set(tokenize(g["question"])), set(tokenize(R.text_of[g["expected_doc_id"]]))
        fails.append({"#": i + 1, "question": g["question"], "expected": g["expected_doc_id"],
                      "outside top 3": ", ".join(f"{n}: {'miss' if r is None else r}" for n, r in bad.items()),
                      "words shared with the policy": " ".join(sorted(qtok & dtok)) or "(none)"})
fails_df = pd.DataFrame(fails)
if len(fails_df) < 2:                                   # brief: take the two lowest-ranked questions
    worst = sorted(range(16), key=lambda i: -max(ranks[n][i] or 99 for n in order))[:2]
    fails_df = pd.DataFrame([{"#": i + 1, "question": golden[i]["question"], "expected": golden[i]["expected_doc_id"],
                              "outside top 3": "(none; two lowest-ranked)",
                              "words shared with the policy": " ".join(sorted(set(tokenize(golden[i]["question"])) &
                              set(tokenize(R.text_of[golden[i]["expected_doc_id"]])))) or "(none)"} for i in worst])
print(fails_df.to_string(index=False))

body = f"""## Task 3: four retrievers over the 16 golden questions

Dense embedding: `{R.emb.name}`. BM25: Okapi (k1 = 1.5, b = 0.75) over tokens from `re.findall(r"[a-z0-9]+", text.lower())`, so `ZPOL-GC-04` becomes `zpol`, `gc`, `04`; only documents with a positive score are returned. Hybrid: reciprocal rank fusion of the top 10 of each list, score = 1/({RRF_K} + dense rank) + 1/({RRF_K} + BM25 rank). Re-ranker: {R.cross_name or 'NOT AVAILABLE, so row (d) is identical to row (c)'}. All retrievers index the strings `<doc_id>: <text>`.

Rank at which `expected_doc_id` appears (top 10; "miss" if absent):

{md_table(table)}

Hit Rate at 3 (share of questions with the expected document at rank 3 or better) and Mean Reciprocal Rank (1/rank, 0 for a miss), both computed from the table above:

{md_table(summary)}

Best retriever for the assistant: **{best}** (highest MRR, then Hit Rate@3, then the earlier row). Saved in `experiments/partD_best_retriever.json`.

Questions where a retriever places the expected document outside the top 3 (input for the failure analyses):

{md_table(fails_df)}"""
update_section(REPORT, "retrieval", body, TITLE)
print("report section written: retrieval")
