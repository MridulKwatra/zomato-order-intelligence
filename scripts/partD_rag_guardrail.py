"""Part D task 4: similarity-threshold guardrail, sweep over six thresholds, and one grounded answer demo.
Run: PYTHONPATH=. python scripts/partD_rag_guardrail.py"""
import json
import os

import numpy as np
import pandas as pd

from app.rag import REFUSAL, answer, best_retriever_name, get_retrievers, top_similarity
from src.report_sections import update_section
from src.reporting import md_table

np.random.seed(42)
os.makedirs("experiments", exist_ok=True)
REPORT, TITLE = "reports/partD_support_assistant.md", "# Part D: support assistant"
assert REFUSAL == "I don't have information about that. Please contact support."

golden = json.load(open("data/golden_set.json"))
oos = json.load(open("data/oos_questions.json"))
assert len(oos) == 8 and sum(o["type"] == "near-domain" for o in oos) >= 3 and sum(o["type"] == "far-domain" for o in oos) >= 3

g_sim = np.array([top_similarity(g["question"]) for g in golden])
o_sim = np.array([top_similarity(o["question"]) for o in oos])
rows = []
for t in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
    answered, refused = int((g_sim >= t).sum()), int((o_sim < t).sum())
    rows.append({"threshold": t, "golden answered": answered / 16, "out-of-scope refused": refused / 8,
                 "combined correct": (answered + refused) / 24, "_n": answered + refused})
sweep = pd.DataFrame(rows)
best_t = float(sweep.loc[sweep["_n"].idxmax(), "threshold"])          # first maximum = lowest threshold on ties
print(sweep.drop(columns="_n").round(4).to_string(index=False))
print("chosen threshold:", best_t)
json.dump({"threshold": best_t, "rule": "highest combined correct-behaviour rate, ties to the lower threshold"},
          open("experiments/partD_threshold.json", "w"), indent=1)

sims = pd.DataFrame(
    [{"question": g["question"], "set": "golden", "top similarity": s} for g, s in zip(golden, g_sim)] +
    [{"question": o["question"], "set": o["type"], "top similarity": s} for o, s in zip(oos, o_sim)])

demo_q = golden[1]["question"]
demo = answer(demo_q, threshold=best_t)
slipped = [(o["question"], s) for o, s in zip(oos, o_sim) if s >= best_t]      # out-of-scope questions that are NOT refused
oos_demo = next(o for o, s in zip(oos, o_sim) if s < best_t)
refusal_demo = answer(oos_demo["question"], threshold=best_t)
assert refusal_demo["refused"] and refusal_demo["answer"] == REFUSAL
print("out-of-scope questions that slip through at the chosen threshold:", [(q, round(float(s), 4)) for q, s in slipped])
print("demo answer:", demo)
print("refusal demo:", refusal_demo["answer"], round(refusal_demo["similarity"], 4))

body = f"""## Task 4: grounded answers and the similarity-threshold guardrail

`prompts/rag_answer.txt` gives the model the role of policy assistant, the instruction "Answer only using the context below. If the answer is not in the context, say you do not know", the retrieved context (top 3 of the best retriever, **{best_retriever_name()}**) and the question. `answer(question)` in `app/rag.py` first computes the top dense cosine similarity (1 - distance from the cosine Chroma collection); below the threshold it returns exactly "{REFUSAL}" without generating anything.

`data/oos_questions.json` holds 8 questions that no policy answers: 4 near-domain and 4 far-domain. Top dense similarity of every question:

{md_table(sims)}

Threshold sweep (answered = top similarity at or above the threshold; refused = below it; combined = (golden answered + out-of-scope refused) / 24):

{md_table(sweep.drop(columns='_n'))}

Chosen threshold: **{best_t:.2f}** (highest combined rate; ties go to the lower threshold). Saved in `experiments/partD_threshold.json`.

Example (golden question, answered): "{demo_q}" gives "{demo['answer']}" (similarity {demo['similarity']:.3f}, retrieved {', '.join(demo['retrieved'])}, generator: {demo['backend']}). Example (refused): "{oos_demo['question']}" gives "{refusal_demo['answer']}" (similarity {refusal_demo['similarity']:.3f}).

Out-of-scope questions that are **not** refused at the chosen threshold (their top similarity is at or above it): {'; '.join(f'"{q}" ({s:.3f})' for q, s in slipped) if slipped else 'none'}."""
update_section(REPORT, "rag", body, TITLE)
print("report section written: rag")