"""Part D task 6: judge the assistant's answers, component-wise failure table, human-versus-judge comparison.
Run: PYTHONPATH=. python scripts/partD_evaluate.py"""
import json
import os
import random

import numpy as np
import pandas as pd

from app import llm
from app.judge import DIMS, judge
from app.rag import REFUSAL, answer, best_retriever_name, chosen_threshold, get_retrievers
from src.report_sections import update_section
from src.reporting import md_table

random.seed(42)
np.random.seed(42)
REPORT, TITLE = "reports/partD_support_assistant.md", "# Part D: support assistant"
HUMAN = "data/human_grades.json"

golden = json.load(open("data/golden_set.json"))
R = get_retrievers()
name, thr = best_retriever_name(), chosen_threshold()
use_model = llm.available()
print(f"retriever {name}, threshold {thr}, generator/judge model available: {use_model}")

rows, scores_all, backends = [], [], []
for i, g in enumerate(golden, start=1):
    q, exp = g["question"], g["expected_doc_id"]
    top3 = [d for d, _ in R.retrieve(name, q, 3)]
    res = answer(q, threshold=thr, retriever=name, use_model=use_model)
    ctx = " ".join(R.text_of[d] for d in res["retrieved"])
    sc, b = judge(q, R.text_of[exp], ctx, res["answer"], use_model)
    scores_all.append(sc); backends.append(b)
    rows.append({"#": i, "question": q, "retrieval hit@3": "yes" if exp in top3 else "no",
                 "guardrail": "refused" if res["refused"] else "answered", "judge accuracy": sc["accuracy"]["score"],
                 "_answer": res["answer"], "_scores": sc})
comp = pd.DataFrame(rows)
means = pd.DataFrame([{"dimension": d, "mean score (1-5)": float(np.mean([s[d]["score"] for s in scores_all]))} for d in DIMS])
print(means.round(3).to_string(index=False))
print(comp.drop(columns=["_answer", "_scores"]).to_string(index=False))

# cascading failures: trace every poor answer (judge accuracy <= 2) to the stage that failed
def stage(r):
    if r["judge accuracy"] > 2:
        return "-"
    if r["guardrail"] == "refused":
        return "guardrail (refused an in-scope question)"
    if r["retrieval hit@3"] == "no":
        return "retrieval (expected policy not in top 3)"
    return "generation (right context, weak answer)"
comp["failing stage"] = comp.apply(stage, axis=1)

# 8 answers for the human grader, chosen with seed 42
pick = sorted(random.Random(42).sample(range(16), 8))
grade_view = pd.DataFrame([{"#": comp.loc[i, "#"], "question": comp.loc[i, "question"], "assistant answer": comp.loc[i, "_answer"],
                            "reference policy": R.text_of[golden[i]["expected_doc_id"]]} for i in pick])
if not os.path.exists(HUMAN):
    json.dump({str(comp.loc[i, "#"]): None for i in pick}, open(HUMAN, "w"), indent=1)
human = json.load(open(HUMAN))
assert set(human) == {str(comp.loc[i, "#"]) for i in pick}, "human_grades.json does not match the 8 selected answers"
if all(v is not None for v in human.values()):
    diffs = [abs(int(human[str(comp.loc[i, "#"])]) - comp.loc[i, "judge accuracy"]) for i in pick]
    mad, within1 = float(np.mean(diffs)), float(np.mean([d <= 1 for d in diffs]))
    human_text = (f"My own accuracy scores (1 to 5) for these 8 answers are in `data/human_grades.json`. Mean absolute difference between "
                  f"my scores and the judge's accuracy scores: **{mad:.3f}**; share within one point: **{within1:.1%}**.")
    print(f"human vs judge: MAD {mad:.3f}, within one point {within1:.1%}")
else:
    human_text = "My own grades are still to be entered in `data/human_grades.json` (pending)."
    print("PENDING: fill in data/human_grades.json with your accuracy score (1-5) for each of the 8 answers shown below")
    print(grade_view.to_string(index=False))

body = f"""## Task 6: evaluation of the assistant

Pipeline under test: retriever **{name}**, guardrail threshold **{thr:.2f}**, answers by {'the local model' if use_model else 'the deterministic stub generator (quotes the best passage)'}. Judge: `prompts/judge_rubric.txt` (accuracy, groundedness, relevance, tone, safety, each 1 to 5, JSON with a short reason per score); judge backend: **{', '.join(sorted(set(backends)))}**.

Mean judge score per dimension over the 16 golden questions:

{md_table(means)}

Component-wise failure table (one row per golden question; a judge accuracy of 2 or below marks a poor answer, and the last column names the first stage that failed):

{md_table(comp.drop(columns=['_answer', '_scores']))}

Eight answers graded by hand (chosen with seed 42):

{md_table(grade_view)}

{human_text}"""
update_section(REPORT, "evaluation", body, TITLE)
print("report section written: evaluation")
