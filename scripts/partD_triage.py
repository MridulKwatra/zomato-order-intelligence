"""Part D task 1: zero-shot versus few-shot ticket triage on 100 sampled tickets.
Run: PYTHONPATH=. python scripts/partD_triage.py"""
import os
import re

import numpy as np
import pandas as pd

from app.triage import CATEGORIES, PLACEHOLDER, evaluate, load_prompt, metrics
from src.report_sections import update_section
from src.reporting import md_table

SEED = 42
np.random.seed(SEED)
os.makedirs("reports", exist_ok=True)
REPORT, TITLE = "reports/partD_support_assistant.md", "# Part D: support assistant"

tickets = pd.read_csv("data/tickets.csv")
sample = tickets.sample(100, random_state=SEED)
assert len(sample) == 100

zero = load_prompt("prompts/triage_zero_shot.txt")
few = load_prompt("prompts/triage_few_shot.txt")
for name, p in (("zero-shot", zero), ("few-shot", few)):
    assert PLACEHOLDER in p, name
    assert all(c in p for c in CATEGORIES), name

# ---- the six worked examples must not occur, by text, in the 100 evaluation tickets
examples = re.findall(r"Ticket: (.*)\nOutput: \{\"category\": \"(\w+)\"\}", few)
assert len(examples) == 6 and sorted(c for _, c in examples) == sorted(CATEGORIES)
eval_texts = set(sample["text"])
for text, cat in examples:
    assert text not in eval_texts, f"few-shot example also in the evaluation sample: {text}"
    assert (tickets[tickets.text == text]["category"] == cat).all(), f"example label does not match the data: {text}"
unused = tickets[~tickets["text"].isin(eval_texts)].groupby("category")["text"].nunique()
assert (unused >= 11).all(), unused.to_dict()
print(f"few-shot examples are text-disjoint from the {len(eval_texts)} distinct evaluation texts; "
      f"unused distinct texts per category: {unused.to_dict()}")

# ---- evaluate both prompts on the same 100 tickets
results = {}
for name, prompt in (("zero-shot", zero), ("few-shot", few)):
    preds, raws = evaluate(sample, prompt)
    results[name] = metrics(sample["category"].tolist(), preds)
    r = results[name]
    print(f"{name}: accuracy {r['accuracy']:.3f}, invalid {r['invalid']} ({r['invalid_rate']:.1%})")
    print(r["per_class"].round(3).to_string(index=False))
    print(r["confusion"].to_string())

summary = pd.DataFrame([{"prompt": k, "accuracy": v["accuracy"], "invalid outputs": v["invalid"],
                         "invalid rate": v["invalid_rate"]} for k, v in results.items()])
body = ["## Task 1: ticket triage with two prompts (Qwen 2.5 0.5B Instruct, greedy decoding)\n",
        f"Evaluation set: `tickets.sample(100, random_state=42)` ({len(eval_texts)} distinct texts). The six few-shot "
        f"example texts are asserted, by text, to be absent from that sample, and every category keeps at least "
        f"{int(unused.min())} distinct unused texts. An invalid or unparsable output counts as an error (a wrong "
        f"prediction).\n", md_table(summary), ""]
for name, r in results.items():
    body += [f"\n**{name}: per-class precision and recall**\n", md_table(r["per_class"]),
             f"\n**{name}: confusion matrix** (rows = true category, columns = predicted; {r['invalid']} invalid "
             f"outputs are not in the matrix, so rows can sum to less than the support)\n",
             md_table(r["confusion"].reset_index().rename(columns={"index": "true \\ predicted"}))]
update_section(REPORT, "triage", "\n".join(body), TITLE)
print("report section written: triage")
