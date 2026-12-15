"""Ticket triage: prompt templates, classify_ticket and the evaluation helpers."""
import json
import re

import numpy as np
import pandas as pd

from app import llm

CATEGORIES = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
PLACEHOLDER = "<<TICKET>>"


def load_prompt(path):
    return open(path, encoding="utf-8").read()


def parse_label(raw):
    """Return the label if the output holds a JSON object with a valid 'category', else None."""
    m = re.search(r"\{.*?\}", raw, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    label = obj.get("category") if isinstance(obj, dict) else None
    return label if label in CATEGORIES else None


def classify_ticket(text, prompt):
    """Run the model on one ticket. Returns (label or None, raw output); None means unparsable or invalid."""
    raw = llm.generate(prompt.replace(PLACEHOLDER, text))
    return parse_label(raw), raw


def evaluate(tickets, prompt):
    """Classify every ticket; invalid outputs are kept as errors (prediction 'invalid')."""
    preds, raws = [], []
    for text in tickets["text"]:
        label, raw = classify_ticket(text, prompt)
        preds.append(label if label else "invalid")
        raws.append(raw)
    return preds, raws


def metrics(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    n = len(y_true)
    cm = np.array([[int(((y_true == a) & (y_pred == b)).sum()) for b in CATEGORIES] for a in CATEGORIES])
    rows = []
    for i, c in enumerate(CATEGORIES):
        tp = cm[i, i]
        predicted, actual = int((y_pred == c).sum()), int((y_true == c).sum())
        p = tp / predicted if predicted else 0.0
        r = tp / actual if actual else 0.0
        rows.append({"category": c, "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
                     "support": actual})
    return {"accuracy": float((y_true == y_pred).mean()), "invalid": int((y_pred == "invalid").sum()),
            "invalid_rate": float((y_pred == "invalid").mean()), "n": n,
            "per_class": pd.DataFrame(rows), "confusion": pd.DataFrame(cm, index=CATEGORIES, columns=CATEGORIES)}
