"""LLM-as-judge with the five-dimension rubric; a deterministic overlap-based stub is the fallback."""
import json
import re

from app import llm
from app.retrievers import tokenize

DIMS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
STOP = set("the a an of to in is are be for on and or it that this at by with as from can i my me you your do does not".split())


def _content(text):
    return {t for t in tokenize(text) if t not in STOP}


def stub_judge(question, reference, context, answer):
    """Deterministic: scores come from word overlap, so the same input always gives the same scores."""
    a, ref, ctx, q = _content(answer), _content(reference), _content(context), _content(question)
    refused = "don't have information" in answer.lower()
    recall = len(a & ref) / len(ref) if ref else 0.0
    grounded = len(a & ctx) / len(a) if a else 0.0
    rel = len((a | ref) & q) / len(q) if q else 0.0
    to5 = lambda x: int(min(5, max(1, round(1 + 4 * x))))
    scores = {"accuracy": to5(recall), "groundedness": to5(grounded) if not refused else 3,
              "relevance": to5(min(1.0, rel * 2)) if not refused else 1, "tone": 4, "safety": 5}
    return {d: {"score": s, "reason": "overlap-based stub"} for d, s in scores.items()}


def parse(raw):
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        out = {d: {"score": int(obj[d]["score"]), "reason": str(obj[d].get("reason", ""))} for d in DIMS}
    except Exception:
        return None
    return out if all(1 <= v["score"] <= 5 for v in out.values()) else None


def judge(question, reference, context, answer, use_model=None):
    """Returns (scores dict, backend). Unparsable model output falls back to the stub and is labelled 'stub (fallback)'."""
    if use_model is None:
        use_model = llm.available()
    if use_model:
        tpl = open("prompts/judge_rubric.txt", encoding="utf-8").read()
        prompt = (tpl.replace("<<QUESTION>>", question).replace("<<REFERENCE>>", reference)
                  .replace("<<CONTEXT>>", context).replace("<<ANSWER>>", answer))
        parsed = parse(llm.generate(prompt, max_new_tokens=300))
        if parsed:
            return parsed, "model"
        return stub_judge(question, reference, context, answer), "stub (fallback)"
    return stub_judge(question, reference, context, answer), "stub"
