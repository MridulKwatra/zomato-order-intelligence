"""Grounded answers with a similarity-threshold guardrail."""
import json
import os

from app import llm
from app.retrievers import Retrievers

REFUSAL = "I don't have information about that. Please contact support."
DEFAULT_THRESHOLD = 0.35
_cache = {}


def get_retrievers():
    if "r" not in _cache:
        _cache["r"] = Retrievers()
    return _cache["r"]


def best_retriever_name(default="hybrid"):
    p = "experiments/partD_best_retriever.json"
    return json.load(open(p))["retriever"] if os.path.exists(p) else default


def chosen_threshold(default=DEFAULT_THRESHOLD):
    p = "experiments/partD_threshold.json"
    return json.load(open(p))["threshold"] if os.path.exists(p) else default


def top_similarity(question):
    """Top dense cosine similarity (1 - distance from the cosine Chroma collection)."""
    return get_retrievers().dense(question, 1)[0][1]


def build_prompt(question, context_texts):
    tpl = open("prompts/rag_answer.txt", encoding="utf-8").read()
    return tpl.replace("<<CONTEXT>>", "\n".join(context_texts)).replace("<<QUESTION>>", question)


def answer(question, threshold=None, retriever=None, k=3, use_model=None):
    """Returns a dict: answer, refused, similarity, retrieved (doc ids), backend ('model' or 'stub')."""
    R = get_retrievers()
    threshold = chosen_threshold() if threshold is None else threshold
    name = retriever or best_retriever_name()
    sim = top_similarity(question)
    if sim < threshold:                                   # guardrail: no generation at all
        return {"answer": REFUSAL, "refused": True, "similarity": sim, "retrieved": [], "backend": "guardrail"}
    ids = [d for d, _ in R.retrieve(name, question, k)]
    ctx = [R.text_of[d] for d in ids]
    prompt = build_prompt(question, ctx)
    if use_model is None:
        use_model = llm.available()
    if use_model:
        text, backend = llm.generate(prompt, max_new_tokens=80), "model"
    else:                                                 # deterministic stand-in: quote the best passage
        text, backend = (ctx[0].split(": ", 1)[1] if ctx else REFUSAL), "stub"
    return {"answer": text, "refused": False, "similarity": sim, "retrieved": ids, "backend": backend}
