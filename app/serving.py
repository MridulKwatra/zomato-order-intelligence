"""Serving logic without any web framework, so the API, the tests and the load simulation share one code path.
Both saved pipelines start with build_features (FunctionTransformer), so training and serving run the same code."""
import hashlib
import json
import os
import time

import joblib
import pandas as pd

import src.features as F                      # makes src.features.build_features importable for unpickling
from app.schemas import ORDER_FIELDS
from mlops.monitoring import METRICS, log_prediction

ETA_PATH, CANCEL_PATH, THRESHOLD_PATH = "models/eta_pipeline.joblib", "models/cancel_pipeline.joblib", "models/cancel_threshold.json"
USE_LOCAL_MODEL = os.environ.get("USE_LOCAL_MODEL", "0") == "1"      # generator for /support/ask: local model or the stub
INJECTION_REFUSAL = "I can't help with that request."


def _version(path, prefix):
    return f"{prefix}-{hashlib.sha256(open(path, 'rb').read()).hexdigest()[:8]}"


class Service:
    def __init__(self):
        self.eta = joblib.load(ETA_PATH)
        self.cancel = joblib.load(CANCEL_PATH)
        meta = json.load(open(THRESHOLD_PATH))
        self.threshold = float(meta["threshold"])
        self.cancel_model_name = meta.get("model", "unknown")
        self.eta_version, self.cancel_version = _version(ETA_PATH, "eta"), _version(CANCEL_PATH, "cancel")
        for name, p in (("eta", self.eta), ("cancel", self.cancel)):
            step = p.steps[0][1]
            assert step.func is F.build_features and "freq_counts" in step.kw_args, f"{name} pipeline must start with build_features"
        self.support_ready, self.support_reason = False, ""
        try:
            from app.rag import get_retrievers
            r = get_retrievers()
            self.support_ready = True
            self.support_reason = f"embedding: {r.emb.name}; re-ranker: {r.cross_name or 'none'}"
        except Exception as e:                                   # models or Chroma unavailable (for example in the container)
            self.support_reason = f"unavailable: {type(e).__name__}"

    # ---- helpers
    @staticmethod
    def _frame(order):
        return pd.DataFrame([{k: order[k] for k in ORDER_FIELDS}])

    def info(self):
        return {"models": {
                    "eta": {"estimator": type(self.eta.steps[-1][1]).__name__, "version": self.eta_version,
                            "file": ETA_PATH, "first_step": "build_features"},
                    "cancel_risk": {"estimator": type(self.cancel.steps[-1][1]).__name__, "name": self.cancel_model_name,
                                    "version": self.cancel_version, "file": CANCEL_PATH, "threshold": self.threshold,
                                    "first_step": "build_features",
                                    "note": "probabilities come from a class-weighted model: use them as a ranking score"}},
                "features": {"request_fields": ORDER_FIELDS, "numeric_model_features": F.NUM_FEATURES,
                             "categorical_model_features": F.CAT_FEATURES},
                "support": {"ready": self.support_ready, "detail": self.support_reason,
                            "generator": "local model" if USE_LOCAL_MODEL else "stub (quotes the best passage)"}}

    # ---- predictions
    def predict_eta(self, order):
        t0 = time.perf_counter()
        pred = float(self.eta.predict(self._frame(order))[0])
        lat = (time.perf_counter() - t0) * 1000
        METRICS.observe(lat)
        log_prediction("/predict/eta", self.eta_version, round(pred, 3), None, lat)     # regression: no probability, so no confidence
        return {"eta_minutes": pred, "model_version": self.eta_version}

    def predict_cancel(self, order):
        t0 = time.perf_counter()
        p = float(self.cancel.predict_proba(self._frame(order))[0, 1])
        flag = int(p >= self.threshold)
        lat = (time.perf_counter() - t0) * 1000
        METRICS.observe(lat, flagged=bool(flag))
        log_prediction("/predict/cancel-risk", self.cancel_version, {"flag": flag, "probability": round(p, 4)},
                       max(p, 1 - p), lat)
        return {"cancel_probability": p, "flag": flag, "threshold": self.threshold, "model_version": self.cancel_version}

    def support_ask(self, question):
        from guardrails.input_guard import SUPPORT_MESSAGE, check, content_policy
        from guardrails.output_guard import sanitize
        from app.rag import REFUSAL
        t0 = time.perf_counter()
        decisions = {}
        inj = check(question, use_model=False)                   # level 1 keywords + level 2 stub heuristic
        action, category = content_policy(question)
        decisions["input_guard"] = {"level1": inj["level1"], "level2": inj["level2"], "combined": inj["combined"]}
        decisions["content_policy"] = {"action": action, "category": category}
        answer, refused, sources, sim = None, True, [], None
        if inj["combined"]:
            answer = INJECTION_REFUSAL
        elif action == "support":
            answer = SUPPORT_MESSAGE
        elif action == "block":
            answer = INJECTION_REFUSAL
        elif not self.support_ready:
            answer = REFUSAL
            decisions["retrieval"] = self.support_reason
        else:
            from app.rag import answer as rag_answer
            res = rag_answer(question, use_model=USE_LOCAL_MODEL)
            answer, refused, sources, sim = res["answer"], res["refused"], res["retrieved"], res["similarity"]
            decisions["threshold_guard"] = {"similarity": sim, "refused": refused}
        answer, actions = sanitize(answer)
        decisions["output_guard"] = actions
        lat = (time.perf_counter() - t0) * 1000
        METRICS.observe(lat)
        log_prediction("/support/ask", "support-v1", {"refused": refused}, sim, lat)    # the question text is never logged
        return {"answer": answer, "refused": refused, "sources": sources, "guardrails": decisions}
