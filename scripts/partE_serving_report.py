"""Part E tasks 1-3: writes the API, packaging and release-gate sections of the Part E report from live code and files.
Run: PYTHONPATH=. python scripts/partE_serving_report.py"""
import json

import joblib
import pandas as pd

from app.serving import Service
from mlops.pipeline_gates import (EXPECTED_FEATURES, MIN_MINORITY_SHARE, data_quality_gate, model_gate, output_gate)
from src.report_sections import update_section
from src.reporting import md_table

REPORT, TITLE = "reports/partE_serving_and_responsible_ai.md", "# Part E: serving, MLOps, monitoring and responsible AI"
svc = Service()
info = svc.info()

endpoints = pd.DataFrame([
    {"endpoint": "GET /", "returns": "welcome message"},
    {"endpoint": "GET /health", "returns": '{"status": "ok"}'},
    {"endpoint": "GET /info", "returns": "model names, versions, thresholds, feature lists"},
    {"endpoint": "GET /metrics", "returns": "counter, gauge and latency distribution (see Task 4)"},
    {"endpoint": "POST /predict/eta", "returns": "eta_minutes, model_version"},
    {"endpoint": "POST /predict/cancel-risk", "returns": "cancel_probability, flag, threshold, model_version"},
    {"endpoint": "POST /support/ask", "returns": "answer, refused, sources, guardrails (input guard, content policy, threshold guard, output guard)"}])
api = f"""## Task 1: API

`app/main.py` is a FastAPI application; the logic lives in `app/serving.py` (one `Service` object created once at start-up, which loads both pipelines from `models/`) and the Pydantic request models in `app/schemas.py` (items at least 1, weather one of clear, rain, heavy_rain, city and payment mode restricted to their allowed values, promo_used 0 or 1, unknown fields rejected; `prep_time_min` is not accepted because it is unknown when an order is placed).

{md_table(endpoints)}

**No training-serving skew.** Both saved pipelines (`models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib`) start with `FunctionTransformer(build_features, kw_args={{"freq_counts": ...}})`, so the service calls the very function used in training, and the training-set restaurant counts live inside that step instead of being recomputed from request data. `Service` asserts this at start-up.

Loaded models: ETA `{info['models']['eta']['estimator']}` (version `{info['models']['eta']['version']}`); cancel-risk `{info['models']['cancel_risk']['estimator']}` ({info['models']['cancel_risk']['name']}, version `{info['models']['cancel_risk']['version']}`, saved threshold {svc.threshold}). The version is the first 8 characters of the SHA-256 of the model file, so a changed model always changes its version. Cancel-risk probabilities come from a class-weighted model and are best read as a ranking score.

`/support/ask` applies, in order: the Part D input guard (keyword level and the heuristic level 2, so that no language model is needed at request time), the harmful-content policy, retrieval with the best retriever and the similarity-threshold guard, and the output guard. The answer generator is the stub (it quotes the best passage) unless the environment variable `USE_LOCAL_MODEL=1` selects the local model.

`tests/api_checks.py` asserts 200 for valid input, 422 for invalid bodies, agreement with the offline pipelines to within 1e-9 on five test rows, and a refused injection; its output is in `docs/verification_log.md`."""
update_section(REPORT, "api", api, TITLE)

# ---- packaging
docker = open("Dockerfile").read() if __import__("os").path.exists("Dockerfile") else "(Dockerfile missing)"
pack = f"""## Task 2: packaging

`requirements.txt` pins every package the code imports. `.gitignore` excludes `__pycache__/`, virtual environments, the Chroma store (`chroma_store/`) and the prediction logs (`logs/predictions.jsonl`); `.dockerignore` keeps the build context small. The Dockerfile starts from a slim Python image, sets a working directory, installs the requirements before copying the code (so the dependency layer is cached), installs the CPU build of PyTorch to keep the image small, and starts Uvicorn on port 8000 with host 0.0.0.0:

```
{docker.strip()}
```

Inside the container `/support/ask` needs the model downloads and the Chroma store (rebuilt by `scripts/partD_build_index.py`); if they are missing the endpoint returns the refusal string with `refused` true, which is the accepted behaviour. The build and run evidence, or the statement that Docker was unavailable, is in `docs/verification_log.md`."""
update_section(REPORT, "packaging", pack, TITLE)

# ---- gates (live results: one passing run and one failing run)
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
eta, cancel = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
rows = []
for label, tr in (("real training data", train), ("training data with distance_km made constant", train.assign(distance_km=train["distance_km"].median()))):
    r_dq, i_dq = data_quality_gate(tr, eta, cancel, MIN_MINORITY_SHARE)
    r_m, i_m = model_gate(test, train["delivery_time_min"].mean(), eta, cancel)
    r_o, i_o = output_gate(test, eta, cancel, svc.threshold)
    for name, rs, inf in (("data quality", r_dq, i_dq), ("model", r_m, i_m), ("output", r_o, i_o)):
        rows.append({"run": label, "gate": name, "result": "FAIL" if rs else "PASS", "details": "; ".join(rs) or json.dumps(inf)})
gt = pd.DataFrame(rows)
gates = f"""## Task 3: release gates

`mlops/pipeline_gates.py` implements three gates, prints a pass or fail with the reasons for each, and exits with status 1 if any gate fails. Data-quality gate (on `data/train.csv`): no missing values after the pipeline's imputation, exactly {EXPECTED_FEATURES['cancel']} model features for the cancel-risk pipeline and {EXPECTED_FEATURES['eta']} for the ETA pipeline, a binary `cancelled` target, no constant feature, minority-class share at least {MIN_MINORITY_SHARE:.0%}. Model gate: ETA test RMSE at least 30 percent below the baseline (predict the training mean), cancel-risk PR-AUC at least twice the positive rate, no NaN probabilities. Output gate: cancel-risk labels only 0 or 1 and every ETA prediction positive.

The minority-share threshold is configurable (`--min-minority`) because a naturally rare event such as cancellation can legitimately fall below a fixed share, and the threshold is then relaxed on purpose and documented instead of being silently dropped.

One passing run and one deliberately failing run (the training data with one feature column made constant); the command-line outputs with the exit statuses are in `docs/verification_log.md`:

{md_table(gt)}"""
update_section(REPORT, "gates", gates, TITLE)
print(gt.to_string(index=False)); print("report sections written: api, packaging, gates")
