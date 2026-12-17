"""Part E task 4: 200 simulated requests through the test client; latency percentiles and sample log lines.
Run: PYTHONPATH=. python scripts/partE_simulate_load.py"""
import json
import os

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import ORDER_FIELDS
from mlops.monitoring import LOG_PATH, METRICS
from src.report_sections import update_block, update_section
from src.reporting import md_table

np.random.seed(42)
REPORT, TITLE = "reports/partE_serving_and_responsible_ai.md", "# Part E: serving, MLOps, monitoring and responsible AI"
rows = pd.read_csv("data/test.csv").dropna(subset=ORDER_FIELDS).reset_index(drop=True)
golden = [g["question"] for g in json.load(open("data/golden_set.json"))]
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
open(LOG_PATH, "w").close()                                  # start from an empty log
rng = np.random.default_rng(42)
idx = rng.choice(len(rows), size=180, replace=True)


def payload(r):
    return {k: (r[k].item() if hasattr(r[k], "item") else r[k]) for k in ORDER_FIELDS}


with TestClient(app) as client:
    METRICS.reset()
    for n, i in enumerate(idx):                              # 90 ETA, 90 cancel-risk
        ep = "/predict/eta" if n % 2 == 0 else "/predict/cancel-risk"
        assert client.post(ep, json=payload(rows.iloc[i])).status_code == 200
    for q in (golden + golden)[:20]:                         # 20 support questions
        assert client.post("/support/ask", json={"question": q}).status_code == 200
    snap = client.get("/metrics").json()

log = [json.loads(l) for l in open(LOG_PATH)]
assert len(log) == 200 == snap["total_predictions"], (len(log), snap["total_predictions"])
keys = {"timestamp", "model_version", "endpoint", "prediction", "confidence", "latency_ms"}
raw = open(LOG_PATH).read()
assert all(set(l) == keys for l in log)
assert not any(f'"{f}"' in raw for f in ORDER_FIELDS + ["question"]), "request fields must never appear in the log"
lat = pd.DataFrame(log)
rows_out = [{"scope": "all 200 requests", "n": len(lat), **{p: float(np.percentile(lat.latency_ms, q)) for p, q in (("P50 ms", 50), ("P95 ms", 95), ("P99 ms", 99))}}]
for ep, g in lat.groupby("endpoint"):
    rows_out.append({"scope": ep, "n": len(g), **{p: float(np.percentile(g.latency_ms, q)) for p, q in (("P50 ms", 50), ("P95 ms", 95), ("P99 ms", 99))}})
tab = pd.DataFrame(rows_out)
sample = [open(LOG_PATH).read().splitlines()[i] for i in range(4, 200, 10)]      # 20 evenly spaced lines
print(tab.round(2).to_string(index=False))
print("metrics:", json.dumps({k: snap[k] for k in ("total_predictions", "total_errors", "flagged_share_last_100")}))
print("\n".join(sample[:3]))

body = f"""## Task 4: structured logging and metrics

Every prediction request appends one JSON line to `logs/predictions.jsonl` (gitignored) with `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence` and `latency_ms`. The request body, personal data and keys are never written: the run asserts that none of the request field names, and no question text, appears anywhere in the log. For the ETA regression there is no probability, so its confidence is `null`; for cancel-risk it is max(p, 1 - p); for support it is the top similarity.

`mlops/monitoring.py` keeps a counter (total predictions: {snap['total_predictions']}, total errors: {snap['total_errors']}), a gauge (share of the last 100 cancel-risk predictions that were flagged: {snap['flagged_share_last_100']:.2f}) and a latency distribution (percentiles and a bucket histogram, available at `GET /metrics`).

200 simulated requests through the test client (90 ETA, 90 cancel-risk, 20 support questions):

{md_table(tab)}

The P99 matters more than the average because it is what the slowest one request in a hundred experiences: an average hides the occasional very slow responses that cause timeouts and unhappy customers, so service-level targets are set on the tail."""
update_section(REPORT, "logging", body, TITLE)
update_block("docs/verification_log.md", "load",
             "## Latency and log lines (`scripts/partE_simulate_load.py`)\n\nCommand: `PYTHONPATH=. python scripts/partE_simulate_load.py`\n\n"
             f"```\n{tab.round(2).to_string(index=False)}\n```\n\n20 sample lines from `logs/predictions.jsonl` (no request bodies, no personal data):\n\n```\n" + "\n".join(sample) + "\n```",
             "# Verification log")
print("report section and verification log updated")
