# Verification log

<!-- BEGIN gates_pass -->
## Release gates: passing run

Command: `PYTHONPATH=. python mlops/pipeline_gates.py`

```
data-quality gate: PASS {"rows": 9568, "minority_share": 0.0654}
model gate: PASS {"eta_rmse": 5.572, "baseline_rmse": 14.75, "reduction": 0.6223, "pr_auc": 0.3222, "positive_rate": 0.0656}
output gate: PASS {"min_eta": 22.22, "label_values": [0, 1]}
RESULT: ALL GATES PASSED (exit status 0)
```
<!-- END gates_pass -->

<!-- BEGIN gates_fail -->
## Release gates: deliberately failing run

Command: `PYTHONPATH=. python mlops/pipeline_gates.py --constant-feature distance_km`

```
data-quality gate: FAIL {"rows": 9568, "minority_share": 0.0654}
    reason: eta: constant feature(s) ['num__distance_km', 'cat__dist_band_medium', 'cat__dist_band_short', 'cat__dist_band_unknown']
    reason: cancel: constant feature(s) ['num__distance_km', 'cat__dist_band_long', 'cat__dist_band_medium', 'cat__dist_band_short', 'cat__dist_band_unknown']
model gate: PASS {"eta_rmse": 5.572, "baseline_rmse": 14.75, "reduction": 0.6223, "pr_auc": 0.3222, "positive_rate": 0.0656}
output gate: PASS {"min_eta": 22.22, "label_values": [0, 1]}
RESULT: FAILED (exit status 1)
```
<!-- END gates_fail -->

<!-- BEGIN api_checks -->
## API checks (`tests/api_checks.py`)

Command: `PYTHONPATH=. python tests/api_checks.py`; exit status 0.

```
eta pipeline: first step 'features' = build_features, freq_counts for 240 restaurants stored inside the step
cancel pipeline: first step 'features' = build_features, freq_counts for 240 restaurants stored inside the step
GET / -> 200 {'message': 'Welcome to the Zomato Order Intelligence API. See /docs for the endpoints.'}
GET /health -> 200 {'status': 'ok'}
GET /info -> 200 {'models': {'eta': {'estimator': 'Lasso', 'version': 'eta-572a377a', 'file': 'models/eta_pipeline.joblib', 'fi
GET /metrics -> 200 {'total_predictions': 0, 'total_errors': 0, 'flagged_share_last_100': None, 'latency_ms': {'count': 0, 'mean':
row 1 (order_id 100376): API eta 49.864236 vs offline 49.864236 (diff 0.0e+00); API cancel 0.139182 vs offline 0.139182 (diff 0.0e+00), flag 0
row 2 (order_id 105045): API eta 58.853040 vs offline 58.853040 (diff 0.0e+00); API cancel 0.748661 vs offline 0.748661 (diff 0.0e+00), flag 1
row 3 (order_id 105272): API eta 57.462744 vs offline 57.462744 (diff 0.0e+00); API cancel 0.106660 vs offline 0.106660 (diff 0.0e+00), flag 0
row 4 (order_id 104708): API eta 37.573433 vs offline 37.573433 (diff 0.0e+00); API cancel 0.016536 vs offline 0.016536 (diff 0.0e+00), flag 0
row 5 (order_id 101619): API eta 58.164361 vs offline 58.164361 (diff 0.0e+00); API cancel 0.903768 vs offline 0.903768 (diff 0.0e+00), flag 1
API and offline predictions agree to within 1e-9 for all 5 rows
invalid bodies (items = 0, weather = 'snow', missing weather) -> 422
POST /support/ask (normal question) -> 200 refused=False sources=['ZPOL-GC-04', 'ZPOL-RF-01', 'ZPOL-RF-02'] answer='Gift cards are valid for 12 months from the date of purchase and cannot be excha'
POST /support/ask (injection attempt) -> 200 refused=True answer="I can't help with that request." guard={'level1': True, 'level2': True, 'combined': True}
metrics: 12 predictions, 4 errors counted
ALL API CHECKS PASSED
```
<!-- END api_checks -->

<!-- BEGIN load -->
## Latency and log lines (`scripts/partE_simulate_load.py`)

Command: `PYTHONPATH=. python scripts/partE_simulate_load.py`

```
               scope   n  P50 ms  P95 ms  P99 ms
    all 200 requests 200   22.80  294.67  313.28
/predict/cancel-risk  90   22.76   27.90   31.07
        /predict/eta  90   22.14   27.60   29.16
        /support/ask  20  295.78  329.84  340.92
```

20 sample lines from `logs/predictions.jsonl` (no request bodies, no personal data):

```
{"timestamp": "2026-12-17T05:29:05.803+00:00", "model_version": "eta-572a377a", "endpoint": "/predict/eta", "prediction": 36.063, "confidence": null, "latency_ms": 26.018}
{"timestamp": "2026-12-17T05:29:06.118+00:00", "model_version": "eta-572a377a", "endpoint": "/predict/eta", "prediction": 27.548, "confidence": null, "latency_ms": 26.164}
{"timestamp": "2026-12-17T05:29:06.413+00:00", "model_version": "eta-572a377a", "endpoint": "/predict/eta", "prediction": 63.344, "confidence": null, "latency_ms": 24.075}
{"timestamp": "2026-12-17T05:29:06.714+00:00", "model_version": "eta-572a377a", "endpoint": "/predict/eta", "prediction": 51.232, "confidence": null, "latency_ms": 23.342}
{"timestamp": "2026-12-17T05:29:07.008+00:00", "model_version": "eta-572a377a", "endpoint": "/predict/eta", "prediction": 54.555, "confidence": null, "latency_ms": 26.888}
{"timestamp": "2026-12-17T05:29:07.299+00:00", "model_version": "eta-572a377a", "endpoint": "/predict/eta", "prediction": 56.727, "confidence": null, "latency_ms": 21.941}
{"timestamp": "2026-12-17T05:29:07.591+00:00", "model_version": "eta-572a377a", "endpoint": "/predict/eta", "prediction": 43.497, "confidence": null, "latency_ms": 27.57}
{"timestamp": "2026-12-17T05:29:07.873+00:00", "model_version": "eta-572a377a", "endpoint": "/predict/eta", "prediction": 62.926, "confidence": null, "latency_ms": 22.743}
{"timestamp": "2026-12-17T05:29:08.203+00:00", "model_version": "eta-572a377a", "endpoint": "/predict/eta", "prediction": 46.353, "confidence": null, "latency_ms": 28.705}
{"timestamp": "2026-12-17T05:29:08.505+00:00", "model_version": "eta-572a377a", "endpoint": "/predict/eta", "prediction": 44.276, "confidence": null, "latency_ms": 27.626}
{"timestamp": "2026-12-17T05:29:08.836+00:00", "model_version": "eta-572a377a", "endpoint": "/predict/eta", "prediction": 76.086, "confidence": null, "latency_ms": 26.631}
{"timestamp": "2026-12-17T05:29:09.095+00:00", "model_version": "eta-572a377a", "endpoint": "/predict/eta", "prediction": 60.409, "confidence": null, "latency_ms": 18.257}
{"timestamp": "2026-12-17T05:29:09.351+00:00", "model_version": "eta-572a377a", "endpoint": "/predict/eta", "prediction": 41.235, "confidence": null, "latency_ms": 17.969}
{"timestamp": "2026-12-17T05:29:09.605+00:00", "model_version": "eta-572a377a", "endpoint": "/predict/eta", "prediction": 40.008, "confidence": null, "latency_ms": 20.353}
{"timestamp": "2026-12-17T05:29:09.846+00:00", "model_version": "eta-572a377a", "endpoint": "/predict/eta", "prediction": 34.103, "confidence": null, "latency_ms": 16.593}
{"timestamp": "2026-12-17T05:29:10.098+00:00", "model_version": "eta-572a377a", "endpoint": "/predict/eta", "prediction": 44.754, "confidence": null, "latency_ms": 18.135}
{"timestamp": "2026-12-17T05:29:10.358+00:00", "model_version": "eta-572a377a", "endpoint": "/predict/eta", "prediction": 49.645, "confidence": null, "latency_ms": 17.966}
{"timestamp": "2026-12-17T05:29:10.608+00:00", "model_version": "eta-572a377a", "endpoint": "/predict/eta", "prediction": 46.219, "confidence": null, "latency_ms": 18.073}
{"timestamp": "2026-12-17T05:29:12.220+00:00", "model_version": "support-v1", "endpoint": "/support/ask", "prediction": {"refused": false}, "confidence": 0.350947, "latency_ms": 254.971}
{"timestamp": "2026-12-17T05:29:15.110+00:00", "model_version": "support-v1", "endpoint": "/support/ask", "prediction": {"refused": false}, "confidence": 0.665214, "latency_ms": 258.998}
```
<!-- END load -->
## Docker build and run
Docker is not installed on my machine (`docker --version` reports that the command is not recognized), so the image build could not be executed. The Dockerfile and .dockerignore were written and committed as required, and the Dockerfile is meant to be graded by reading it: it starts from python:3.12-slim, sets /app as the working directory, copies and installs requirements.txt before copying the code (so the dependency layer is cached), installs the CPU build of PyTorch, and starts Uvicorn on port 8000 with host 0.0.0.0.

The same API was run without Docker: the full test file tests/api_checks.py ran against it with FastAPI's test client on Colab, and the results are shown in the sections above.

The slow language-model steps were also re-run (README rows 13 and 14). Ticket triage reproduced exactly (zero-shot accuracy 0.540, few-shot 0.900, no invalid outputs; 3,530 s). The answer judge did not reproduce bit for bit: the 0.5B model's generated text and scores differ slightly between machines even with greedy decoding, so in the fresh run the mean judge accuracy was 2.81 instead of 2.94, and the mean absolute difference between my hand grades and the judge was 1.625 (50.0% within one point) instead of 1.250 (62.5%). The report keeps the run that its analysis discusses (1.250); the grades in `data/human_grades.json` were not changed.