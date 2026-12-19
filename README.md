# Zomato Order Intelligence Platform

A capstone project built on a synthetic food-delivery dataset. It covers data cleaning and audit (Part A), a delivery-time model and a cancellation-risk model with a neural challenger (Part B), customer intelligence (Part C), a customer-support assistant with retrieval and guardrails (Part D), and a served, gated and monitored API with a responsible-AI review (Part E). Every number in the reports comes from a script in this repository that can be re-run.

## Repository layout

```
README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore
data/          generate_data.py and every generated file; train.csv, test.csv, train_imputed.csv, test_imputed.csv; oos_questions.json, human_grades.json
src/           cleaning.py, features.py (build_features), report_sections.py, reporting.py
scripts/       partA_*, partB_* (eta, cancel, neural), partC_*, partD_* (including partD_build_index.py), partE_*
reports/       partA_data_audit.md  partA_commentary.md  partB_eta_model.md  partB_cancel_risk.md  partB_neural_challenger.md
               partC_customer_intelligence.md  partD_support_assistant.md  partE_serving_and_responsible_ai.md
experiments/   experiment_log.csv, cancel_threshold_sweep.csv, mlp_training_history.csv, Part D choices (best retriever, threshold)
models/        eta_pipeline.joblib  cancel_pipeline.joblib  cancel_threshold.json  cancel_mlp.pt
prompts/       triage_zero_shot.txt  triage_few_shot.txt  rag_answer.txt  judge_rubric.txt
app/           main.py (FastAPI), schemas.py, serving.py, and the Part D retrieval, RAG, triage and judge modules
guardrails/    input_guard.py  output_guard.py
mlops/         pipeline_gates.py  monitoring.py  drift.py  fairness.py
tests/         api_checks.py  check_partA.py
docs/          verification_log.md  model_card_eta.md  model_card_cancel_risk.md  decisions.md
logs/          predictions.jsonl (written when the API runs; git-ignored on purpose)
chroma_store/  persisted Chroma collection (git-ignored on purpose; rebuilt by scripts/partD_build_index.py)
```

Every script reads and writes paths relative to the repository root and uses seed 42 (the data generator keeps its own seed 2026). Run everything from the repository root with `PYTHONPATH=.`.

## Data

`data/generate_data.py` writes all files below. The raw orders file is deliberately dirty.

| orders.csv column | meaning |
|---|---|
| order_id | identifier (400 exact duplicate rows exist in the raw file) |
| customer_id | joins to customers.csv |
| restaurant_id | joins to restaurants.csv |
| order_ts | order time, stored as text in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM) |
| city | inconsistent case, stray spaces and the spelling "Bangalore" |
| items | number of items |
| order_value_inr | basket value in Indian Rupees; some rows are text such as "INR 1,240" |
| distance_km | restaurant-to-customer distance |
| prep_time_min | kitchen preparation time (not known at order time, so not a model feature) |
| rider_load | orders already assigned to the rider |
| weather | clear, rain, heavy_rain, or the text NA |
| payment_mode | upi, cod, wallet or card |
| promo_used | 0 or 1 |
| delivery_time_min | target of the ETA model (Part B, Stage 1) |
| cancelled | 0 or 1; target of the cancellation-risk model (Part B, Stage 2) |
| refund_issued | 0 or 1, recorded after the order outcome (excluded from models) |

- `restaurants.csv`: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3).
- `customers.csv`: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (three hidden behavioural segments, used in Part C).
- `interactions.csv`: user_id, restaurant_id, rating (1 to 5); a separate rating panel, where user_id is not the customer_id of customers.csv.
- `tickets.csv`: ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account).
- `help_center.json`, `golden_set.json`: 18 policy documents (doc_id, text) and 16 questions with the expected_doc_id that answers each.
- `anomaly_truth.csv`: order_id of the 120 orders with an injected abnormal basket; used only to score anomaly detectors in Part C.

## Reproduce everything

Install the pinned packages, then run the commands in this order from the repository root. The line after each command is the result it prints (last line or key line of its output).

```
pip install -r requirements.txt
```

| # | command | result it prints |
|---|---|---|
| 1 | `PYTHONPATH=. python data/generate_data.py` | 12,400 raw order rows, 12,000 unique order_id, 400 duplicates; clean cancel rate 0.0653 |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | cleaning table down to 9,568 training rows with 0 missing values after imputation |
| 3 | `PYTHONPATH=. python scripts/partA_explore_and_tests.py` | Kruskal-Wallis across cities p = 0.559 (no difference); chi-square payment_mode x cancelled p = 2.9e-39; 95% CI for mean delivery time 53.625 to 54.208 |
| 4 | `PYTHONPATH=. python tests/check_partA.py` | ALL CHECKS PASSED |
| 5 | `PYTHONPATH=. python scripts/partB_eta.py` | ETA test RMSE 5.572 minutes against a 14.75 baseline; residual spread widens with distance (4.353, 4.947, 5.938); saves models/eta_pipeline.joblib |
| 6 | `PYTHONPATH=. python scripts/partB_cancel.py` | cancel-risk PR-AUC 0.3222 at threshold 0.55; SHAP additivity holds; saves models/cancel_pipeline.joblib |
| 7 | `PYTHONPATH=. python scripts/partB_neural.py` | MLP challenger test PR-AUC 0.2956 against 0.3222 for the XGBoost model; reloaded weights reproduce test probabilities (max difference 0.00); saves models/cancel_mlp.pt |
| 8 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | anomaly detectors scored against the 120 injected orders (z-score F1 1.000, isolation forest 0.975); recommender test RMSE 0.9958 item-based against 1.1759 for the global mean; report written |
| 9 | `PYTHONPATH=. python scripts/partD_build_index.py` | Chroma index built; the filtered query returns only refund-policy documents, the unfiltered one does not |
| 10 | `PYTHONPATH=. python scripts/partD_retrieval_eval.py` | rank table and Hit Rate at 3 / MRR for four retrievers (hybrid with re-ranking best: MRR 0.8631) |
| 11 | `PYTHONPATH=. python scripts/partD_rag_guardrail.py` | grounded answer with sources; out-of-scope question refused with the specified text; threshold 0.30 |
| 12 | `PYTHONPATH=. python scripts/partD_guardrails.py` | input-guard and output-guard tables (email, card number masked, link removed) |
| 13 | `PYTHONPATH=. python scripts/partD_triage.py` | ticket triage: zero-shot accuracy 0.540, few-shot 0.900, 0 invalid outputs (slow on CPU, about one hour) |
| 14 | `PYTHONPATH=. python scripts/partD_evaluate.py` | judge scores per dimension; judge versus human grades: mean absolute difference 1.250 in the run analysed in the report (a fresh-clone re-run gave 1.625; see the note below) (slow, about 20 minutes) |
| 15 | `PYTHONPATH=. python scripts/partE_serving_report.py` | API, packaging and gate sections written to the Part E report |
| 16 | `PYTHONPATH=. python tests/api_checks.py` | ALL API CHECKS PASSED (API equals offline predictions, 422 on invalid body, injection refused) |
| 17 | `PYTHONPATH=. python scripts/partE_simulate_load.py` | 200 requests; P50, P95, P99 latency; 20 sample log lines without request data |
| 18 | `PYTHONPATH=. python mlops/pipeline_gates.py` | ALL GATES PASSED (exit status 0) |
| 19 | `PYTHONPATH=. python mlops/pipeline_gates.py --constant-feature distance_km` | RESULT: FAILED (exit status 1), naming the constant feature |
| 20 | `PYTHONPATH=. python scripts/partE_drift.py` | unshifted maximum PSI 0.003; shifted distance_km PSI 4.895, weather PSI 0.233; ACCEPTANCE OK |
| 21 | `PYTHONPATH=. python scripts/partE_responsible_ai.py` | fairness by city (selection ratio 0.772, flagged), privacy table of 38 columns, three oversight bands |
| 22 | `PYTHONPATH=. python scripts/partE_docs.py` | writes the two model cards and decisions.md if missing (existing files are kept unless `--force` is given) |
| 23 | `PYTHONPATH=. python scripts/partE_freeze.py` | prints the pinned package versions used for requirements.txt |

Steps 1 to 12 and 15 to 23 take about 15 minutes in total on a CPU runtime (the ETA search and the guardrail run take the longest); steps 13 and 14 run the local language model and take much longer. Re-running a script regenerates its own section of a report and keeps the analysis text written below its marker line.

**Run-to-run variation.** Everything except the small language model reproduces exactly: data, cleaning, models (same model hashes and metrics), retrieval, guardrails, gates and drift. The 0.5B model's generated text and judge scores can differ slightly between runs on different machines, even with greedy decoding, because of floating-point differences between CPUs. Ticket triage reproduced exactly (0.540 and 0.900), but in a fresh-clone re-run the judge's mean accuracy score was 2.81 instead of 2.94, and the mean absolute difference between my hand grades and the judge was 1.625 (50.0% within one point) instead of 1.250 (62.5%). The report keeps, and its analysis discusses, the run with 1.250.

## Run the API

```
pip install -r requirements.txt
PYTHONPATH=. python scripts/partD_build_index.py        # builds chroma_store/, needed by /support/ask
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then use GET `/health` (returns `{"status": "ok"}`), GET `/info` (model names, versions, feature lists), POST `/predict/eta`, POST `/predict/cancel-risk` and POST `/support/ask`. The models in `models/` are loaded once at start-up. Both saved pipelines start with `build_features`, so the API computes features with the same code and the same training-set restaurant counts as the offline run. Prediction logs go to `logs/predictions.jsonl` and contain no request data. `/support/ask` answers with the stub generator, which quotes the best retrieved policy text; set the environment variable `USE_LOCAL_MODEL=1` to use the local language model instead. Without the Chroma store the endpoint returns the refusal text with `refused` true.

To run the checks: `PYTHONPATH=. python tests/api_checks.py` (exits 0 when every assert holds).

## Free-path choices

- **Language model:** local `Qwen/Qwen2.5-0.5B-Instruct` through Hugging Face transformers on CPU, greedy decoding, for ticket triage and the answer judge. The API's support answers use a deterministic stub that returns the best retrieved policy text, because the small model sometimes reversed a policy in the Part D evaluation.
- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) from the Hugging Face hub, cosine Chroma collection.
- **Re-ranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Docker:** not used. Docker is not installed on the machine used for development. The Dockerfile (slim Python 3.12 base, requirements installed before the code is copied, CPU build of torch, Uvicorn on 0.0.0.0:8000) is written and committed but its image build was never executed; the API was tested with the FastAPI test client (`tests/api_checks.py`). The verification log states this.
- **Software stack:** all models and reports were produced on a CPU-only notebook runtime with Python 3.13 and the exact versions pinned in `requirements.txt`. The Docker base image is Python 3.12; that combination was not built.
