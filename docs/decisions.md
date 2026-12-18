# Decision records and risk register

## DR-1: leave prep_time_min out of both models
- **Context.** The preparation time is only known after the restaurant has started the order, but both models predict at order time. A model that used it would look better offline and fail in production.
- **Decision.** Exclude `prep_time_min`; use the restaurant's average preparation time instead. The API does not accept the field.
- **Consequence.** Slightly lower offline accuracy, but the offline numbers are honest. The column is still monitored for drift and marked "not a model feature".

## DR-2: choose the cancel-risk threshold by business cost
- **Context.** Only about 6.5% of orders are cancelled, so accuracy is meaningless and a missed cancellation (INR 120) costs eight times an unnecessary confirmation (INR 15).
- **Decision.** Pick the threshold with the lowest expected cost on training out-of-fold predictions (0.55), never on the test set.
- **Consequence.** On the test set the cost is INR 5267.6 per 1,000 orders against INR 5643.8 at 0.5. The price is low precision, which the oversight bands manage.

## DR-3: build_features is the first step of every saved pipeline
- **Context.** Training-serving skew happens when serving code re-implements the feature logic.
- **Decision.** Both pipelines start with `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`, so the API calls the same function and the training restaurant counts travel inside the pipeline. The service asserts this at start-up.
- **Consequence.** API and offline predictions are identical (difference 0.0 in `tests/api_checks.py`). Any change to feature code requires re-saving both pipelines.

## DR-4: support assistant defaults to retrieval with guardrails and a stub generator
- **Context.** The local 0.5B model sometimes wrote answers that reversed a policy (Part D), and its security classifier flagged nothing.
- **Decision.** The API uses the hybrid-plus-re-rank retriever, the similarity threshold 0.30, the keyword and heuristic injection guards and the output guard; the generator is the stub (quotes the best passage) unless `USE_LOCAL_MODEL=1`.
- **Consequence.** Answers are policy text, so they cannot invent amounts, but they are less conversational; out-of-scope questions that share vocabulary with the policies can still get an answer.

## DR-5: prediction logs hold no identifiers
- **Context.** Monitoring needs the model version, prediction, confidence and latency, not who placed the order.
- **Decision.** Log lines contain only those fields; request bodies, customer and order ids and question text are never written.
- **Consequence.** Logs cannot be joined back to customers (no debugging by customer), which is accepted in return for not holding personal data.

## Risk register

| risk | likelihood | impact | mitigation |
|---|---|---|---|
| Input drift (for example longer distances, more heavy rain) degrades both models | medium | high | PSI and KS monitoring with the retraining rule; release gates before every deployment |
| Low precision causes message fatigue for customers | high | medium | human-oversight bands; review the cost assumptions; re-tune the threshold after retraining |
| Small samples hide differences between cities | medium | medium | report positives per city; re-run the fairness table on more data before any decision |
| Support assistant gives a wrong or manipulated answer | high | high | retrieval-only answers, similarity threshold, input and output guards, human escalation; use a larger model before enabling generation |
| Personal data in free text or logs | low | high | output guard masks emails, phones and card numbers; no identifiers in logs |
| Training-serving skew after a code change | low | high | `build_features` inside the pipeline; API-versus-offline equality test in the release checks |
