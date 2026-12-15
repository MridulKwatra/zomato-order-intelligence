# Part B, Stage 3: neural-network challenger for cancellation risk

## Model, parameters and training

Architecture: 36 inputs, 64 units, 32 units, 1 logit; BatchNorm before ReLU on both hidden layers; He (Kaiming normal) initial weights, zero biases. Trainable parameters by formula `(36x64+64) + 2x64 + (64x32+32) + 2x32 + (32x1+1)` = **4673**, equal to the summed `numel` of the model parameters (asserted).

Loss: binary cross-entropy with positive weight 14.28 (negatives / positives in the fitting part). Adam, learning rate 0.001, batches of 256, a `ReduceLROnPlateau` scheduler (halve after 3 epochs without validation PR-AUC gain). Validation: 20% of the training set, stratified, seed 42 (1914 rows); the preprocessing is fitted on the other 7654 rows only. Early stopping on validation PR-AUC, patience 8, at most 60 epochs.

Stopped after epoch **14**; best epoch **6** (validation PR-AUC 0.3282), whose weights are kept.

## Epoch table

| epoch | train_loss | val_loss | val_pr_auc | lr |
|---|---|---|---|---|
| 1 | 1.2617 | 1.0933 | 0.2133 | 0.0010 |
| 2 | 1.1184 | 1.0335 | 0.2667 | 0.0010 |
| 3 | 1.0697 | 1.0121 | 0.2888 | 0.0010 |
| 4 | 1.0445 | 1.0035 | 0.3056 | 0.0010 |
| 5 | 1.0182 | 1.0043 | 0.3125 | 0.0010 |
| 6 | 0.9967 | 0.9982 | 0.3282 | 0.0010 |
| 7 | 0.9814 | 1.0056 | 0.3233 | 0.0010 |
| 8 | 0.9654 | 1.0108 | 0.3250 | 0.0010 |
| 9 | 0.9536 | 1.0194 | 0.3199 | 0.0010 |
| 10 | 0.9397 | 1.0297 | 0.3192 | 0.0005 |
| 11 | 0.9298 | 1.0268 | 0.3184 | 0.0005 |
| 12 | 0.9194 | 1.0385 | 0.3156 | 0.0005 |
| 13 | 0.9098 | 1.0390 | 0.3161 | 0.0005 |
| 14 | 0.9061 | 1.0486 | 0.3131 | 0.0003 |

## Comparison on the test set

MLP threshold 0.65: lowest cost on the **validation** predictions (INR 4858.9 per 1000 orders), never looked up on the test set. The Stage 2 model keeps the threshold already saved in `models/cancel_threshold.json`.

| model | threshold | TP | FP | FN | precision | recall | test_pr_auc | cost_per_1000 |
|---|---|---|---|---|---|---|---|---|
| Stage 2: e) XGBoost scale_pos_weight | 0.5500 | 101 | 392 | 56 | 0.2049 | 0.6433 | 0.3222 | 5267.5585 |
| Stage 3: MLP | 0.6500 | 86 | 295 | 71 | 0.2257 | 0.5478 | 0.2956 | 5411.7893 |

## Saved artefact

`models/cancel_mlp.pt` (weights, input size and threshold) with the fitted preprocessing in `models/cancel_mlp_preprocessor.joblib`. Reloaded into a fresh model: largest difference in test probabilities 0.00e+00 (asserted below 1e-6). Epoch history: `experiments/mlp_training_history.csv`.

<!-- ANALYSIS: written by me, kept when the script is re-run -->

What happened in training: The network's best validation PR-AUC was 0.3282, at epoch 6. Training stopped at epoch 14 because validation PR-AUC did not improve for 8 epochs, and the weights from epoch 6 were kept. With 4,673 parameters, about 7,650 fitting rows and only 6.5% positives, the network overfits quickly, so early stopping was necessary.

Comparison with Stage 2: On the test set the MLP has PR-AUC 0.2956 against 0.3222 for XGBoost. Its expected cost is INR 5,411.8 per 1,000 orders against INR 5,267.6. XGBoost catches more cancellations (recall 0.643 against 0.548, 101 against 86 of the 157 cancelled orders), while the MLP is slightly more precise (0.226 against 0.205). A missed cancellation costs INR 120 and an unnecessary call only INR 15, so recall matters more here.

Recommendation (about 115 words): Keep the XGBoost model from Stage 2 as the production model. On the test set it has the higher PR-AUC (0.3222 against 0.2956) and the lower expected cost (INR 5,267.6 against INR 5,411.8 per 1,000 orders), and it catches more cancellations (101 against 86 of 157). The network stopped improving after epoch 6 and overfitted soon after, which is expected with 4,673 parameters and about 7,650 rows, so more capacity is not the fix. The gap is small and rests on one test split, so I would not call the MLP bad, only not better. The XGBoost model is also smaller, quicker to serve and explainable with SHAP. I would revisit a neural model only with much more data or richer features.What happened in training: The network reached its best validation PR-AUC (0.3282) at epoch 6 and stopped at epoch 14, because validation PR-AUC stopped improving for 8 epochs. With 4,673 parameters and about 7,650 training rows, and only 6.5% positives, it overfits quickly, so early stopping and keeping the best epoch were necessary.

Comparison: On the test set the MLP has PR-AUC 0.2956 against 0.3222 for XGBoost, and costs INR 5,411.8 per 1,000 orders against INR 5,267.6. XGBoost catches more cancellations (recall 0.643 vs 0.548) at slightly lower precision (0.205 vs 0.226). Since a missed cancellation costs INR 120 and an unnecessary call only INR 15, recall matters more here.

Recommendation: Keep the XGBoost model. It is cheaper and ranks better on this tabular data, it is smaller, and it can be explained with SHAP. The MLP gives no gain to justify its extra complexity. I would revisit it only with much more data. The gap is small, so with one test split I would not claim it is large.
