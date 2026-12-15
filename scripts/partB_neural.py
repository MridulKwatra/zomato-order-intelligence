"""Part B, Stage 3: PyTorch MLP challenger for cancellation risk.
Run: PYTHONPATH=. python scripts/partB_neural.py"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.features import build_features, make_freq_counts, make_preprocessor
from src.reporting import md_table, write_report

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(False)
for d in ["reports", "models", "experiments"]:
    os.makedirs(d, exist_ok=True)

COST_FN, COST_FP = 120, 15
TARGET = "cancelled"
MAX_EPOCHS, PATIENCE, BATCH = 60, 8, 256
OUT = ["# Part B, Stage 3: neural-network challenger for cancellation risk\n"]


def section(title, body):
    OUT.append(f"\n## {title}\n\n{body}\n")


train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

# ---------------------------------------------------------------- data: 80/20 stratified validation split of TRAIN
fit_df, val_df = train_test_split(train, test_size=0.2, stratify=train[TARGET], random_state=SEED)
y_fit, y_val, y_test = (d[TARGET].to_numpy().astype(np.float32) for d in (fit_df, val_df, test))
# preprocessing is fitted on the 80% part only, so nothing from the validation rows or the test set leaks in
prep = Pipeline([("features", FunctionTransformer(build_features, kw_args={"freq_counts": make_freq_counts(fit_df)})),
                 ("prep", make_preprocessor(False))]).fit(fit_df)


def tens(df):
    X = prep.transform(df)
    X = X.toarray() if hasattr(X, "toarray") else X
    return torch.tensor(np.asarray(X, dtype=np.float32))


X_fit, X_val, X_test = tens(fit_df), tens(val_df), tens(test)
D = X_fit.shape[1]
print(f"fit {len(fit_df)} / validation {len(val_df)} / test {len(test)} rows; {D} input features; "
      f"positive rate fit {y_fit.mean():.4f}, val {y_val.mean():.4f}")


# ---------------------------------------------------------------- model
class CancelMLP(nn.Module):
    """D -> 64 -> 32 -> 1; BatchNorm before ReLU on both hidden layers; outputs a logit."""

    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Linear(32, 1))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")      # He initialisation
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x).squeeze(1)


model = CancelMLP(D)
# parameters by formula: Linear = in*out + out; BatchNorm trainable = 2 per unit (scale and shift; running stats are buffers)
formula = (D * 64 + 64) + 2 * 64 + (64 * 32 + 32) + 2 * 32 + (32 * 1 + 1)
counted = sum(p.numel() for p in model.parameters())
assert formula == counted, (formula, counted)
print(f"parameters: formula {formula} == counted {counted}")

pos_weight = torch.tensor((1 - y_fit.mean()) / y_fit.mean(), dtype=torch.float32)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)                       # weighted binary cross-entropy
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
loader = DataLoader(TensorDataset(X_fit, torch.tensor(y_fit)), batch_size=BATCH, shuffle=True,
                    generator=torch.Generator().manual_seed(SEED))


def predict_proba(m, X):
    m.eval()
    with torch.no_grad():
        return torch.sigmoid(m(X)).numpy()


def val_loss(m):
    m.eval()
    with torch.no_grad():
        return float(loss_fn(m(X_val), torch.tensor(y_val)))


# ---------------------------------------------------------------- training loop with early stopping on validation PR-AUC
hist, best_ap, best_state, best_epoch, wait = [], -1.0, None, 0, 0
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    tot, n = 0.0, 0
    for xb, yb in loader:
        opt.zero_grad()                  # 1 clear old gradients
        out = model(xb)                  # 2 forward pass
        loss = loss_fn(out, yb)          # 3 loss
        loss.backward()                  # 4 backward pass
        opt.step()                       # 5 update weights
        tot += loss.item() * len(xb)
        n += len(xb)
    ap = average_precision_score(y_val, predict_proba(model, X_val))
    sched.step(ap)
    hist.append({"epoch": epoch, "train_loss": tot / n, "val_loss": val_loss(model), "val_pr_auc": ap,
                 "lr": opt.param_groups[0]["lr"]})
    if ap > best_ap + 1e-6:
        best_ap, best_epoch, wait = ap, epoch, 0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        wait += 1
        if wait >= PATIENCE:
            break
stopped = epoch
model.load_state_dict(best_state)                  # keep the best epoch, not the last
hist_df = pd.DataFrame(hist)
hist_df.to_csv("experiments/mlp_training_history.csv", index=False)
print(f"stopped after epoch {stopped}; best epoch {best_epoch} with validation PR-AUC {best_ap:.4f}")
section("Model, parameters and training",
        f"Architecture: {D} inputs, 64 units, 32 units, 1 logit; BatchNorm before ReLU on both hidden layers; He (Kaiming "
        f"normal) initial weights, zero biases. Trainable parameters by formula "
        f"`({D}x64+64) + 2x64 + (64x32+32) + 2x32 + (32x1+1)` = **{formula}**, equal to the summed `numel` of the model "
        f"parameters (asserted).\n\nLoss: binary cross-entropy with positive weight {float(pos_weight):.2f} "
        f"(negatives / positives in the fitting part). Adam, learning rate 0.001, batches of {BATCH}, a "
        f"`ReduceLROnPlateau` scheduler (halve after 3 epochs without validation PR-AUC gain). Validation: 20% of the "
        f"training set, stratified, seed 42 ({len(val_df)} rows); the preprocessing is fitted on the other "
        f"{len(fit_df)} rows only. Early stopping on validation PR-AUC, patience {PATIENCE}, at most {MAX_EPOCHS} epochs.\n\n"
        f"Stopped after epoch **{stopped}**; best epoch **{best_epoch}** (validation PR-AUC {best_ap:.4f}), whose weights are kept.")
section("Epoch table", md_table(hist_df))

# ---------------------------------------------------------------- threshold chosen on validation predictions only
p_val = predict_proba(model, X_val)
grid = np.round(np.arange(0.05, 0.951, 0.01), 2)


def cost1000(y, p, t):
    pred = p >= t
    fn = int(((y == 1) & ~pred).sum()); fp = int(((y == 0) & pred).sum())
    return (COST_FN * fn + COST_FP * fp) / len(y) * 1000


val_costs = np.array([cost1000(y_val, p_val, t) for t in grid])
thr_mlp = float(grid[int(np.argmin(val_costs))])                 # first minimum = lowest threshold

# ---------------------------------------------------------------- test comparison with the best Stage 2 model
p_mlp = predict_proba(model, X_test)
s2 = joblib.load("models/cancel_pipeline.joblib")
thr_s2 = json.load(open("models/cancel_threshold.json"))
p_s2 = s2.predict_proba(test)[:, 1]


def row(name, p, thr):
    pred = p >= thr
    tp = int(((y_test == 1) & pred).sum()); fp = int(((y_test == 0) & pred).sum()); fn = int(((y_test == 1) & ~pred).sum())
    return {"model": name, "threshold": thr, "TP": tp, "FP": fp, "FN": fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn),
            "test_pr_auc": average_precision_score(y_test, p), "cost_per_1000": cost1000(y_test, p, thr)}


cmp_df = pd.DataFrame([row(f"Stage 2: {thr_s2['model']}", p_s2, thr_s2["threshold"]), row("Stage 3: MLP", p_mlp, thr_mlp)])
print(cmp_df.round(4).to_string(index=False))
section("Comparison on the test set",
        f"MLP threshold {thr_mlp:.2f}: lowest cost on the **validation** predictions (INR {val_costs.min():.1f} per 1000 orders), "
        f"never looked up on the test set. The Stage 2 model keeps the threshold already saved in "
        f"`models/cancel_threshold.json`.\n\n{md_table(cmp_df)}")

# ---------------------------------------------------------------- save and reload
path = "models/cancel_mlp.pt"
torch.save({"state_dict": model.state_dict(), "input_dim": D, "threshold": thr_mlp}, path)
joblib.dump(prep, "models/cancel_mlp_preprocessor.joblib", compress=3)
ck = torch.load(path, map_location="cpu")
again = CancelMLP(ck["input_dim"]); again.load_state_dict(ck["state_dict"])
diff = float(np.abs(predict_proba(again, X_test) - p_mlp).max())
assert diff < 1e-6, diff
print(f"reloaded weights reproduce test probabilities (max abs difference {diff:.2e}); saved {path}")
section("Saved artefact",
        f"`{path}` (weights, input size and threshold) with the fitted preprocessing in "
        f"`models/cancel_mlp_preprocessor.joblib`. Reloaded into a fresh model: largest difference in test probabilities "
        f"{diff:.2e} (asserted below 1e-6). Epoch history: `experiments/mlp_training_history.csv`.")
write_report("reports/partB_neural_challenger.md", "".join(OUT))
print("report written: reports/partB_neural_challenger.md")