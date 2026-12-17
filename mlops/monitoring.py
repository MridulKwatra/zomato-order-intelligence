"""Structured prediction logging and in-process metrics: a counter, a gauge and a latency distribution."""
import json
import os
import threading
from collections import deque
from datetime import datetime, timezone

import numpy as np

LOG_PATH = os.environ.get("LOG_PATH", "logs/predictions.jsonl")
BUCKETS_MS = [5, 10, 25, 50, 100, 250, 500, 1000]


def log_prediction(endpoint, model_version, prediction, confidence, latency_ms, path=None):
    """One JSON line per prediction. The request body, personal data and keys are never written."""
    path = path or LOG_PATH
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    line = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "model_version": model_version, "endpoint": endpoint, "prediction": prediction,
            "confidence": None if confidence is None else round(float(confidence), 6),
            "latency_ms": round(float(latency_ms), 3)}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
    return line


class Metrics:
    """Counter: total predictions and total errors. Gauge: share of the last 100 cancel-risk predictions that were
    flagged. Latency distribution: percentiles plus a bucket histogram."""

    def __init__(self, window=100):
        self._lock = threading.Lock()
        self.total_predictions = 0
        self.total_errors = 0
        self.flags = deque(maxlen=window)
        self.latencies = []

    def observe(self, latency_ms, flagged=None):
        with self._lock:
            self.total_predictions += 1
            self.latencies.append(float(latency_ms))
            if flagged is not None:
                self.flags.append(1 if flagged else 0)

    def error(self):
        with self._lock:
            self.total_errors += 1

    def reset(self):
        with self._lock:
            self.total_predictions = self.total_errors = 0
            self.flags.clear()
            self.latencies.clear()

    def snapshot(self):
        with self._lock:
            lat = np.array(self.latencies) if self.latencies else np.array([0.0])
            hist = {f"<= {b} ms": int((lat <= b).sum()) for b in BUCKETS_MS}
            return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                    "flagged_share_last_100": (sum(self.flags) / len(self.flags)) if self.flags else None,
                    "latency_ms": {"count": len(self.latencies), "mean": float(lat.mean()),
                                   "p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
                                   "p99": float(np.percentile(lat, 99)), "max": float(lat.max())},
                    "latency_histogram_cumulative": hist}


METRICS = Metrics()
