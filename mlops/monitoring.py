"""Small in-process counters, rolling flag gauge and latency distribution."""
from collections import deque
from threading import Lock
import numpy as np

class Metrics:
    def __init__(self):
        self.lock=Lock(); self.total_predictions=0; self.total_errors=0
        self.cancel_flags=deque(maxlen=100); self.latencies=deque(maxlen=10000)
    def record(self, endpoint, latency_ms, error=False, prediction=None):
        with self.lock:
            self.total_predictions += 1
            self.total_errors += int(bool(error))
            self.latencies.append(float(latency_ms))
            if endpoint == "/predict/cancel-risk": self.cancel_flags.append(bool(float(prediction)>=0.10))
    def record_error(self):
        with self.lock:
            self.total_errors += 1
    def snapshot(self):
        with self.lock:
            a=np.asarray(self.latencies,dtype=float)
            return {"total_predictions":self.total_predictions,"total_errors":self.total_errors,
                    "cancel_flag_share_last_100":float(np.mean(self.cancel_flags)) if self.cancel_flags else 0.0,
                    "latency_ms":{"p50":float(np.percentile(a,50)) if len(a) else 0.0,
                                   "p95":float(np.percentile(a,95)) if len(a) else 0.0,
                                   "p99":float(np.percentile(a,99)) if len(a) else 0.0}}
metrics=Metrics()
