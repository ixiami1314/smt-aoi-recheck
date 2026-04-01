import time
from collections import deque
from threading import Lock
from dataclasses import dataclass, field


@dataclass
class InferenceMetrics:
    """推理指标收集器"""
    _lock: Lock = field(default_factory=Lock)
    _total_requests: int = 0
    _total_errors: int = 0
    _total_latency_ms: float = 0.0
    _recent_latencies: deque = field(default_factory=lambda: deque(maxlen=1000))

    def record_inference(self, latency_ms: float, success: bool = True):
        with self._lock:
            self._total_requests += 1
            if not success:
                self._total_errors += 1
            self._total_latency_ms += latency_ms
            self._recent_latencies.append(latency_ms)

    def get_metrics(self) -> dict:
        with self._lock:
            recent = list(self._recent_latencies)
            avg_latency = (self._total_latency_ms / self._total_requests) if self._total_requests > 0 else 0
            recent_avg = (sum(recent) / len(recent)) if recent else 0
            p95 = sorted(recent)[int(len(recent) * 0.95)] if len(recent) >= 20 else 0

            return {
                "total_requests": self._total_requests,
                "total_errors": self._total_errors,
                "error_rate": round(self._total_errors / max(self._total_requests, 1) * 100, 2),
                "avg_latency_ms": round(avg_latency, 2),
                "recent_avg_latency_ms": round(recent_avg, 2),
                "p95_latency_ms": round(p95, 2),
            }

    def reset(self):
        with self._lock:
            self._total_requests = 0
            self._total_errors = 0
            self._total_latency_ms = 0.0
            self._recent_latencies.clear()


# 全局指标实例
inference_metrics = InferenceMetrics()
