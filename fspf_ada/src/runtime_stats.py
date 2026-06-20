"""Small runtime stage timing utility."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from contextlib import contextmanager

import numpy as np


class RuntimeStats:
    """Collect and periodically print per-stage latency statistics."""

    def __init__(self, enabled: bool = True, report_interval: float = 10.0, window: int = 300):
        self.enabled = enabled
        self.report_interval = report_interval
        self.samples = defaultdict(lambda: deque(maxlen=window))
        self.last_report = time.perf_counter()

    @contextmanager
    def stage(self, name: str):
        if not self.enabled:
            yield
            return

        start = time.perf_counter()
        try:
            yield
        finally:
            self.samples[name].append((time.perf_counter() - start) * 1000.0)

    def maybe_report(self, prefix: str = "[RuntimeStats]"):
        if not self.enabled:
            return

        now = time.perf_counter()
        if now - self.last_report < self.report_interval:
            return
        self.last_report = now

        parts = []
        for name in sorted(self.samples):
            values = np.asarray(self.samples[name], dtype=np.float32)
            if values.size == 0:
                continue
            parts.append(
                f"{name}:p50={np.percentile(values, 50):.1f}ms "
                f"p95={np.percentile(values, 95):.1f}ms"
            )
        if parts:
            print(prefix, " | ".join(parts))
