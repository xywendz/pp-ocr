from __future__ import annotations

import threading
from typing import Any, Dict


class OcrTimingStats:
    """线程安全的 OCR 识别耗时累计统计。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._count = 0
        self._total_ms = 0.0
        self._min_ms = 0.0
        self._max_ms = 0.0
        self._last_ms = 0.0

    def record(self, elapsed_ms: float) -> None:
        value = max(0.0, float(elapsed_ms))
        with self._lock:
            if self._count == 0:
                self._min_ms = value
                self._max_ms = value
            else:
                self._min_ms = min(self._min_ms, value)
                self._max_ms = max(self._max_ms, value)
            self._count += 1
            self._total_ms += value
            self._last_ms = value

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            count = self._count
            total = self._total_ms
            avg = total / count if count else 0.0
            return {
                "count": count,
                "total_ms": round(total, 2),
                "avg_ms": round(avg, 2),
                "min_ms": round(self._min_ms, 2),
                "max_ms": round(self._max_ms, 2),
                "last_ms": round(self._last_ms, 2),
            }
