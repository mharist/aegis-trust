"""
src/core/metrics.py — Lightweight thread-safe Prometheus text-format metrics.
"""

from collections import defaultdict
from threading import Lock


class MetricsRegistry:
    """In-memory thread-safe counter and latency summary registry."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._requests: dict[tuple[str, str, int], int] = defaultdict(int)
        self._duration_ms_sum: float = 0.0
        self._duration_ms_count: int = 0
        self._verifications: dict[str, int] = defaultdict(int)

    def record_request(self, method: str, path: str, status: int, duration_ms: float) -> None:
        with self._lock:
            self._requests[(method, path, status)] += 1
            self._duration_ms_sum += duration_ms
            self._duration_ms_count += 1

    def record_verification(self, is_deepfake: bool) -> None:
        label = "deepfake" if is_deepfake else "authentic"
        with self._lock:
            self._verifications[label] += 1

    def render_prometheus(self) -> str:
        lines: list[str] = [
            "# HELP aegistrust_requests_total Total HTTP requests handled.",
            "# TYPE aegistrust_requests_total counter",
        ]
        with self._lock:
            for (method, path, status), count in sorted(self._requests.items()):
                lines.append(
                    f'aegistrust_requests_total{{method="{method}",path="{path}",status="{status}"}} {count}'
                )
            lines.extend([
                "# HELP aegistrust_request_duration_ms Request latency in milliseconds.",
                "# TYPE aegistrust_request_duration_ms summary",
                f"aegistrust_request_duration_ms_sum {round(self._duration_ms_sum, 2)}",
                f"aegistrust_request_duration_ms_count {self._duration_ms_count}",
                "# HELP aegistrust_verifications_total Total claim verifications by verdict.",
                "# TYPE aegistrust_verifications_total counter",
            ])
            for verdict, count in sorted(self._verifications.items()):
                lines.append(f'aegistrust_verifications_total{{verdict="{verdict}"}} {count}')
        return "\n".join(lines) + "\n"


metrics = MetricsRegistry()
