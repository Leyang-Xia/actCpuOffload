"""Historical compressed-size predictors for pre-allocation and overflow tracking."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
import math
from typing import Any


class SizePredictor(ABC):
    """Predict reserved allocation bytes for a tensor partition key."""

    def __init__(self) -> None:
        self.total_observations = 0
        self.overflow_events = 0
        self.total_overflow_bytes = 0
        self.total_reserved_waste_bytes = 0

    @abstractmethod
    def predict(self, key: Any, raw_bytes: int) -> int:
        """Predict reserved bytes before compression finishes."""

    @abstractmethod
    def observe(self, key: Any, actual_compressed_bytes: int, predicted_bytes: int | None = None) -> dict[str, int]:
        """Record actual compressed size and update prediction/overflow metrics."""


class LastStepPredictor(SizePredictor):
    """Predict next compressed size using the previous observation plus a linear safety margin."""

    def __init__(self, margin: float = 0.05) -> None:
        super().__init__()
        self.margin = float(margin)
        self._last: dict[Any, int] = {}

    def predict(self, key: Any, raw_bytes: int) -> int:
        prev = self._last.get(key)
        if prev is None:
            return raw_bytes
        return min(raw_bytes, max(1, int(math.ceil(prev * (1.0 + self.margin)))))

    def observe(self, key: Any, actual_compressed_bytes: int, predicted_bytes: int | None = None) -> dict[str, int]:
        pred = predicted_bytes if predicted_bytes is not None else self.predict(key, actual_compressed_bytes)
        self.total_observations += 1
        overflow = max(0, actual_compressed_bytes - pred)
        waste = max(0, pred - actual_compressed_bytes)
        if overflow > 0:
            self.overflow_events += 1
            self.total_overflow_bytes += overflow
        self.total_reserved_waste_bytes += waste
        self._last[key] = actual_compressed_bytes
        return {"predicted_bytes": pred, "overflow_bytes": overflow, "waste_bytes": waste}


class QuantilePredictor(SizePredictor):
    """Rolling-window empirical quantile predictor: C_pred = Q_q(C_{t-W}..C_{t-1})."""

    def __init__(
        self,
        window_size: int = 16,
        quantile: float = 0.99,
        safety_margin: float = 0.0,
    ) -> None:
        super().__init__()
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        if not (0.0 <= quantile <= 1.0):
            raise ValueError("quantile must lie in [0, 1]")
        self.window_size = int(window_size)
        self.quantile = float(quantile)
        self.safety_margin = float(safety_margin)
        self._history: dict[Any, deque[int]] = {}

    def predict(self, key: Any, raw_bytes: int) -> int:
        hist = self._history.get(key)
        if not hist:
            return raw_bytes
        ordered = sorted(hist)
        rank = int(math.ceil(self.quantile * len(ordered))) - 1
        idx = max(0, min(len(ordered) - 1, rank))
        est = int(math.ceil(ordered[idx] * (1.0 + self.safety_margin)))
        return min(raw_bytes, max(1, est))

    def observe(self, key: Any, actual_compressed_bytes: int, predicted_bytes: int | None = None) -> dict[str, int]:
        pred = predicted_bytes if predicted_bytes is not None else self.predict(key, actual_compressed_bytes)
        self.total_observations += 1
        overflow = max(0, actual_compressed_bytes - pred)
        waste = max(0, pred - actual_compressed_bytes)
        if overflow > 0:
            self.overflow_events += 1
            self.total_overflow_bytes += overflow
        self.total_reserved_waste_bytes += waste

        hist = self._history.get(key)
        if hist is None:
            hist = deque(maxlen=self.window_size)
            self._history[key] = hist
        hist.append(actual_compressed_bytes)
        return {"predicted_bytes": pred, "overflow_bytes": overflow, "waste_bytes": waste}
