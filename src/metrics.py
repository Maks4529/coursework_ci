import statistics
from typing import Sequence


def compute_summary_stats(
    values: Sequence[float], success_threshold: float = 1e-2
) -> dict[str, float]:
    """Розрахунок зведеної статистики по серії незалежних запусків."""
    n = len(values)
    mean_val = statistics.mean(values)
    std_val = statistics.stdev(values) if n > 1 else 0.0
    median_val = statistics.median(values)
    min_val = min(values)
    max_val = max(values)
    success_count = sum(1 for v in values if v < success_threshold)
    success_rate = (success_count / n) * 100.0

    return {
        "mean": mean_val,
        "std": std_val,
        "median": median_val,
        "min": min_val,
        "max": max_val,
        "success_rate": success_rate,
    }