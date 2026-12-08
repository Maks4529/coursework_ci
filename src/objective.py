import math
from typing import Sequence

LOW: float = -5.12
HIGH: float = 5.12
DIM: int = 2


def rastrigin(x: Sequence[float]) -> float:
    """Обчислення значення d-вимірної функції Растрігіна."""
    d = len(x)
    return 10.0 * d + sum(v * v - 10.0 * math.cos(2.0 * math.pi * v) for v in x)


def clip_vector(x: Sequence[float], low: float = LOW, high: float = HIGH) -> list[float]:
    """Обрізання координат вектора до допустимого гіперкуба [low, high]^d."""
    return [max(low, min(high, float(v))) for v in x]