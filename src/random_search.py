import random
from dataclasses import dataclass
from typing import Callable, Sequence


@dataclass
class RSResult:
    best_x: list[float]
    best_f: float
    evaluations: int
    history: list[float]


def run_random_search(
    objective_fn: Callable[[Sequence[float]], float],
    dim: int,
    low: float,
    high: float,
    seed: int,
    budget: int = 3040,
    step_record: int = 40,
) -> RSResult:
    """
    Базовий метод випадкового пошуку (Random Search) з фіксованим бюджетом.
    step_record визначає крок запису історії для зіставлення з поколіннями GA.
    """
    rng = random.Random(seed)
    best_x: list[float] = []
    best_f = float("inf")
    history: list[float] = []

    for eval_idx in range(1, budget + 1):
        candidate = [rng.uniform(low, high) for _ in range(dim)]
        val = objective_fn(candidate)
        if val < best_f:
            best_f = val
            best_x = candidate[:]

        if eval_idx % step_record == 0:
            history.append(best_f)

    return RSResult(
        best_x=best_x,
        best_f=best_f,
        evaluations=budget,
        history=history,
    )