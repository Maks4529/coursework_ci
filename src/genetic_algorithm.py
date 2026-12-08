import random
from dataclasses import dataclass
from typing import Callable, Sequence


@dataclass
class GAResult:
    best_x: list[float]
    best_f: float
    evaluations: int
    history: list[float]


def tournament_selection(
    population: list[list[float]],
    fitness_values: list[float],
    rng: random.Random,
    k: int = 3,
) -> list[float]:
    """Турнірна селекція з k випадкових кандидатів."""
    indices = rng.sample(range(len(population)), k)
    best_idx = min(indices, key=lambda idx: fitness_values[idx])
    return population[best_idx][:]


def arithmetic_crossover(
    p1: Sequence[float], p2: Sequence[float], rng: random.Random
) -> list[float]:
    """Арифметичне схрещування двох дійснокодових батьків."""
    alpha = rng.random()
    return [alpha * a + (1.0 - alpha) * b for a, b in zip(p1, p2)]


def gaussian_mutation(
    individual: list[float],
    mutation_prob: float,
    sigma: float,
    rng: random.Random,
) -> list[float]:
    """Покоординатна гаусівська мутація."""
    mutated = individual[:]
    for j in range(len(mutated)):
        if rng.random() < mutation_prob:
            mutated[j] += rng.gauss(0.0, sigma)
    return mutated


def run_ga(
    objective_fn: Callable[[Sequence[float]], float],
    clip_fn: Callable[[Sequence[float]], list[float]],
    dim: int,
    low: float,
    high: float,
    seed: int,
    pop_size: int = 40,
    generations: int = 75,
    mutation_prob: float = 0.25,
    sigma: float = 0.3,
    tournament_k: int = 3,
) -> GAResult:
    """
    Дійснокодовий генетичний алгоритм з елітизмом (1 найкраща особина).
    Загальний бюджет обчислень цільової функції: pop_size * (generations + 1).
    """
    rng = random.Random(seed)

    population = [
        [rng.uniform(low, high) for _ in range(dim)] for _ in range(pop_size)
    ]
    fitness = [objective_fn(ind) for ind in population]
    evaluations = pop_size

    best_idx = min(range(pop_size), key=lambda i: fitness[i])
    best_x = population[best_idx][:]
    best_f = fitness[best_idx]
    history = [best_f]

    for _ in range(generations):
        next_population = [best_x[:]]  # Елітизм: збереження найкращої особини

        while len(next_population) < pop_size:
            p1 = tournament_selection(population, fitness, rng, k=tournament_k)
            p2 = tournament_selection(population, fitness, rng, k=tournament_k)
            child = arithmetic_crossover(p1, p2, rng)
            child = gaussian_mutation(child, mutation_prob, sigma, rng)
            child = clip_fn(child)
            next_population.append(child)

        population = next_population
        fitness = [objective_fn(ind) for ind in population]
        evaluations += pop_size

        gen_best_idx = min(range(pop_size), key=lambda i: fitness[i])
        if fitness[gen_best_idx] < best_f:
            best_f = fitness[gen_best_idx]
            best_x = population[gen_best_idx][:]

        history.append(best_f)

    return GAResult(
        best_x=best_x,
        best_f=best_f,
        evaluations=evaluations,
        history=history,
    )