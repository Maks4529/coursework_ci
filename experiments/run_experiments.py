import csv
import os
import time
import numpy as np
import matplotlib.pyplot as plt

from src.objective import rastrigin, clip_vector, LOW, HIGH, DIM
from src.genetic_algorithm import run_ga
from src.random_search import run_random_search
from src.metrics import compute_summary_stats

RESULTS_DIR = "results"
SEEDS = list(range(100, 130))  # 30 незалежних запусків (seed 100..129)


def ensure_results_dir() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)


def save_raw_csv(filename: str, rows: list[dict]) -> None:
    filepath = os.path.join(RESULTS_DIR, filename)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_rastrigin_surface() -> None:
    """Графік 1: 3D-поверхня та контурна карта функції Растрігіна."""
    x = np.linspace(LOW, HIGH, 250)
    y = np.linspace(LOW, HIGH, 250)
    X, Y = np.meshgrid(x, y)
    Z = 20.0 + (X**2 - 10.0 * np.cos(2.0 * np.pi * X)) + (Y**2 - 10.0 * np.cos(2.0 * np.pi * Y))

    fig = plt.figure(figsize=(13, 5.5))

    # 3D поверхня
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    surf = ax1.plot_surface(X, Y, Z, cmap="viridis", edgecolor="none", alpha=0.9)
    ax1.set_title("3D-поверхня функції Растрігіна (d=2)", fontsize=11)
    ax1.set_xlabel("x1")
    ax1.set_ylabel("x2")
    ax1.set_zlabel("f(x1, x2)")
    fig.colorbar(surf, ax=ax1, shrink=0.55, aspect=12)

    # Контурний графік
    ax2 = fig.add_subplot(1, 2, 2)
    contour = ax2.contourf(X, Y, Z, levels=35, cmap="viridis")
    ax2.plot(0, 0, "r*", markersize=12, label="Глобальний мінімум (0, 0)")
    ax2.set_title("Лінії рівня функції Растрігіна", fontsize=11)
    ax2.set_xlabel("x1")
    ax2.set_ylabel("x2")
    ax2.legend(loc="upper right")
    fig.colorbar(contour, ax=ax2, shrink=0.8)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "fig1_rastrigin_surface.png"), dpi=300)
    plt.close()


def plot_convergence(ga_histories: np.ndarray, rs_histories: np.ndarray) -> None:
    """Графік 2: Криві збіжності GA проти Random Search (середнє +/- std)."""
    evals_axis = np.arange(1, ga_histories.shape[1] + 1) * 40

    ga_mean = np.mean(ga_histories, axis=0)
    ga_std = np.std(ga_histories, axis=0)

    rs_mean = np.mean(rs_histories, axis=0)
    rs_std = np.std(rs_histories, axis=0)

    plt.figure(figsize=(9, 5.5))
    plt.plot(evals_axis, ga_mean, label="Генетичний алгоритм (GA, середнє)", color="#1f77b4", linewidth=2)
    plt.fill_between(
        evals_axis,
        np.maximum(0, ga_mean - ga_std),
        ga_mean + ga_std,
        color="#1f77b4",
        alpha=0.2,
        label="GA (±1 std)",
    )

    plt.plot(evals_axis, rs_mean, label="Випадковий пошук (Random Search, середнє)", color="#d62728", linewidth=2, linestyle="--")
    plt.fill_between(
        evals_axis,
        np.maximum(0, rs_mean - rs_std),
        rs_mean + rs_std,
        color="#d62728",
        alpha=0.15,
        label="Random Search (±1 std)",
    )

    plt.title("Порівняння збіжності GA та Random Search (30 запусків)", fontsize=12)
    plt.xlabel("Кількість обчислень цільової функції", fontsize=11)
    plt.ylabel("Найкраще знайдене значення f(x)", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "fig2_convergence_comparison.png"), dpi=300)
    plt.close()


def plot_boxplots(data_dict: dict[str, list[float]], filename: str, title: str) -> None:
    """Побудова діаграм розмаху (boxplot) для серій запусків."""
    plt.figure(figsize=(9.5, 5.5))
    labels = list(data_dict.keys())
    values = [data_dict[k] for k in labels]

    box = plt.boxplot(values, tick_labels=labels, patch_artist=True, showmeans=True)
    colors = ["#4c72b0", "#55a868", "#c44e52", "#8172b3"]
    for patch, color in zip(box["boxes"], colors * 2):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)

    plt.title(title, fontsize=12)
    plt.ylabel("Фінальне значення цільової функції f_best", fontsize=11)
    plt.grid(True, axis="y", linestyle=":", alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=300)
    plt.close()


def main() -> None:
    ensure_results_dir()
    raw_records = []
    summary_rows = []

    # 1. Основний експеримент: GA (N=40, G=75, pm=0.25, sigma=0.3) vs Random Search (budget=3040)
    ga_base_vals, ga_base_hist, ga_times = [], [], []
    rs_base_vals, rs_base_hist, rs_times = [], [], []

    for seed in SEEDS:
        t0 = time.perf_counter()
        ga_res = run_ga(
            rastrigin, clip_vector, DIM, LOW, HIGH, seed=seed,
            pop_size=40, generations=75, mutation_prob=0.25, sigma=0.3
        )
        t_ga = (time.perf_counter() - t0) * 1000.0
        ga_base_vals.append(ga_res.best_f)
        ga_base_hist.append(ga_res.history)
        ga_times.append(t_ga)
        raw_records.append({
            "experiment": "Main_GA_N40_pm0.25",
            "seed": seed,
            "x1": round(ga_res.best_x[0], 6),
            "x2": round(ga_res.best_x[1], 6),
            "f_best": round(ga_res.best_f, 8),
            "evals": ga_res.evaluations,
            "time_ms": round(t_ga, 3),
        })

        t0 = time.perf_counter()
        rs_res = run_random_search(rastrigin, DIM, LOW, HIGH, seed=seed, budget=3040, step_record=40)
        t_rs = (time.perf_counter() - t0) * 1000.0
        rs_base_vals.append(rs_res.best_f)
        rs_base_hist.append(rs_res.history)
        rs_times.append(t_rs)
        raw_records.append({
            "experiment": "Baseline_RandomSearch",
            "seed": seed,
            "x1": round(rs_res.best_x[0], 6),
            "x2": round(rs_res.best_x[1], 6),
            "f_best": round(rs_res.best_f, 8),
            "evals": rs_res.evaluations,
            "time_ms": round(t_rs, 3),
        })

    # 2. Аналіз чутливості №1: Розмір популяції N (бюджет вирівняно до 3040 оцінок)
    # N=20 -> G=151 (20*152=3040); N=40 -> G=75 (40*76=3040); N=80 -> G=37 (80*38=3040)
    pop_configs = [
        ("Pop_N20_G151", 20, 151),
        ("Pop_N40_G75", 40, 75),
        ("Pop_N80_G37", 80, 37),
    ]
    pop_results_map = {}

    for label, n_pop, n_gen in pop_configs:
        vals, times = [], []
        for seed in SEEDS:
            t0 = time.perf_counter()
            res = run_ga(
                rastrigin, clip_vector, DIM, LOW, HIGH, seed=seed,
                pop_size=n_pop, generations=n_gen, mutation_prob=0.25, sigma=0.3
            )
            dt = (time.perf_counter() - t0) * 1000.0
            vals.append(res.best_f)
            times.append(dt)
            raw_records.append({
                "experiment": label,
                "seed": seed,
                "x1": round(res.best_x[0], 6),
                "x2": round(res.best_x[1], 6),
                "f_best": round(res.best_f, 8),
                "evals": res.evaluations,
                "time_ms": round(dt, 3),
            })
        pop_results_map[label] = vals
        st = compute_summary_stats(vals)
        st["config"] = label
        st["budget"] = n_pop * (n_gen + 1)
        st["mean_time_ms"] = float(np.mean(times))
        summary_rows.append(st)

    # 3. Аналіз чутливості №2: Імовірність мутації pm in {0.05, 0.25, 0.50}
    mut_configs = [
        ("Mut_pm0.05", 0.05),
        ("Mut_pm0.25", 0.25),
        ("Mut_pm0.50", 0.50),
    ]
    mut_results_map = {}

    for label, pm in mut_configs:
        vals, times = [], []
        for seed in SEEDS:
            t0 = time.perf_counter()
            res = run_ga(
                rastrigin, clip_vector, DIM, LOW, HIGH, seed=seed,
                pop_size=40, generations=75, mutation_prob=pm, sigma=0.3
            )
            dt = (time.perf_counter() - t0) * 1000.0
            vals.append(res.best_f)
            times.append(dt)
            raw_records.append({
                "experiment": label,
                "seed": seed,
                "x1": round(res.best_x[0], 6),
                "x2": round(res.best_x[1], 6),
                "f_best": round(res.best_f, 8),
                "evals": res.evaluations,
                "time_ms": round(dt, 3),
            })
        mut_results_map[label] = vals
        st = compute_summary_stats(vals)
        st["config"] = label
        st["budget"] = 3040
        st["mean_time_ms"] = float(np.mean(times))
        summary_rows.append(st)

    # Додаємо Random Search до зведеної таблиці
    rs_st = compute_summary_stats(rs_base_vals)
    rs_st["config"] = "Baseline_RandomSearch"
    rs_st["budget"] = 3040
    rs_st["mean_time_ms"] = float(np.mean(rs_times))
    summary_rows.insert(0, rs_st)

    # Збереження CSV
    save_raw_csv("all_runs_raw.csv", raw_records)
    save_raw_csv("summary_statistics.csv", summary_rows)

    # Генерація 4 графіків
    plot_rastrigin_surface()
    plot_convergence(np.array(ga_base_hist), np.array(rs_base_hist))
    plot_boxplots(
        {"Random Search": rs_base_vals, "GA (N=40, pm=0.25)": ga_base_vals},
        "fig3_main_boxplot.png",
        "Розподіл фінальних значень f_best: GA проти Random Search (30 запусків)",
    )
    plot_boxplots(
        {
            "N=20, G=151": pop_results_map["Pop_N20_G151"],
            "N=40, G=75": pop_results_map["Pop_N40_G75"],
            "N=80, G=37": pop_results_map["Pop_N80_G37"],
            "pm=0.05": mut_results_map["Mut_pm0.05"],
            "pm=0.25": mut_results_map["Mut_pm0.25"],
            "pm=0.50": mut_results_map["Mut_pm0.50"],
        },
        "fig4_sensitivity_boxplots.png",
        "Аналіз чутливості GA до розміру популяції N та імовірності мутації pm",
    )

    # Вивід зведеної таблиці в консоль
    print("\n=== ЗВЕДЕНІ РЕЗУЛЬТАТИ ЕКСПЕРИМЕНТІВ (30 ЗАПУСКІВ, БЮДЖЕТ = 3040) ===")
    header = f"{'Конфігурація':<24} | {'Mean f':<10} | {'Std':<10} | {'Median':<10} | {'Min (Best)':<10} | {'Max (Worst)':<11} | {'Success %':<9} | {'Time (ms)':<9}"
    print(header)
    print("-" * len(header))
    for r in summary_rows:
        print(
            f"{r['config']:<24} | {r['mean']:<10.5f} | {r['std']:<10.5f} | {r['median']:<10.5f} | "
            f"{r['min']:<10.5f} | {r['max']:<11.5f} | {r['success_rate']:<9.1f} | {r['mean_time_ms']:<9.2f}"
        )


if __name__ == "__main__":
    main()