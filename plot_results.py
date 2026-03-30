"""
Скрипт для построения графиков зависимости времени сортировки от количества элементов.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np

# Теоретическая сложность алгоритмов
THEORETICAL_COMPLEXITY = {
    "bubble_sort": {"best": "O(n)", "average": "O(n²)", "worst": "O(n²)"},
    "insertion_sort": {"best": "O(n)", "average": "O(n²)", "worst": "O(n²)"},
    "shell_sort": {"best": "O(n log n)", "average": "O(n log² n)", "worst": "O(n²)"},
    "quick_sort_recursive": {
        "best": "O(n log n)",
        "average": "O(n log n)",
        "worst": "O(n²)",
    },
    "quick_sort_iterative": {
        "best": "O(n log n)",
        "average": "O(n log n)",
        "worst": "O(n²)",
    },
    "radix_sort_msb": {"best": "O(d*n)", "average": "O(d*n)", "worst": "O(d*n)"},
    "radix_sort_lsb": {"best": "O(d*n)", "average": "O(d*n)", "worst": "O(d*n)"},
}

# Цвета для алгоритмов и случаев (алгоритм -> случай -> цвет)
COLORS = {
    "bubble_sort": {"best": "#27ae60", "average": "#f39c12", "worst": "#c0392b"},
    "insertion_sort": {"best": "#27ae60", "average": "#f39c12", "worst": "#c0392b"},
    "shell_sort": {"best": "#27ae60", "average": "#f39c12", "worst": "#c0392b"},
    "quick_sort_recursive": {
        "best": "#27ae60",
        "average": "#f39c12",
        "worst": "#c0392b",
    },
    "quick_sort_iterative": {
        "best": "#27ae60",
        "average": "#f39c12",
        "worst": "#c0392b",
    },
    "radix_sort_msb": {"best": "#27ae60", "average": "#f39c12", "worst": "#c0392b"},
    "radix_sort_lsb": {"best": "#27ae60", "average": "#f39c12", "worst": "#c0392b"},
}

# Базовые цвета для алгоритмов (для сравнения на одном графике)
BASE_COLORS = {
    "bubble_sort": "#e74c3c",
    "insertion_sort": "#e67e22",
    "shell_sort": "#f1c40f",
    "quick_sort_recursive": "#2ecc71",
    "quick_sort_iterative": "#1abc9c",
    "radix_sort_msb": "#3498db",
    "radix_sort_lsb": "#9b59b6",
}

# Названия алгоритмов для отображения на графиках
ALGO_NAMES = {
    "bubble_sort": "Пузырьковая",
    "insertion_sort": "Вставками",
    "shell_sort": "Шелла",
    "quick_sort_recursive": "Быстрая (рекур.)",
    "quick_sort_iterative": "Быстрая (итер.)",
    "radix_sort_msb": "Поразрядная MSB",
    "radix_sort_lsb": "Поразрядная LSB",
}

# Названия случаев
CASE_NAMES = {
    "best": "Лучший случай",
    "average": "Средний случай",
    "worst": "Худший случай",
}


def load_results(filename: str = "benchmark_results.json") -> Dict[str, Any]:
    """
    Загружает результаты бенчмарков из JSON файла.
    """
    with open(filename, "r") as f:
        return json.load(f)


def calculate_theoretical_values(
    sizes: List[int], complexity: str, max_time: float
) -> List[float]:
    """
    Вычисляет теоретические значения для заданной сложности.
    Нормализует относительно максимального времени.
    """
    if complexity == "O(n)":
        values = [n for n in sizes]
    elif complexity == "O(n²)":
        values = [n**2 for n in sizes]
    elif complexity == "O(n log n)":
        values = [n * np.log2(n) if n > 1 else 1 for n in sizes]
    elif complexity == "O(n log² n)":
        values = [n * (np.log2(n) ** 2) if n > 1 else 1 for n in sizes]
    elif complexity == "O(d*n)":
        # d - количество разрядов, примерно log10(n)
        values = [n * len(str(n)) if n > 0 else 1 for n in sizes]
    else:
        values = sizes

    # Нормализация для отображения на графике
    if max(values) > 0:
        values = [v / max(values) * max_time * 1.2 for v in values]

    return values


def plot_all_algorithms_by_case(
    results: Dict[str, Any], output_dir: str = "plots"
) -> None:
    """
    Строит графики для каждого случая отдельно, сравнивая все алгоритмы.
    """
    Path(output_dir).mkdir(exist_ok=True)

    for case_type in ["best", "average", "worst"]:
        plt.figure(figsize=(14, 8))

        for algo_name, algo_data in results.items():
            if case_type not in algo_data:
                continue

            sizes = algo_data[case_type]["sizes"]
            times = algo_data[case_type]["times"]

            plt.plot(
                sizes,
                times,
                marker="o",
                linewidth=2,
                markersize=6,
                label=ALGO_NAMES[algo_name],
                color=BASE_COLORS.get(algo_name, "gray"),
            )

        plt.xlabel("Количество элементов (n)", fontsize=12)
        plt.ylabel("Время (секунды)", fontsize=12)
        plt.title(
            f"{CASE_NAMES[case_type]}\nСравнение всех алгоритмов сортировки",
            fontsize=14,
        )
        plt.legend(loc="upper left", fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        filename = f"{output_dir}/comparison_{case_type}.png"
        plt.savefig(filename, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Сохранен график: {filename}")


def plot_individual_algorithms(
    results: Dict[str, Any], output_dir: str = "plots"
) -> None:
    """
    Строит отдельные графики для каждого алгоритма со всеми тремя случаями.
    """
    Path(output_dir).mkdir(exist_ok=True)

    for algo_name, algo_data in results.items():
        plt.figure(figsize=(12, 7))

        for case_type in ["best", "average", "worst"]:
            if case_type not in algo_data:
                continue

            sizes = algo_data[case_type]["sizes"]
            times = algo_data[case_type]["times"]

            plt.plot(
                sizes,
                times,
                marker="o",
                linewidth=2,
                markersize=6,
                label=f"{CASE_NAMES[case_type]} ({THEORETICAL_COMPLEXITY[algo_name][case_type]})",
                color=COLORS[algo_name][case_type],
            )

        # Добавляем теоретическую кривую для худшего случая
        if "worst" in algo_data:
            sizes = algo_data["worst"]["sizes"]
            max_time = (
                max(algo_data["worst"]["times"]) * 1.5
                if algo_data["worst"]["times"]
                else 1
            )
            complexity = THEORETICAL_COMPLEXITY[algo_name]["worst"]
            theoretical = calculate_theoretical_values(sizes, complexity, max_time)

            plt.plot(
                sizes,
                theoretical,
                linestyle="--",
                linewidth=2,
                label=f"Теоретическая {complexity}",
                color="black",
                alpha=0.5,
            )

        plt.xlabel("Количество элементов (n)", fontsize=12)
        plt.ylabel("Время (секунды)", fontsize=12)
        plt.title(
            f"{ALGO_NAMES[algo_name]}\nСравнение с теоретической сложностью",
            fontsize=14,
        )
        plt.legend(loc="upper left", fontsize=9)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        filename = f"{output_dir}/{algo_name}.png"
        plt.savefig(filename, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Сохранен график: {filename}")


# ЗАКОММЕНТИРОВАНО: plot_comparison_fast_algorithms
# def plot_comparison_fast_algorithms(results: Dict[str, Any], output_dir: str = "plots") -> None:
#     """
#     Строит сравнительный график только для эффективных алгоритмов (O(n log n)).
#     """
#     Path(output_dir).mkdir(exist_ok=True)
#
#     fast_algos = ["shell_sort", "quick_sort_recursive", "quick_sort_iterative",
#                   "radix_sort_msb", "radix_sort_lsb"]
#
#     for case_type in ["best", "average", "worst"]:
#         plt.figure(figsize=(12, 7))
#
#         for algo_name in fast_algos:
#             if algo_name not in results or case_type not in results[algo_name]:
#                 continue
#
#             sizes = results[algo_name][case_type]["sizes"]
#             times = results[algo_name][case_type]["times"]
#
#             plt.plot(
#                 sizes, times,
#                 marker='s',
#                 linewidth=2,
#                 markersize=6,
#                 label=ALGO_NAMES[algo_name],
#                 color=BASE_COLORS.get(algo_name, 'gray')
#             )
#
#         plt.xlabel("Количество элементов (n)", fontsize=12)
#         plt.ylabel("Время (секунды)", fontsize=12)
#         plt.title(f"{CASE_NAMES[case_type]}\nСравнение эффективных алгоритмов (O(n log n))", fontsize=14)
#         plt.legend(loc="upper left", fontsize=10)
#         plt.grid(True, alpha=0.3)
#         plt.tight_layout()
#
#         filename = f"{output_dir}/fast_algorithms_{case_type}.png"
#         plt.savefig(filename, dpi=150, bbox_inches='tight')
#         plt.close()
#         print(f"Сохранен график: {filename}")


# ЗАКОММЕНТИРОВАНО: plot_log_scale
# def plot_log_scale(results: Dict[str, Any], output_dir: str = "plots") -> None:
#     """
#     Строит графики в логарифмическом масштабе для лучшей видимости.
#     """
#     Path(output_dir).mkdir(exist_ok=True)
#
#     for case_type in ["best", "average", "worst"]:
#         fig, axes = plt.subplots(1, 2, figsize=(16, 6))
#
#         # Линейный масштаб времени
#         for algo_name, algo_data in results.items():
#             if case_type not in algo_data:
#                 continue
#
#             sizes = algo_data[case_type]["sizes"]
#             times = algo_data[case_type]["times"]
#
#             axes[0].plot(
#                 sizes,
#                 times,
#                 marker="o",
#                 linewidth=2,
#                 markersize=5,
#                 label=ALGO_NAMES[algo_name],
#                 color=BASE_COLORS.get(algo_name, "gray"),
#             )
#
#         axes[0].set_xlabel("Количество элементов (n)", fontsize=12)
#         axes[0].set_ylabel("Время (секунды)", fontsize=12)
#         axes[0].set_title(f"{CASE_NAMES[case_type]}\nЛинейный масштаб", fontsize=14)
#         axes[0].legend(loc="upper left", fontsize=8)
#         axes[0].grid(True, alpha=0.3)
#
#         # Логарифмический масштаб времени
#         for algo_name, algo_data in results.items():
#             if case_type not in algo_data:
#                 continue
#
#             sizes = algo_data[case_type]["sizes"]
#             times = algo_data[case_type]["times"]
#
#             # Фильтруем нулевые значения
#             filtered = [(s, t) for s, t in zip(sizes, times) if t > 0]
#             if filtered:
#                 sizes_f, times_f = zip(*filtered)
#                 axes[1].plot(
#                     sizes_f,
#                     times_f,
#                     marker="o",
#                     linewidth=2,
#                     markersize=5,
#                     label=ALGO_NAMES[algo_name],
#                     color=BASE_COLORS.get(algo_name, "gray"),
#                 )
#
#         axes[1].set_xlabel("Количество элементов (n)", fontsize=12)
#         axes[1].set_ylabel("Время (секунды) [log scale]", fontsize=12)
#         axes[1].set_title(
#             f"{CASE_NAMES[case_type]}\nЛогарифмический масштаб времени", fontsize=14
#         )
#         axes[1].set_yscale("log")
#         axes[1].legend(loc="upper left", fontsize=8)
#         axes[1].grid(True, alpha=0.3)
#
#         plt.tight_layout()
#
#         filename = f"{output_dir}/log_scale_{case_type}.png"
#         plt.savefig(filename, dpi=150, bbox_inches="tight")
#         plt.close()
#         print(f"Сохранен график: {filename}")


def main():
    """
    Основная функция построения графиков.
    """
    print("=" * 60)
    print("Построение графиков для лабораторной работы №2")
    print("=" * 60)

    # Загружаем результаты
    results = load_results()

    # Создаем директорию для графиков
    output_dir = "plots"
    Path(output_dir).mkdir(exist_ok=True)

    print("\nПостроение графиков...")

    # 1. Сравнение всех алгоритмов по случаям
    plot_all_algorithms_by_case(results, output_dir)

    # 2. Индивидуальные графики для каждого алгоритма
    plot_individual_algorithms(results, output_dir)

    # 3. Сравнение эффективных алгоритмов
    # plot_comparison_fast_algorithms(results, output_dir)

    # 4. Графики в логарифмическом масштабе
    # plot_log_scale(results, output_dir)

    print("\n" + "=" * 60)
    print(f"Все графики сохранены в директорию '{output_dir}/'")
    print("=" * 60)


if __name__ == "__main__":
    main()
