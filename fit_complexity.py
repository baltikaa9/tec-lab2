"""
Скрипт для аппроксимации экспериментальных данных и поиска коэффициентов сложности.
Для O(n²): T(n) = A·n² + B·n + C
Для O(n): T(n) = A·n + B
Для O(n log n): T(n) = A·n·log(n) + B·n + C
Для O(d·n): T(n) = A·d·n + B·n + C, где d = len(str(n))
"""

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

# Основная сложность алгоритма (одна для всех случаев)
COMPLEXITY_TYPES = {
    "bubble_sort": "quadratic",  # O(n²)
    "insertion_sort": "quadratic",  # O(n²)
    "shell_sort": "n_log_squared",  # O(n log² n)
    "quick_sort_recursive": "n_log_n",  # O(n log n)
    "quick_sort_iterative": "n_log_n",  # O(n log n)
    "radix_sort_msb": "d_n",  # O(d·n)
    "radix_sort_lsb": "d_n",  # O(d·n)
}

# Для вывода теоретической сложности по случаям
THEORETICAL_COMPLEXITY = {
    "bubble_sort": {"best": "O(n)", "average": "O(n²)", "worst": "O(n²)"},
    "insertion_sort": {"best": "O(n)", "average": "O(n²)", "worst": "O(n²)"},
    "shell_sort": {"best": "O(n log² n)", "average": "O(n log² n)", "worst": "O(n²)"},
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
    "radix_sort_msb": {"best": "O(d·n)", "average": "O(d·n)", "worst": "O(d·n)"},
    "radix_sort_lsb": {"best": "O(d·n)", "average": "O(d·n)", "worst": "O(d·n)"},
}


def load_results(filename: str = "benchmark_results.json") -> Dict[str, Any]:
    """Загружает результаты бенчмарков из JSON файла."""
    with open(filename, "r") as f:
        return json.load(f)


def fit_quadratic(
    sizes: np.ndarray, times: np.ndarray
) -> Tuple[float, float, float, float]:
    """
    Аппроксимация квадратичной функцией: T(n) = A·n² + B·n + C
    Возвращает (A, B, C, R²)
    """
    # Нормализуем данные для лучшей обусловленности
    n_max = sizes.max()
    n_norm = sizes / n_max
    t_max = times.max() if times.max() > 0 else 1
    t_norm = times / t_max

    # Строим матрицу для МНК: [n², n, 1]
    X = np.column_stack([n_norm**2, n_norm, np.ones_like(n_norm)])
    y = t_norm

    # Решаем методом наименьших квадратов
    coeffs, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)

    # Пересчитываем коэффициенты для исходных масштабов
    # t_max * t_norm = A * (n_max * n_norm)² + B * (n_max * n_norm) + C
    # t_norm = (A * n_max² / t_max) * n_norm² + (B * n_max / t_max) * n_norm + C / t_max
    A = coeffs[0] * t_max / (n_max**2)
    B = coeffs[1] * t_max / n_max
    C = coeffs[2] * t_max

    # Вычисляем R²
    y_pred = A * sizes**2 + B * sizes + C
    ss_res = np.sum((times - y_pred) ** 2)
    ss_tot = np.sum((times - np.mean(times)) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    return A, B, C, r_squared


def fit_linear(sizes: np.ndarray, times: np.ndarray) -> Tuple[float, float, float]:
    """
    Аппроксимация линейной функцией: T(n) = A·n + B
    Возвращает (A, B, R²)
    """
    n_max = sizes.max()
    n_norm = sizes / n_max
    t_max = times.max() if times.max() > 0 else 1
    t_norm = times / t_max

    X = np.column_stack([n_norm, np.ones_like(n_norm)])
    y = t_norm

    coeffs, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)

    A = coeffs[0] * t_max / n_max
    B = coeffs[1] * t_max

    y_pred = A * sizes + B
    ss_res = np.sum((times - y_pred) ** 2)
    ss_tot = np.sum((times - np.mean(times)) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    return A, B, r_squared


def fit_n_log_n(
    sizes: np.ndarray, times: np.ndarray
) -> Tuple[float, float, float, float]:
    """
    Аппроксимация функцией: T(n) = A·n·log(n) + B·n + C
    Возвращает (A, B, C, R²)
    """
    n_max = sizes.max()
    n_norm = sizes / n_max
    t_max = times.max() if times.max() > 0 else 1
    t_norm = times / t_max

    # n·log(n) с нормализацией
    nlogn = n_norm * np.log2(n_norm + 1e-10)  # +eps для log(0)

    X = np.column_stack([nlogn, n_norm, np.ones_like(n_norm)])
    y = t_norm

    coeffs, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)

    # T(n) = A·n·log₂(n) + B·n + C
    # После нормализации: coeffs[0] соответствует n·log(n), coeffs[1] - n, coeffs[2] - const
    A = coeffs[0] * t_max / (n_max * np.log2(n_max)) if n_max > 1 else 0
    B = coeffs[1] * t_max / n_max
    C = coeffs[2] * t_max

    y_pred = A * sizes * np.log2(sizes + 1e-10) + B * sizes + C
    ss_res = np.sum((times - y_pred) ** 2)
    ss_tot = np.sum((times - np.mean(times)) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    return A, B, C, r_squared


def fit_n_log_squared(
    sizes: np.ndarray, times: np.ndarray
) -> Tuple[float, float, float, float]:
    """
    Аппроксимация функцией: T(n) = A·n·log²(n) + B·n + C
    Возвращает (A, B, C, R²)
    """
    n_max = sizes.max()
    n_norm = sizes / n_max
    t_max = times.max() if times.max() > 0 else 1
    t_norm = times / t_max

    # n·log²(n) с нормализацией
    logn = np.log2(n_norm + 1e-10)
    nlog2n = n_norm * (logn**2)

    X = np.column_stack([nlog2n, n_norm, np.ones_like(n_norm)])
    y = t_norm

    coeffs, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)

    A = coeffs[0] * t_max / (n_max * (np.log2(n_max) ** 2)) if n_max > 1 else 0
    B = coeffs[1] * t_max / n_max
    C = coeffs[2] * t_max

    logn_orig = np.log2(sizes + 1e-10)
    y_pred = A * sizes * (logn_orig**2) + B * sizes + C
    ss_res = np.sum((times - y_pred) ** 2)
    ss_tot = np.sum((times - np.mean(times)) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    return A, B, C, r_squared


def fit_d_n(sizes: np.ndarray, times: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Аппроксимация функцией: T(n) = A·d·n + B·n + C, где d = количество разрядов = len(str(n))
    Возвращает (A, B, C, R²)
    """
    n_max = sizes.max()
    d_max = len(str(int(n_max)))
    t_max = times.max() if times.max() > 0 else 1

    # Вычисляем d для каждого n
    d_values = np.array([len(str(int(n))) if n > 0 else 1 for n in sizes])

    n_norm = sizes / n_max
    d_norm = d_values / d_max
    t_norm = times / t_max

    # d·n с нормализацией
    dn = d_norm * n_norm

    X = np.column_stack([dn, n_norm, np.ones_like(n_norm)])
    y = t_norm

    coeffs, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)

    A = coeffs[0] * t_max / (d_max * n_max)
    B = coeffs[1] * t_max / n_max
    C = coeffs[2] * t_max

    y_pred = A * d_values * sizes + B * sizes + C
    ss_res = np.sum((times - y_pred) ** 2)
    ss_tot = np.sum((times - np.mean(times)) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    return A, B, C, r_squared


def fit_complexity(
    sizes: np.ndarray, times: np.ndarray, complexity_type: str
) -> Dict[str, Any]:
    """
    Выбирает нужную функцию аппроксимации в зависимости от типа сложности.
    """
    if complexity_type == "quadratic":
        A, B, C, r2 = fit_quadratic(sizes, times)
        return {
            "formula": "T(n) = A·n² + B·n + C",
            "A": A,
            "B": B,
            "C": C,
            "R²": r2,
        }
    elif complexity_type == "linear":
        A, B, r2 = fit_linear(sizes, times)
        return {
            "formula": "T(n) = A·n + B",
            "A": A,
            "B": B,
            "R²": r2,
        }
    elif complexity_type == "n_log_n":
        A, B, C, r2 = fit_n_log_n(sizes, times)
        return {
            "formula": "T(n) = A·n·log₂(n) + B·n + C",
            "A": A,
            "B": B,
            "C": C,
            "R²": r2,
        }
    elif complexity_type == "n_log_squared":
        A, B, C, r2 = fit_n_log_squared(sizes, times)
        return {
            "formula": "T(n) = A·n·log₂²(n) + B·n + C",
            "A": A,
            "B": B,
            "C": C,
            "R²": r2,
        }
    elif complexity_type == "d_n":
        A, B, C, r2 = fit_d_n(sizes, times)
        return {
            "formula": "T(n) = A·d·n + B·n + C (d = кол-во разрядов)",
            "A": A,
            "B": B,
            "C": C,
            "R²": r2,
        }
    else:
        return {"error": f"Неизвестный тип сложности: {complexity_type}"}


def main():
    """Основная функция."""
    print("=" * 70)
    print("Аппроксимация экспериментальных данных для поиска коэффициентов сложности")
    print("=" * 70)

    # Загружаем результаты
    results = load_results()

    output_lines = []

    for algo_name, algo_data in results.items():
        complexity_type = COMPLEXITY_TYPES.get(algo_name, "quadratic")

        output_lines.append(f"\n{'=' * 70}")
        output_lines.append(f"Алгоритм: {algo_name}")
        output_lines.append(f"{'=' * 70}")

        for case_type in ["best", "average", "worst"]:
            if case_type not in algo_data:
                continue

            theoretical = THEORETICAL_COMPLEXITY.get(algo_name, {}).get(
                case_type, "Unknown"
            )

            sizes = np.array(algo_data[case_type]["sizes"])
            times = np.array(algo_data[case_type]["times"])

            # Пропускаем, если все времена нулевые
            if np.all(times == 0):
                output_lines.append(
                    f"\n  {case_type.upper()}: все времена = 0 (пропущено)"
                )
                continue

            result = fit_complexity(sizes, times, complexity_type)

            case_names = {"best": "Лучший", "average": "Средний", "worst": "Худший"}
            output_lines.append(
                f"\n  {case_names.get(case_type, case_type.upper())} случай ({theoretical}):"
            )
            output_lines.append(f"    Формула: {result['formula']}")

            if "A" in result:
                output_lines.append(f"    A = {result['A']:.6e}")
            if "B" in result:
                output_lines.append(f"    B = {result['B']:.6e}")
            if "C" in result:
                output_lines.append(f"    C = {result['C']:.6e}")
            if "R²" in result:
                output_lines.append(f"    R² = {result['R²']:.6f}")

    # Вывод на экран
    print("\n".join(output_lines))

    # Сохранение в файл
    output_file = Path("complexity_coefficients.txt")
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(output_lines))

    print(f"\n{'=' * 70}")
    print(f"Результаты сохранены в файл: {output_file}")
    print("=" * 70)


if __name__ == "__main__":
    main()
