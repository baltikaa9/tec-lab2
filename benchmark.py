"""
Скрипт для генерации тестовых данных и замеров времени сортировки.
"""

import random
import time
import json
from typing import List, Callable, Dict, Any
from sorting_algorithms import (
    bubble_sort,
    insertion_sort,
    shell_sort,
    quick_sort_recursive,
    quick_sort_iterative,
    radix_sort_msb,
    radix_sort_lsb,
)


def generate_best_case(n: int) -> List[int]:
    """
    Лучший случай: уже отсортированный массив.
    """
    return list(range(n))


def generate_worst_case(n: int) -> List[int]:
    """
    Худший случай: отсортированный в обратном порядке массив.
    """
    return list(range(n - 1, -1, -1))


def generate_average_case(n: int) -> List[int]:
    """
    Средний случай: чередование элементов из худшего и лучшего случая.
    Самый маленький, самый большой, второй по счету маленький, второй по счету большой и т.д.
    """
    result = []
    left = 0
    right = n - 1
    toggle = True
    while left <= right:
        if toggle:
            result.append(left)
            left += 1
        else:
            result.append(right)
            right -= 1
        toggle = not toggle
    return result


# Все алгоритмы сортировки
SORTING_ALGORITHMS: Dict[str, Callable[[List[int]], List[int]]] = {
    "bubble_sort": bubble_sort,
    "insertion_sort": insertion_sort,
    "shell_sort": shell_sort,
    "quick_sort_recursive": quick_sort_recursive,
    "quick_sort_iterative": quick_sort_iterative,
    "radix_sort_msb": radix_sort_msb,
    "radix_sort_lsb": radix_sort_lsb,
}

# Размеры массивов для тестирования (до 100 000)
# Для медленных алгоритмов (O(n²)) используем меньшие размеры
SIZES_BUBBLE_INSERTION = [100, 500, 1000, 2000, 3000, 4000, 5000]
SIZES_OTHER = [1000, 5000, 10000, 20000, 30000, 50000, 70000, 100000]

# Типы случаев
CASE_TYPES = ["best", "average", "worst"]

GENERATORS = {
    "best": generate_best_case,
    "average": generate_average_case,
    "worst": generate_worst_case,
}


def measure_time(sort_func: Callable[[List[int]], List[int]], arr: List[int]) -> float:
    """
    Измеряет время выполнения сортировки в секундах.
    """
    start = time.perf_counter()
    sort_func(arr)
    end = time.perf_counter()
    return end - start


def run_benchmarks() -> Dict[str, Any]:
    """
    Запускает бенчмарки для всех алгоритмов и случаев.
    """
    results = {}
    
    for algo_name, sort_func in SORTING_ALGORITHMS.items():
        print(f"\n{'='*60}")
        print(f"Тестирование: {algo_name}")
        print('='*60)
        
        # Выбираем размеры в зависимости от алгоритма
        if algo_name in ["bubble_sort", "insertion_sort"]:
            sizes = SIZES_BUBBLE_INSERTION
        else:
            sizes = SIZES_OTHER
        
        results[algo_name] = {}
        
        for case_type in CASE_TYPES:
            print(f"\n  {case_type.upper()} case:")
            results[algo_name][case_type] = {"sizes": [], "times": []}
            
            for n in sizes:
                arr = GENERATORS[case_type](n)
                elapsed = measure_time(sort_func, arr)
                
                results[algo_name][case_type]["sizes"].append(n)
                results[algo_name][case_type]["times"].append(elapsed)
                
                print(f"    n={n:>7}: {elapsed:.6f} сек")
                
                # Проверка корректности сортировки (только для первого случая)
                if case_type == "best" and n == sizes[0]:
                    test_result = sort_func(arr.copy())
                    assert test_result == sorted(arr), f"{algo_name} failed!"
    
    return results


def save_results(results: Dict[str, Any], filename: str = "benchmark_results.json") -> None:
    """
    Сохраняет результаты в JSON файл.
    """
    with open(filename, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nРезультаты сохранены в {filename}")


def main():
    """
    Основная функция запуска бенчмарков.
    """
    print("="*60)
    print("Лабораторная работа №2: Алгоритмы сортировки")
    print("Замер времени выполнения алгоритмов сортировки")
    print("="*60)
    
    results = run_benchmarks()
    save_results(results)
    
    print("\n" + "="*60)
    print("Бенчмарки завершены!")
    print("="*60)


if __name__ == "__main__":
    main()
