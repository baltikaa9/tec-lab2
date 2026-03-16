"""
Реализации алгоритмов сортировки для лабораторной работы №2.
"""

from typing import List
from collections import deque


def bubble_sort(arr: List[int]) -> List[int]:
    """
    Пузырьковая сортировка.
    Сложность: O(n²) в среднем и худшем, O(n) в лучшем.
    """
    arr = arr.copy()
    n = len(arr)
    for i in range(n):
        swapped = False
        for j in range(0, n - i - 1):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
                swapped = True
        if not swapped:
            break
    return arr


def insertion_sort(arr: List[int]) -> List[int]:
    """
    Сортировка вставками.
    Сложность: O(n²) в среднем и худшем, O(n) в лучшем.
    """
    arr = arr.copy()
    for i in range(1, len(arr)):
        key = arr[i]
        j = i - 1
        while j >= 0 and arr[j] > key:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key
    return arr


def shell_sort(arr: List[int]) -> List[int]:
    """
    Сортировка Шелла.
    Сложность: зависит от последовательности шагов, в среднем O(n log² n).
    """
    arr = arr.copy()
    n = len(arr)
    gap = n // 2
    while gap > 0:
        for i in range(gap, n):
            temp = arr[i]
            j = i
            while j >= gap and arr[j - gap] > temp:
                arr[j] = arr[j - gap]
                j -= gap
            arr[j] = temp
        gap //= 2
    return arr


def quick_sort_recursive(arr: List[int]) -> List[int]:
    """
    Быстрая сортировка (рекурсивная версия).
    Сложность: O(n log n) в среднем, O(n²) в худшем, O(n log n) в лучшем.
    """
    arr = arr.copy()
    _quick_sort_recursive_impl(arr, 0, len(arr) - 1)
    return arr


def _quick_sort_recursive_impl(arr: List[int], low: int, high: int) -> None:
    """Внутренняя рекурсивная реализация быстрой сортировки."""
    if low < high:
        pi = _partition(arr, low, high)
        _quick_sort_recursive_impl(arr, low, pi - 1)
        _quick_sort_recursive_impl(arr, pi + 1, high)


def _median_of_three(arr: List[int], low: int, high: int) -> int:
    """Возвращает индекс медианы из трёх элементов (первый, средний, последний)."""
    mid = (low + high) // 2
    if arr[low] > arr[mid]:
        arr[low], arr[mid] = arr[mid], arr[low]
    if arr[low] > arr[high]:
        arr[low], arr[high] = arr[high], arr[low]
    if arr[mid] > arr[high]:
        arr[mid], arr[high] = arr[high], arr[mid]
    return mid


def _partition(arr: List[int], low: int, high: int) -> int:
    """Разбиение массива для быстрой сортировки (опорный элемент - медиана из трёх)."""
    # Выбираем медиану из трёх в качестве опорного элемента
    pivot_idx = _median_of_three(arr, low, high)
    pivot = arr[pivot_idx]
    # Перемещаем опорный элемент в конец
    arr[pivot_idx], arr[high] = arr[high], arr[pivot_idx]

    i = low - 1
    for j in range(low, high):
        if arr[j] <= pivot:
            i += 1
            arr[i], arr[j] = arr[j], arr[i]
    arr[i + 1], arr[high] = arr[high], arr[i + 1]
    return i + 1


def quick_sort_iterative(arr: List[int]) -> List[int]:
    """
    Быстрая сортировка (итеративная версия).
    Сложность: O(n log n) в среднем, O(n²) в худшем, O(n log n) в лучшем.
    """
    arr = arr.copy()
    if len(arr) <= 1:
        return arr
    
    stack = [(0, len(arr) - 1)]
    
    while stack:
        low, high = stack.pop()
        if low < high:
            pi = _partition(arr, low, high)
            # Сначала добавляем большую часть, чтобы меньшая обрабатывалась первой
            if pi - 1 - low > high - (pi + 1):
                stack.append((low, pi - 1))
                stack.append((pi + 1, high))
            else:
                stack.append((pi + 1, high))
                stack.append((low, pi - 1))
    
    return arr


def radix_sort_msb(arr: List[int]) -> List[int]:
    """
    Поразрядная сортировка MSB (от старшего разряда к младшему).
    Сложность: O(d * n), где d - количество разрядов.
    """
    if not arr:
        return arr
    
    arr = arr.copy()
    max_val = max(arr)
    if max_val == 0:
        return arr
    
    # Определяем количество разрядов
    num_digits = len(str(max_val))
    
    # Дополняем числа ведущими нулями для единообразия
    return _msd_radix_sort_impl(arr, num_digits - 1)


def _msd_radix_sort_impl(arr: List[int], digit_pos: int) -> List[int]:
    """Рекурсивная реализация MSD поразрядной сортировки."""
    if digit_pos < 0 or len(arr) <= 1:
        return arr
    
    # Создаем 10 корзин для цифр 0-9
    buckets = [[] for _ in range(10)]
    
    # Распределяем числа по корзинам
    for num in arr:
        digit = (num // (10 ** digit_pos)) % 10
        buckets[digit].append(num)
    
    # Рекурсивно сортируем каждую корзину
    result = []
    for bucket in buckets:
        if bucket:
            result.extend(_msd_radix_sort_impl(bucket, digit_pos - 1))
        else:
            result.extend(bucket)
    
    return result


def radix_sort_lsb(arr: List[int]) -> List[int]:
    """
    Поразрядная сортировка LSB (от младшего разряда к старшему).
    Сложность: O(d * n), где d - количество разрядов.
    """
    if not arr:
        return arr
    
    arr = arr.copy()
    max_val = max(arr)
    if max_val == 0:
        return arr
    
    # Определяем количество разрядов
    num_digits = len(str(max_val))
    
    exp = 1
    for _ in range(num_digits):
        arr = _counting_sort_by_digit(arr, exp)
        exp *= 10
    
    return arr


def _counting_sort_by_digit(arr: List[int], exp: int) -> List[int]:
    """Сортировка подсчетом по разряду для LSB сортировки."""
    n = len(arr)
    result = [0] * n
    count = [0] * 10
    
    # Подсчет количества цифр
    for num in arr:
        digit = (num // exp) % 10
        count[digit] += 1
    
    # Изменение count для получения позиций
    for i in range(1, 10):
        count[i] += count[i - 1]
    
    # Построение результата (в обратном порядке для стабильности)
    for i in range(n - 1, -1, -1):
        digit = (arr[i] // exp) % 10
        result[count[digit] - 1] = arr[i]
        count[digit] -= 1
    
    return result
