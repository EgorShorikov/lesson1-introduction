import torch
import time
import numpy as np


def check_cuda():
    """
    Проверяет доступность CUDA и выводит информацию об устройстве.

    Returns:
        bool: True если CUDA доступна, False в противном случае
    """
    if torch.cuda.is_available():
        print(f"CUDA доступна: {torch.cuda.get_device_name(0)}")
        return True
    print("CUDA недоступна")
    return False


def prepare_data():
    torch.manual_seed(42)
    matrices = {
        '64x1024x1024': torch.randn(64, 1024, 1024),
        '128x512x512': torch.randn(128, 512, 512),
        '256x256x256': torch.randn(256, 256, 256)
    }
    return matrices


def measure_cpu(func, *args, runs=10):
    """
    Измеряет среднее время выполнения функции на CPU.

    Args:
        func: Функция для измерения
        *args: Аргументы функции
        runs: Количество запусков для усреднения (по умолчанию 10)

    Returns:
        float: Среднее время выполнения в миллисекундах
    """
    times = []
    for _ in range(runs):
        start = time.time()
        func(*args)
        times.append((time.time() - start) * 1000)
    return np.mean(times)


def measure_gpu(func, *args, runs=10):
    """
    Измеряет среднее время выполнения функции на GPU с использованием
    CUDA events.

    CUDA events обеспечивают более точное измерение времени на GPU,
    так как учитывают асинхронную природу выполнения операций.

    Args:
        func: Функция для измерения
        *args: Аргументы функции (должны быть на GPU)
        runs: Количество запусков для усреднения (по умолчанию 10)

    Returns:
        float или None: Среднее время выполнения в миллисекундах,
                       или None если CUDA недоступна
    """
    if not torch.cuda.is_available():
        return None

    # Создаем события CUDA для точного измерения времени
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize()

    times = []
    for _ in range(runs):
        start_event.record()      # записываем время начала
        func(*args)               # выполняем операцию
        end_event.record()        # записываем время конца
        torch.cuda.synchronize()  # ждем завершения всех операций на GPU
        times.append(start_event.elapsed_time(end_event))  # время в мс
    return np.mean(times)


def compare(matrices):
    """
    Сравнивает производительность операций на CPU и GPU.

    Тестирует пять операций:
    - Матричное умножение (matmul)
    - Поэлементное сложение (add)
    - Поэлементное умножение (mul)
    - Транспонирование (transpose)
    - Сумма всех элементов (sum)

    Для каждой операции измеряется время на CPU и GPU,
    вычисляется ускорение (speedup = время CPU / время GPU).

    Args:
        matrices: Словарь с тестовыми матрицами разных размеров
    """
    is_cuda_ok = torch.cuda.is_available()

    ops = {
        'Матричное умножение': lambda a, b: torch.matmul(a, b),
        'Поэлементное сложение': lambda a, b: a + b,
        'Поэлементное умножение': lambda a, b: a * b,
        'Транспонирование': lambda a: a.mT,
        'Сумма элементов': lambda a: torch.sum(a)
    }

    # Заголовок таблицы с правильными отступами
    print(f"{'Операция':<30} {'CPU (мс)':<12} {'GPU (мс)':<12} {'Ускорение':<10}")
    print("-" * 64)

    for name, matrix in matrices.items():
        print(f"\nМатрица: {name}")
        matrix_b = torch.randn_like(matrix)

        for op_name, op_func in ops.items():
            if op_name in ['Матричное умножение', 'Поэлементное сложение',
                           'Поэлементное умножение']:
                cpu_time = measure_cpu(op_func, matrix, matrix_b)
                gpu_time = measure_gpu(op_func, matrix.cuda(),
                                       matrix_b.cuda()) if is_cuda_ok else None
            else:
                cpu_time = measure_cpu(op_func, matrix)
                gpu_time = measure_gpu(op_func,
                                       matrix.cuda()) if is_cuda_ok else None

            if gpu_time:
                speedup = cpu_time / gpu_time
                print(f"{op_name:<30} {cpu_time:<12.2f} {gpu_time:<12.2f} {speedup:.1f}x")
            else:
                print(f"{op_name:<30} {cpu_time:<12.2f} {'N/A':<12} {'N/A'}")

        if is_cuda_ok:
            torch.cuda.empty_cache()


def analyze():
    print("\nАнализ результатов:")
    print("-" * 40)
    print("Наибольшее ускорение на GPU получают:")
    print("  - Матричное умножение (много параллельных вычислений)")
    print("  - Операции с большими тензорами (эффективное использование ядер)")
    print()
    print("Факторы, влияющие на производительность:")
    print("  - Чем больше матрицы, тем лучше используется параллелизм GPU")
    print("""  - Передача данных между CPU и GPU
          занимает время (медленная PCIe шина)""")
    print("""  - Маленькие тензоры могут быть быстрее
          на CPU (накладные расходы на GPU)""")
    print()
    print("Когда использовать CPU:")
    print("  - Отладка и разработка")
    print("  - Маленькие тензоры (менее 1000 элементов)")
    print("  - Последовательные операции с зависимостями")
    print()
    print("Когда использовать GPU:")
    print("  - Обучение нейронных сетей")
    print("  - Большие матричные операции")
    print("  - Параллельные вычисления над батчами данных")


def main():
    print("Сравнение производительности CPU vs CUDA\n")
    is_cuda_ok = check_cuda()

    try:
        matrices = prepare_data()
        compare(matrices)
        if is_cuda_ok:
            analyze()
    except RuntimeError as e:
        print(f"Ошибка: {e}")


if __name__ == "__main__":
    main()
