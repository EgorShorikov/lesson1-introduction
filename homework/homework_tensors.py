import torch


def task_1_1_create_tensors():
    """Создание тензоров"""

    """
    Тензор размером 3x4, заполненный случайными числами от 0 до 1
    Метод rand(size), который принимает первым аргументом size -
    коллекцию с размерностью тензора.(Если аргумент один,
    то можно использовать уже распакованную коллекцию)
    """
    tensor_random = torch.rand(3, 4)

    # Тензор размером 2x3x4, заполненный нулями
    tensor_zeros = torch.zeros(2, 3, 4)

    # Тензор размером 5x5, заполненный единицами
    tensor_ones = torch.ones(5, 5)

    # Тензор размером 4x4 с числами от 0 до 15
    """Метод arange(start, end, step) принимает аргументы, которые
    генерируют последовательность [start, end)
    с шагом(разницей м/у элементами) step"""
    tensor_arange = torch.arange(0, 16, 1).reshape(4, 4)

    print("Задание 1.1: Создание тензоров")
    print(f"1. Случайный тензор 3x4:\n{tensor_random}\n")
    print(f"2. Тензор из нулей 2x3x4:\n{tensor_zeros}\n")
    print(f"3. Тензор из единиц 5x5:\n{tensor_ones}\n")
    print(f"4. Тензор 4x4 с числами от 0 до 15:\n{tensor_arange}\n")

    return tensor_random, tensor_zeros, tensor_ones, tensor_arange


def task_1_2_tensor_operations():
    """Задание 1.2: Операции с тензорами"""

    A = torch.rand(3, 4)
    B = torch.rand(4, 3)

    """
    Транспонирование тензора A
    В классе Tensor есть атрибут T - транспонирование
    """
    A_transposed = A.T

    """
    Матричное умножение A и B: метод matmul(input, other)
    или с помощью оператора @
    """
    matmul_result = torch.matmul(A, B)

    """
    Поэлементное умножение A и транспонированного B
    Для поэлементного умножения тензоры должны иметь одинаковую форму
    """
    element_mult_result = A * B.T

    """
    Сумма всех элементов тензора A
    Метод sum() возвращает тензор, поэтому используется метод item()
    для одноэлементного тензора иначе to_list()
    """
    sum_A = A.sum()

    print("Задание 1.2: Операции с тензорами")
    print(f"Тензор A (3x4):\n{A}\n")
    print(f"Тензор B (4x3):\n{B}\n")
    print(f"Транспонированный A (4x3):\n{A_transposed}\n")
    print(f"Форма A.T: {A_transposed.shape}\n")
    print(f"Матричное умножение A @ B (3x3):\n{matmul_result}\n")
    print(f"Форма A @ B: {matmul_result.shape}\n")
    print(f"Поэлементное умножение A * B.T:\n{element_mult_result}\n")
    print(f"Форма A * B.T: {element_mult_result.shape}\n")
    print(f"Сумма всех элементов A: {sum_A.item()}\n")

    return A, B, matmul_result, element_mult_result, sum_A


def task_1_3_indexing_slicing():
    """Задание 1.3: Индексация и срезы"""

    # Создаем тензор размером 5x5x5
    tensor_3d = torch.arange(125).reshape(5, 5, 5).float()

    # Первая строка (первый слой, первая строка)
    first_row = tensor_3d[0, 0, :]

    # Последний столбец (все слои, все строки, последний столбец)
    last_column = tensor_3d[:, :, -1]

    """
    Подматрица размером 2x2 из центра тензора
    Центр для 5x5 - это индексы [2, 3] для строк и столбцов
    """
    center_submatrix = tensor_3d[2, 2:4, 2:4]  # Из среднего слоя

    # Все элементы с четными индексами
    even_indices = tensor_3d[::2, ::2, ::2]

    print("Задание 1.3: Индексация и срезы")
    print(f"Тензор 5x5x5 (первые 2 слоя):\n{tensor_3d}\n")
    print(f"Форма тензора: {tensor_3d.shape}\n")
    print(f"Первая строка первого слоя: {first_row}\n")
    print(f"Последний столбец всех слоев:\n{last_column}\n")
    print(f"Подматрица 2x2 из центра (слой 2):\n{center_submatrix}\n")
    print(f"""Элементы с четными индексами
          (форма {even_indices.shape}):\n{even_indices}\n""")

    return tensor_3d, first_row, last_column, center_submatrix, even_indices


def task_1_4_reshape():
    """Задание 1.4: Работа с формами тензоров"""

    # Создаем тензор из 24 элементов
    tensor_24 = torch.arange(24)

    # Преобразуем в различные формы
    reshapes = {
        '2x12': tensor_24.reshape(2, 12),
        '3x8': tensor_24.reshape(3, 8),
        '4x6': tensor_24.reshape(4, 6),
        '2x3x4': tensor_24.reshape(2, 3, 4),
        '2x2x2x3': tensor_24.reshape(2, 2, 2, 3)
    }

    print("Задание 1.4: Работа с формами")
    print(f"Исходный тензор из 24 элементов: {tensor_24}\n")

    for shape_name, tensor in reshapes.items():
        print(f"{shape_name}:\n{tensor}")
        print()

    return tensor_24, reshapes


def main():
    task_1_1_create_tensors()
    task_1_2_tensor_operations()
    task_1_3_indexing_slicing()
    task_1_4_reshape()


if __name__ == "__main__":
    main()
