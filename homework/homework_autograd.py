import torch


def task_2_1_simple_gradients():
    """
    Вычисление градиентов функции трех переменных.

    Функция: f(x,y,z) = x^2 + y^2 + z^2 + 2*x*y*z

    Аналитические градиенты:
    - df/dx = 2x + 2yz
    - df/dy = 2y + 2xz
    - df/dz = 2z + 2xy

    Используется автоматическое дифференцирование через backward()
    и проверка аналитическими формулами.
    """
    x = torch.tensor([2.0], requires_grad=True)
    y = torch.tensor([3.0], requires_grad=True)
    z = torch.tensor([4.0], requires_grad=True)

    f = x**2 + y**2 + z**2 + 2*x*y*z
    f.backward()

    print("Задание 2.1: Вычисление градиентов")
    print(f"Значение функции f = {f.item()}")
    print(f"Градиент df/dx = {x.grad.item()} (аналитически: {2*x.item() + 2*y.item()*z.item()})")
    print(f"Градиент df/dy = {y.grad.item()} (аналитически: {2*y.item() + 2*x.item()*z.item()})")
    print(f"Градиент df/dz = {z.grad.item()} (аналитически: {2*z.item() + 2*x.item()*y.item()})")


def task_2_2_mse_gradient():
    """
    Вычисление градиентов функции потерь MSE для линейной регрессии.

    Модель: y_pred = w*x + b
    Функция потерь: MSE = (1/n) * sum((y_pred - y_true)^2)

    Аналитические градиенты:
    - dw = (2/n) * sum((y_pred - y_true) * x)
    - db = (2/n) * sum(y_pred - y_true)

    Демонстрируется вычисление градиентов через backward()
    и сравнение с аналитическими формулами.
    """
    torch.manual_seed(42)

    n_samples = 100
    x = torch.randn(n_samples, 1)
    true_w = 3.0
    true_b = 2.0
    noise = torch.randn(n_samples, 1) * 0.1
    y_true = true_w * x + true_b + noise

    w = torch.tensor([1.0], requires_grad=True)
    b = torch.tensor([0.0], requires_grad=True)

    y_pred = w * x + b
    loss = (1/n_samples) * torch.sum((y_pred - y_true)**2)
    loss.backward()

    print("\nЗадание 2.2: Градиенты функции потерь MSE")
    print(f"Истинные параметры: w={true_w}, b={true_b}")
    print(f"Начальные параметры: w={w.item():.4f}, b={b.item():.4f}")
    print(f"Значение потери: {loss.item():.4f}")
    print(f"Градиент по w: {w.grad.item():.6f}")
    print(f"Градиент по b: {b.grad.item():.6f}")

    # Аналитическая проверка
    dw_analytical = (2/n_samples) * torch.sum((y_pred - y_true) * x)
    db_analytical = (2/n_samples) * torch.sum(y_pred - y_true)
    print(f"Аналитический градиент по w: {dw_analytical.item():.6f}")
    print(f"Аналитический градиент по b: {db_analytical.item():.6f}")


def task_2_3_chain_rule():
    """
    Демонстрация цепного правила дифференцирования.

    Функция: f(x) = sin(x^2 + 1)
    Производная: df/dx = cos(x^2 + 1) * 2x

    Показывает три способа вычисления градиента:
    1. Через метод backward()
    2. Через функцию torch.autograd.grad()
    3. Аналитически по формуле

    Все три способа должны дать одинаковый результат.
    """
    x = torch.tensor([1.5], requires_grad=True)

    f = torch.sin(x**2 + 1)
    f.backward()
    grad_backward = x.grad.item()

    # Через autograd.grad
    x2 = torch.tensor([1.5], requires_grad=True)
    f2 = torch.sin(x2**2 + 1)
    grad_autograd = torch.autograd.grad(f2, x2)[0].item()

    # Аналитически: cos(x^2 + 1) * 2x
    grad_analytical = torch.cos(torch.tensor(1.5)**2 + 1).item() * 2 * 1.5

    print("\nЗадание 2.3: Цепное правило дифференцирования")
    print(f"Функция f(x) = sin(x^2 + 1), значение x = 1.5")
    print(f"Градиент через backward(): {grad_backward:.6f}")
    print(f"Градиент через autograd.grad(): {grad_autograd:.6f}")
    print(f"Градиент аналитически: {grad_analytical:.6f}")


def main():
    """
    Главная функция для запуска всех заданий по автоматическому дифференцированию.
    Выполняет последовательно:
    1. Вычисление простых градиентов
    2. Градиенты функции потерь MSE
    3. Цепное правило дифференцирования
    """
    task_2_1_simple_gradients()
    task_2_2_mse_gradient()
    task_2_3_chain_rule()


if __name__ == "__main__":
    main()
