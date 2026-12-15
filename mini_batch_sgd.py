import numpy as np

# исходная функция, которую нужно аппроксимировать моделью a(x)
def func(x):
    return 0.5 * x + 0.2 * x ** 2 - 0.05 * x ** 3 + 0.2 * np.sin(4 * x) - 2.5


# здесь объявляйте необходимые функции


coord_x = np.arange(-4.0, 6.0, 0.1) # значения по оси абсцисс [-4; 6] с шагом 0.1
coord_y = func(coord_x) # значения функции по оси ординат

sz = len(coord_x)	# количество значений функций (точек)
eta = np.array([0.1, 0.01, 0.001, 0.0001]) # шаг обучения для каждого параметра w0, w1, w2, w3
w = np.array([0., 0., 0., 0.]) # начальные значения параметров модели
N = 500 # число итераций алгоритма SGD
lm = 0.02 # значение параметра лямбда для вычисления скользящего экспоненциального среднего
batch_size = 50 # размер мини-батча (величина K = 50)
K = batch_size

Qe = 0# начальное значение среднего эмпирического риска
np.random.seed(0) # генерация одинаковых последовательностей псевдослучайных чисел

X = np.column_stack((
    np.ones(sz),
    coord_x,
    coord_x**2,
    coord_x**3,
))

for i in range(N):
    QkN = 0
    dQkSum = np.zeros(4)
    k = np.random.randint(0, sz - batch_size)  # sz - размер выборки (массива coord_x)
    for j in range(k, k+K):
        predict = X[j] @ w  # один прогноз
        err = predict - coord_y[j]  # одна ошибка
        grad_j = 2 * err * X[j]  # четыре производные
        dQkSum += grad_j/K
        QkN += err**2
    w = w - eta * dQkSum
    Qe = lm * (QkN/K) + (1 - lm) * Qe
Q = np.mean((X@w - coord_y)**2)