from getopt import error

import numpy as np

# исходная функция, которую нужно аппроксимировать моделью a(x)
def func(x):
    return 0.1 * x**2 - np.sin(x) + 5.

def a(x):
    return w[0] + w[1]*x + w[2]*x**2 + w[3]*x**3

def err(x):
    return a(x) - coord_y

coord_x = np.arange(-5.0, 5.0, 0.1) # значения по оси абсцисс [-5; 5] с шагом 0.1
coord_y = func(coord_x) # значения функции по оси ординат

sz = len(coord_x)	# количество значений функций (точек)
eta = np.array([0.1, 0.01, 0.001, 0.0001]) # шаг обучения для каждого параметра w0, w1, w2, w3
w = np.array([0., 0., 0., 0.]) # начальные значения параметров модели
N = 200 # число итераций градиентного алгоритма

X = np.column_stack((
    np.ones(sz),
    coord_x,
    coord_x**2,
    coord_x**3,
))

for i in range(N):
    predict = X @ w
    grad = 2*np.array([
        np.mean(err(coord_x)),
        np.mean(err(coord_x) * coord_x),
        np.mean(err(coord_x) * coord_x**2),
        np.mean(err(coord_x) * coord_x**3)
    ])
    w -= eta * grad
Q = np.mean((X@w - coord_y)**2)