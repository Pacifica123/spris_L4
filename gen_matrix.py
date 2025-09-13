import numpy as np

N = 5000

A = np.random.rand(N, N)
for i in range(N):
    A[i, i] += N

x_true = np.random.rand(N)
b = A @ x_true

with open("slae.txt", "w") as f:
    # Записать размерность в первую строку
    f.write(f"{N}\n")

    # Записать расширенную матрицу (A|b) по строкам
    for i in range(N):
        row = list(A[i]) + [b[i]]
        row_str = " ".join(f"{num:.6f}" for num in row)
        f.write(row_str + "\n")
