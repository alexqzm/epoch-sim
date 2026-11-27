"""Повторные расчёты на 6·10^6 испытаний для двух оценок, вышедших за доверительный интервал.

1. Строка 1 таблицы 1 (регламентный поток, T = 30, w = 1): в основном расчёте (зерно 1000) оценка
   Q0 отличается от формулы на 0,07 %.
2. Обслуживание всех устройств в момент публикации связки (T = 30, w = 1): в основном расчёте
   (зерно 9101) оценка Q0 равна 44,982 при нижней границе 45.
В обоих случаях каждое испытание точно удовлетворяет равенству X = (H - a) + R, и отклонение
создано выборкой возраста эпохи a.
"""
import math
import random
import sys
from multiprocessing import Pool

from epochsim.contacts import Periodic, Synchronized
from epochsim.sim import simulate_theft

SEEDS = {"periodic7": [1000, 1100, 1200, 1300, 1400, 1500],
         "sync": [9101, 9201, 9301, 9401, 9501, 9601]}
FORMULA = {"periodic7": 48.5, "sync": 45.0}


def part(job):
    name, seed = job
    rng = random.Random(seed)
    s = s2 = 0.0
    n = 1_000_000
    for _ in range(n):
        c = Periodic(7.0) if name == "periodic7" else Synchronized(30.0)
        x = simulate_theft(rng, c, 30.0, 1, rng.random() * 30.0).exposure
        s += x
        s2 += x * x
    return n, s, s2


if __name__ == "__main__":
    names = sys.argv[1:] or list(SEEDS)
    for name in names:
        seeds = SEEDS[name]
        with Pool(2) as pool:
            parts = pool.map(part, [(name, s) for s in seeds])
        n = sum(p[0] for p in parts)
        m = sum(p[1] for p in parts) / n
        var = (sum(p[2] for p in parts) - n * m * m) / (n - 1)
        print(name)
        for (k, s, _), seed in zip(parts, seeds):
            print(f"  зерно {seed}: {s / k:.4f}")
        print(f"  всего {n} испытаний: Q0 = {m:.4f} ± {1.96 * math.sqrt(var / n):.4f}, "
              f"формула {FORMULA[name]:.4f}")
