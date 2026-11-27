"""Потоки контактов устройства с точкой обновления (стационарные).

Каждый поток задаётся парой функций: first(rng) - время до первого контакта от произвольного
момента (остаточное время стационарного потока) и gap(rng) - интервал между контактами.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Poisson:
    lam: float                           # интенсивность контактов

    def first(self, rng) -> float:
        return rng.expovariate(self.lam)

    gap = first

    def mean(self) -> float:
        return 1.0 / self.lam

    def mean_first(self) -> float:           # E[A]
        return 1.0 / self.lam

    def surv_first(self, x: float) -> float:   # P(A > x)
        return math.exp(-self.lam * x)


@dataclass(frozen=True)
class Periodic:
    period: float                        # регламентный контакт раз в period, фаза случайна

    def first(self, rng) -> float:
        return rng.random() * self.period

    def gap(self, rng) -> float:
        return self.period

    def mean(self) -> float:
        return self.period

    def mean_first(self) -> float:
        return self.period / 2.0

    def surv_first(self, x: float) -> float:
        return max(0.0, 1.0 - x / self.period)


@dataclass(frozen=True)
class WeibullRenewal:
    shape: float                         # c < 1: редкие длинные паузы
    mean_gap: float

    @property
    def scale(self) -> float:
        return self.mean_gap / math.gamma(1.0 + 1.0 / self.shape)

    def gap(self, rng) -> float:
        return self.scale * rng.expovariate(1.0) ** (1.0 / self.shape)

    def first(self, rng) -> float:
        # интервал, накрывающий произвольный момент, смещён по длине: E* ~ Gamma(1 + 1/c, 1)
        e_star = rng.gammavariate(1.0 + 1.0 / self.shape, 1.0)
        return rng.random() * self.scale * e_star ** (1.0 / self.shape)

    def mean(self) -> float:
        return self.mean_gap

    def mean_first(self) -> float:
        # E[A] = E[tau^2] / (2 E[tau])
        return self.scale ** 2 * math.gamma(1.0 + 2.0 / self.shape) / (2.0 * self.mean_gap)

    def surv_first(self, x: float) -> float:
        # P(A > x) = (1/mu) * int_x^inf exp(-(y/s)^c) dy = Q(1/c, (x/s)^c)
        from scipy.special import gammaincc
        return float(gammaincc(1.0 / self.shape, (x / self.scale) ** self.shape))


@dataclass(frozen=True)
class Synchronized:
    period: float                        # регламентный контакт сразу после каждой плановой смены

    def first(self, rng) -> float:
        return 0.0

    def gap(self, rng) -> float:
        return self.period

    def mean(self) -> float:
        return self.period

    def mean_first(self) -> float:           # запаздывание относительно момента смены
        return 0.0

    def surv_first(self, x: float) -> float:
        return 0.0
