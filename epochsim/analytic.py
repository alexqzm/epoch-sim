"""Аналитические оценки модели (формулы статьи).

Функции версии 0.2 (нарушитель доставляет подлинные связки) собраны в конце файла. Функции с
величиной psi(T) = E[min(A, a)] относятся к протоколу, в котором связки принимаются только от
точки обновления (формула (14) статьи).
"""
from __future__ import annotations

import math

from scipy import integrate


def phi(x: float) -> float:
    """phi(x) = 1 - (1 - exp(-x)) / x; phi(0) = 0, phi(inf) = 1."""
    if x < 1e-6:
        return x / 2.0 - x * x / 6.0
    return 1.0 - (-math.expm1(-x)) / x


# --- экспозиция одного устройства, пуассоновские контакты ---------------------------------

def lag_poisson(a: float, lam: float) -> float:
    """E[min(A, a)] при A ~ Exp(lam): запаздывание устройства, усечённое возрастом эпохи."""
    return -math.expm1(-lam * a) / lam


def ex_undetected(a: float, T: float, w: int, lam: float) -> float:
    """E[X | a]: кража не обнаружена, возраст эпохи в момент кражи a."""
    return (w + 1) * T - a + lag_poisson(a, lam)


def ex_detected(a: float, d: float, T: float, w: int, lam: float) -> float:
    """E[X | a, D = d]: кража обнаружена через d, внеочередная смена немедленно."""
    return min(d, (w + 1) * T - a) + lag_poisson(a, lam)


def q0_poisson(T: float, w: int, lam: float) -> float:
    """Средняя экспозиция при необнаруженной краже, возраст эпохи равномерен на [0, T)."""
    return (w + 0.5) * T + phi(lam * T) / lam


def withdrawal_exp(T: float, w: int, delta: float) -> float:
    """E[min(D, (w+1)T - a)] при D ~ Exp(среднее delta), a ~ U[0, T)."""
    x = T / delta
    return delta * (1.0 - math.exp(-w * x) * (-math.expm1(-x)) / x)


def q1_poisson(T: float, w: int, lam: float, delta: float) -> float:
    """Средняя экспозиция при обнаруженной краже, D ~ Exp(среднее delta)."""
    return withdrawal_exp(T, w, delta) + phi(lam * T) / lam


# --- произвольный стационарный поток контактов ---------------------------------------------

def lag_general(a: float, surv_first) -> float:
    """E[min(A, a)] = int_0^a P(A > x) dx для остаточного времени A."""
    val, _ = integrate.quad(surv_first, 0.0, a, limit=200)
    return val


def mean_lag_general(T: float, surv_first) -> float:
    """E[min(A, a)] при a ~ U[0, T): (1/T) int_0^T (T - x) P(A > x) dx."""
    val, _ = integrate.quad(lambda x: (T - x) * surv_first(x), 0.0, T, limit=200)
    return val / T


def mean_lag_periodic(T: float, period: float) -> float:
    if T <= period:
        return T / 2.0 - T * T / (6.0 * period)
    return period / 2.0 - period * period / (6.0 * T)


def q0_clock_general(T: float, w: int, surv_first) -> float:
    """Вариант с часами, кража не обнаружена: (w + 1/2) T - E_a[int_a^H P(A > x) dx], H = (w+1)T."""
    H = (w + 1) * T
    inner = lambda a: integrate.quad(surv_first, a, H, limit=200)[0]
    val, _ = integrate.quad(inner, 0.0, T, limit=100)
    return (w + 0.5) * T - val / T


def q0_clock_poisson(T: float, w: int, lam: float) -> float:
    x = lam * T
    return (w + 0.5) * T - ((-math.expm1(-x)) / x - math.exp(-(w + 1) * x)) / lam


# --- неоднородный парк: интенсивности контактов ~ Gamma(k, theta) --------------------------

def mix_surv(s: float, k: float, theta: float) -> float:
    """E[exp(-lam s)] = (1 + s/theta)^(-k): доля устройств без контакта за время s."""
    return (1.0 + s / theta) ** (-k)


def mix_lag(a: float, k: float, theta: float) -> float:
    """E[(1 - exp(-lam a)) / lam] = int_0^a (1 + x/theta)^(-k) dx."""
    if abs(k - 1.0) < 1e-12:
        return theta * math.log1p(a / theta)
    return theta / (k - 1.0) * (1.0 - (1.0 + a / theta) ** (1.0 - k))


def mix_mean_lag(T: float, k: float, theta: float) -> float:
    val, _ = integrate.quad(lambda a: mix_lag(a, k, theta), 0.0, T)
    return val / T


def mix_profile_detected(t: float, a: float, d: float, k: float, theta: float) -> float:
    """Доля уязвимых устройств через t после кражи (обнаружение через d, до планового изъятия)."""
    if t < d:
        return 1.0 - mix_surv(a + t, k, theta)
    return mix_surv(t - d, k, theta) - mix_surv(t + a, k, theta)


def poisson_profile_detected(t: float, a: float, d: float, lam: float) -> float:
    if t < d:
        return -math.expm1(-lam * (a + t))
    return -math.expm1(-lam * (a + d)) * math.exp(-lam * (t - d))


def mix_time_to(eps: float, k: float, theta: float) -> float:
    """Время после внеочередной смены, за которое доля не вышедших на связь падает до eps."""
    return theta * (eps ** (-1.0 / k) - 1.0)


# --- ложный отказ подлинному пакету ----------------------------------------------------------

def pfr_exp(T: float, w: int, lam: float, ell: float) -> float:
    """Вероятность ложного отказа: задержка доставки ~ Exp(среднее ell), онлайн-контакты ~ Poisson(lam)."""
    mu = 1.0 / ell
    x = mu * T
    return lam / (lam + mu) * math.exp(-w * x) * (-math.expm1(-x)) / x


def pfr_general(T: float, w: int, lam: float, latency_pdf, upper: float) -> float:
    """То же для произвольной плотности задержки: E[1 - exp(-lam (L - g)^+)], g = wT + U(0, T]."""
    def inner(g: float) -> float:
        val, _ = integrate.quad(lambda l: latency_pdf(l) * (-math.expm1(-lam * (l - g))), g, upper, limit=200)
        return val
    val, _ = integrate.quad(lambda r: inner(w * T + r), 0.0, T, limit=100)
    return val / T


# --- вероятность успешной атаки --------------------------------------------------------------

def laplace_exposure(eta: float, a: float, horizon: float, lam: float) -> float:
    """E[exp(-eta X) | a] при изъятии ключа через horizon от начала эпохи (horizon >= a)."""
    h = horizon
    tail = lam / (lam + eta)
    if abs(lam - eta) < 1e-12:
        mid = lam * (h - a) * math.exp(-lam * h)
    else:
        mid = lam * (math.exp(-lam * a - eta * (h - a)) - math.exp(-lam * h)) / (lam - eta)
    return math.exp(-lam * h) + tail * (-math.expm1(-lam * a) * math.exp(-eta * (h - a)) + mid)


# --- выбор параметров --------------------------------------------------------------------------

def select(q_max: float, alpha: float, lam: float, ell: float, w_max: int = 12,
           t_grid=None, exposure="upper"):
    """Наибольший период T (и наименьшее w при нём), при которых экспозиция <= q_max и P_FR <= alpha.

    exposure = "upper": оценка сверху (w+1)T, верная для любого потока контактов;
    exposure = "poisson": точное значение q0_poisson.
    Возвращает (T, w, экспозиция, P_FR) или None.
    """
    best = None
    grid = t_grid if t_grid is not None else [x / 2.0 for x in range(2, 2 * 365 + 1)]
    for T in grid:
        for w in range(0, w_max + 1):
            q = (w + 1) * T if exposure == "upper" else q0_poisson(T, w, lam)
            if q > q_max:
                break
            p = pfr_exp(T, w, lam, ell)
            if p <= alpha:
                if best is None or T > best[0]:
                    best = (T, w, q, p)
                break
    return best


# --- версия 0.2: нарушитель сам доставляет устройству подлинные связки --------------------------
# Устройство уязвимо с момента кражи до первого контакта после изъятия ключа: X = (H - a) + R.

def q0_ring(T: float, w: int, mean_first: float) -> float:
    """Средняя экспозиция при необнаруженной краже: (w + 1/2) T + E[A]."""
    return (w + 0.5) * T + mean_first


def q0_worst(T: float, w: int, mean_first: float) -> float:
    """То же при краже в начале эпохи: (w + 1) T + E[A]."""
    return (w + 1) * T + mean_first


def q1_ring(T: float, w: int, delta: float, mean_first: float) -> float:
    """Средняя экспозиция при обнаруженной краже, D ~ Exp(среднее delta)."""
    return withdrawal_exp(T, w, delta) + mean_first


def planned_first_share(T: float, w: int, delta: float) -> float:
    """P(D > H - a): доля краж, при которых плановое изъятие ключа опережает обнаружение."""
    x = T / delta
    return math.exp(-w * x) * (-math.expm1(-x)) / x


def share_vulnerable(t: float, a: float, d: float | None, H: float, surv, clock: bool = False) -> float:
    """Доля уязвимых устройств через t после кражи; surv(s) = P(A > s)."""
    tw = H - a if d is None else min(d, H - a)       # время от кражи до изъятия ключа
    if clock and t >= H - a:
        return 0.0
    return 1.0 if t < tw else surv(t - tw)


def q1_clock_poisson(T: float, w: int, delta: float, lam: float) -> float:
    """Вариант с часами, обнаруженная кража: E[min(H - a, D + R)], D ~ Exp(delta), R ~ Exp(lam)."""
    from scipy import integrate
    mu = 1.0 / delta

    def g(c: float) -> float:        # int_0^c P(D + R > y) dy
        if abs(lam - mu) < 1e-12:
            return (2.0 - math.exp(-lam * c) * (2.0 + lam * c)) / lam
        return (lam * (-math.expm1(-mu * c)) / mu - mu * (-math.expm1(-lam * c)) / lam) / (lam - mu)

    val, _ = integrate.quad(lambda a: g((w + 1) * T - a), 0.0, T)
    return val / T


def attack_prob_poisson(eta: float, T: float, w: int, lam: float) -> float:
    """P_A = 1 - E[exp(-eta X)], X = (H - a) + R, R ~ Exp(lam), a ~ U[0, T)."""
    x = eta * T
    return 1.0 - lam / (lam + eta) * math.exp(-w * x) * (-math.expm1(-x)) / x


def pfr_no_ring_poisson(T: float, w: int, lam: float, ell: float) -> float:
    """Формула (15): отказ подлинному пакету, если пакет не несёт связку, P_F + E[S(T - U + L)]."""
    return pfr_exp(T, w, lam, ell) + (-math.expm1(-lam * T)) / (lam * T) / (1.0 + lam * ell)


def f_fail(q: float, w: int) -> float:
    """Вероятность отказа при T = Q'/(w + 1), kappa = 1, показательной задержке; q = Q'/ell."""
    x = q / (w + 1)
    return math.exp(-q) * math.expm1(x) / x


def select_rule(q_max: float, lag: float, ell: float, alpha: float, t_min: float = 0.0, w_cap: int = 60) -> dict:
    """Правило выбора: (w + 1) T + lag <= q_max, P_F <= alpha, T >= t_min; наименьшее число смен."""
    budget = q_max - lag
    limit = ell * math.log(1.0 / alpha)
    out = {"q_max": q_max, "lag": lag, "ell": ell, "alpha": alpha, "t_min": t_min, "budget": budget, "limit": limit}
    if budget <= limit:
        return {**out, "feasible": False, "reason": "delay"}
    w_hi = w_cap if t_min <= 0 else int(math.floor(budget / t_min + 1e-9)) - 1
    for w in range(0, w_hi + 1):
        if f_fail(budget / ell, w) <= alpha:
            T = budget / (w + 1)
            return {**out, "feasible": True, "w": w, "T": T, "pfr": f_fail(budget / ell, w), "changes_per_year": 365.0 / T}
    return {**out, "feasible": False, "reason": "ceremony", "w_hi": w_hi,
            "pfr_at_w_hi": f_fail(budget / ell, w_hi) if w_hi >= 0 else None}
