"""Вычислительный эксперимент статьи (версия 0.2): проверка формул имитацией, расчёты таблиц и рисунков.

Запуск: python3 run_experiments.py [n]   (n - число испытаний на конфигурацию, по умолчанию 200000)
Результаты: results/results.json и results/*.csv. Все расчёты воспроизводимы: зерна заданы явно.
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
import time
from multiprocessing import Pool

from scipy import integrate, optimize, stats

from epochsim import analytic as an
from epochsim.contacts import Periodic, Poisson, Synchronized, WeibullRenewal
from epochsim.sim import mean_ci, prop_ci, simulate_package, simulate_theft

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
ELL = 10.0                      # средняя задержка доставки автономного пакета, сут
DELTA_V = 90.0                  # среднее время обнаружения в проверке формул, сут
DELTAS = (10.0, 90.0, 240.0)    # значения для анализа чувствительности
K_MIX, THETA_MIX = 2.0, 14.0    # гамма-парк: интенсивности ~ Gamma(k, масштаб 1/theta), средняя 1/7 сут^-1
ICS_MEDIAN = 60.0               # медиана запаздывания по данным об исправлениях в АСУ ТП, сут
ICS_LAM = math.log(2.0) / ICS_MEDIAN
ICS_K, ICS_THETA = 2.0, ICS_MEDIAN / (math.sqrt(2.0) - 1.0)

FLOWS = {  # имя: (заголовок, E[A])
    "periodic7": ("Регламентный, 7 сут", 3.5),
    "poisson7": ("Пуассоновский, 7 сут", 7.0),
    "gamma7": ("Гамма-парк, средняя интенсивность 1/7", THETA_MIX / (K_MIX - 1.0)),
    "weibull7": ("Вейбулла, 7 сут", WeibullRenewal(0.5, 7.0).mean_first()),
    "poisson30": ("Пуассоновский, 30 сут", 30.0),
    "ics_exp": ("Показательное запаздывание, медиана 60 сут", 1.0 / ICS_LAM),
    "ics_gamma": ("Гамма-парк, медиана запаздывания 60 сут", ICS_THETA / (ICS_K - 1.0)),
}


def flow(name: str, rng: random.Random, T: float = 30.0):
    if name == "periodic7":
        return Periodic(7.0)
    if name == "poisson7":
        return Poisson(1 / 7)
    if name == "poisson30":
        return Poisson(1 / 30)
    if name == "weibull7":
        return WeibullRenewal(0.5, 7.0)
    if name == "gamma7":
        return Poisson(rng.gammavariate(K_MIX, 1.0 / THETA_MIX))
    if name == "ics_exp":
        return Poisson(ICS_LAM)
    if name == "ics_gamma":
        return Poisson(rng.gammavariate(ICS_K, 1.0 / ICS_THETA))
    if name == "sync":
        return Synchronized(T)
    raise ValueError(name)


def surv_first(name: str):
    """S(x) = P(A > x) для времени до ближайшего контакта."""
    if name == "gamma7":
        return lambda x: an.mix_surv(x, K_MIX, THETA_MIX)
    if name == "ics_gamma":
        return lambda x: an.mix_surv(x, ICS_K, ICS_THETA)
    return flow(name, random.Random(0)).surv_first


def kappa(name: str, ell: float) -> float:
    """kappa = E[exp(-A / ell)]."""
    s = surv_first(name)
    val, _ = integrate.quad(lambda y: math.exp(-y / ell) / ell * s(y), 0.0, 80 * ell, limit=400)
    return 1.0 - val


def pfr_formula(name: str, T: float, w: int) -> float:
    x = T / ELL
    return kappa(name, ELL) * math.exp(-w * x) * (-math.expm1(-x)) / x


def task_theft(args):
    name, T, w, detected, n, seed, opts = args
    rng = random.Random(seed)
    xs = []
    grid = opts.get("grid")
    hits = [0] * len(grid) if grid else None
    kw = {k: opts[k] for k in ("adversary", "release_rate", "receipts", "clock") if k in opts}
    for _ in range(n):
        c = flow(name, rng, T)
        a = rng.random() * T
        if detected == "exp":
            d = rng.expovariate(1.0 / opts["delta"])
        elif detected is None:
            d = None
        else:
            d = float(detected)
        xs.append(simulate_theft(rng, c, T, w, a, d, grid=grid, grid_hits=hits, **kw).exposure)
    m, h = mean_ci(xs)
    out = {"mean": m, "ci": h, "n": n}
    for eta in opts.get("etas", ()):
        pm, ph = mean_ci([-math.expm1(-eta * x) for x in xs])
        out[f"attack_{eta}"] = {"mean": pm, "ci": ph}
    if grid:
        out["profile"] = [k / n for k in hits]
    return out


def task_package(args):
    name, T, w, n, seed, carry = args
    rng = random.Random(seed)
    k = 0
    for _ in range(n):
        c = flow(name, rng, T)
        if simulate_package(rng, c, T, w, lambda r: r.expovariate(1.0 / ELL), carry) != "ADMIT":
            k += 1
    p, h = prop_ci(k, n)
    return {"mean": p, "ci": h, "n": n, "rejected": k}


def run(job):
    kind, args = job
    return task_theft(args) if kind == "theft" else task_package(args)


def main() -> None:
    t_start = time.time()
    res: dict = {"version": "0.2.0", "n": N, "ell": ELL, "delta_validation": DELTA_V, "deltas": list(DELTAS),
                 "k_mix": K_MIX, "theta_mix": THETA_MIX, "ics_median": ICS_MEDIAN, "ics_theta": ICS_THETA,
                 "mean_first": {k: v[1] for k, v in FLOWS.items()}}
    jobs: dict[str, tuple] = {}

    # E1. Проверка формул: нарушитель доставляет связки
    configs = [("periodic7", 30.0, 1), ("poisson7", 30.0, 0), ("poisson7", 30.0, 1), ("poisson7", 60.0, 1),
               ("gamma7", 30.0, 1), ("weibull7", 30.0, 1), ("poisson30", 30.0, 1)]
    etas = (0.001, 0.01)
    for i, (nm, T, w) in enumerate(configs):
        jobs[f"v_u{i}"] = ("theft", (nm, T, w, None, N, 1000 + i, {"etas": etas} if i == 2 else {}))
        jobs[f"v_d{i}"] = ("theft", (nm, T, w, "exp", N, 2000 + i, {"delta": DELTA_V}))
        jobs[f"v_p{i}"] = ("pack", (nm, T, w, N, 3000 + i, True))

    # E2. Доля уязвимых устройств после кражи, внеочередная смена через D
    T2, w2, d_fix = 30.0, 1, 10.0
    grid = [2, 5, 8, 12, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 80, 100, 120, 150, 180]
    jobs["p_poisson7"] = ("theft", ("poisson7", T2, w2, d_fix, N, 4001, {"grid": grid}))
    jobs["p_gamma7"] = ("theft", ("gamma7", T2, w2, d_fix, N, 4002, {"grid": grid}))
    jobs["p_gamma7_clock"] = ("theft", ("gamma7", T2, w2, d_fix, N, 4003, {"grid": grid, "clock": True}))

    # E4. Установка подлинных обновлений (фиксация состояния после установки)
    upd = [("confirm", 1, 0.0), ("confirm", 2, 0.0), ("resign", 1, 1 / 30), ("resign", 2, 1 / 30),
           ("issue", 1, 1 / 30), ("issue", 2, 1 / 30), ("resign", 2, 1 / 7), ("issue", 2, 1 / 7)]
    for i, (rec, w, rate) in enumerate(upd):
        jobs[f"u{i}"] = ("theft", ("poisson7", 30.0, w, None, N, 6000 + i, {"receipts": rec, "release_rate": rate}))

    # E7. Срок действия ключа по часам устройства
    jobs["c_u_poisson7"] = ("theft", ("poisson7", 30.0, 1, None, N, 7001, {"clock": True}))
    jobs["c_u_gamma7"] = ("theft", ("gamma7", 30.0, 1, None, N, 7002, {"clock": True}))
    jobs["c_d_poisson7"] = ("theft", ("poisson7", 30.0, 1, "exp", N, 7003, {"clock": True, "delta": DELTA_V}))

    # E8. Протокол, в котором связки принимаются только от точки обновления
    jobs["a_u"] = ("theft", ("poisson7", 30.0, 1, None, N, 8001, {"adversary": "receipt"}))
    jobs["a_d"] = ("theft", ("poisson7", 30.0, 1, "exp", N, 8002, {"adversary": "receipt", "delta": DELTA_V}))
    jobs["a_p7"] = ("pack", ("poisson7", 30.0, 1, N, 8003, False))
    jobs["a_p30"] = ("pack", ("poisson30", 30.0, 1, N, 8004, False))

    # E9. Запаздывание по данным об исправлениях в АСУ ТП; E11. регламент, согласованный со сменой
    jobs["i_exp"] = ("theft", ("ics_exp", 30.0, 1, None, N, 9001, {}))
    jobs["i_gamma"] = ("theft", ("ics_gamma", 30.0, 1, None, N, 9002, {}))
    jobs["i_exp_clock"] = ("theft", ("ics_exp", 30.0, 1, None, N, 9003, {"clock": True}))
    jobs["sync"] = ("theft", ("sync", 30.0, 1, None, N, 9101, {}))

    names = list(jobs)
    with Pool(2) as pool:
        out = dict(zip(names, pool.map(run, [jobs[k] for k in names], chunksize=1)))
    print(f"имитация готова, {time.time() - t_start:.0f} с", flush=True)

    # --- E1
    rows = []
    for i, (nm, T, w) in enumerate(configs):
        ea = FLOWS[nm][1]
        u, d, p = out[f"v_u{i}"], out[f"v_d{i}"], out[f"v_p{i}"]
        rows.append({"flow": nm, "title": FLOWS[nm][0], "mean_first": ea, "T": T, "w": w,
                     "q0_sim": u["mean"], "q0_ci": u["ci"], "q0_formula": an.q0_ring(T, w, ea),
                     "q1_sim": d["mean"], "q1_ci": d["ci"], "q1_formula": an.q1_ring(T, w, DELTA_V, ea),
                     "pfr_sim": p["mean"], "pfr_ci": p["ci"], "pfr_rejected": p["rejected"], "pfr_formula": pfr_formula(nm, T, w)})
    res["validation"] = rows

    # --- E3. Вероятность успешной атаки (поток 7 сут, T = 30, w = 1)
    res["attack"] = [{"eta": eta, "sim": out["v_u2"][f"attack_{eta}"]["mean"], "ci": out["v_u2"][f"attack_{eta}"]["ci"],
                      "exact": an.attack_prob_poisson(eta, 30.0, 1, 1 / 7), "bound": eta * an.q0_ring(30.0, 1, 7.0)} for eta in etas]

    # --- E2
    H2 = (w2 + 1) * T2
    s_p, s_g = surv_first("poisson7"), surv_first("gamma7")

    def avg_a(fn, t):
        val, _ = integrate.quad(lambda a: fn(t, a), 0.0, T2, limit=200, points=[max(0.0, min(T2, H2 - t))])
        return val / T2

    curves = {"poisson7": lambda t, a: an.share_vulnerable(t, a, d_fix, H2, s_p),
              "gamma7": lambda t, a: an.share_vulnerable(t, a, d_fix, H2, s_g),
              "gamma7_clock": lambda t, a: an.share_vulnerable(t, a, d_fix, H2, s_g, clock=True)}
    fine = [float(x) for x in range(0, 181)]
    res["profile"] = {"grid": grid, "d": d_fix, "T": T2, "w": w2,
                      "sim": {k: out[f"p_{k}"]["profile"] for k in curves},
                      "sim_mean_exposure": {k: [out[f"p_{k}"]["mean"], out[f"p_{k}"]["ci"]] for k in curves},
                      "analytic_at_grid": {k: [avg_a(f, t) for t in grid] for k, f in curves.items()},
                      "t_fine": fine, "analytic_fine": {k: [avg_a(f, t) for t in fine] for k, f in curves.items()}}

    # квантили запаздывания: время после изъятия ключа, за которое доля уязвимых падает до eps
    def time_to(surv, eps):
        return optimize.brentq(lambda s: surv(s) - eps, 0.0, 1e6)

    def undetected_share(surv, t):       # кража не обнаружена, усреднение по возрасту эпохи
        val, _ = integrate.quad(lambda a: an.share_vulnerable(t, a, None, H2, surv), 0.0, T2, limit=200,
                                points=[max(0.0, min(T2, H2 - t))])
        return val / T2

    res["quantiles"] = {
        "after_withdrawal": {nm: {str(eps): time_to(surv_first(nm), eps) for eps in (0.1, 0.01, 0.001)}
                             for nm in ("poisson7", "gamma7", "ics_exp", "ics_gamma")},
        "undetected_time_to_1pct": {nm: optimize.brentq(lambda t: undetected_share(surv_first(nm), t) - 0.01, H2, 1e5)
                                    for nm in ("poisson7", "gamma7")},
        # устройства с редкой связью в гамма-парке: 1/lambda на уровнях 5 % и 1 % самых редких
        "gamma7_rare_mean_gap": {str(p): 1.0 / stats.gamma.ppf(p, K_MIX, scale=1.0 / THETA_MIX) for p in (0.05, 0.01)},
        "per_device_q0": {str(g): an.q0_ring(30.0, 1, g) for g in (7.0, 30.0, 100.0, 365.0)},
    }

    # --- E4
    res["updates"] = [{"receipts": rec, "w": w, "release_mean_gap": (round(1 / rate) if rate else None),
                       "q0_sim": out[f"u{i}"]["mean"], "q0_ci": out[f"u{i}"]["ci"],
                       "q0_no_updates": an.q0_ring(30.0, w, 7.0), "q0_confirm_formula": 15.0 + 7.0}
                      for i, (rec, w, rate) in enumerate(upd)]

    # --- E7
    res["clock"] = {
        "undetected": [{"flow": nm, "sim": out[f"c_u_{nm}"]["mean"], "ci": out[f"c_u_{nm}"]["ci"], "formula": 45.0,
                        "no_clock": an.q0_ring(30.0, 1, FLOWS[nm][1])} for nm in ("poisson7", "gamma7")],
        "detected_poisson7": {"delta": DELTA_V, "sim": out["c_d_poisson7"]["mean"], "ci": out["c_d_poisson7"]["ci"],
                              "formula": an.q1_clock_poisson(30.0, 1, DELTA_V, 1 / 7)},
        "q1_poisson7_by_delta": {str(int(d)): an.q1_clock_poisson(30.0, 1, d, 1 / 7) for d in DELTAS},
        "pfr": an.pfr_exp(30.0, 1, 1e9, ELL)}

    # --- E8
    res["auth_channel"] = {
        "q0_sim": out["a_u"]["mean"], "q0_ci": out["a_u"]["ci"], "q0_formula": an.q0_poisson(30.0, 1, 1 / 7),
        "q1_sim": out["a_d"]["mean"], "q1_ci": out["a_d"]["ci"], "q1_formula": an.q1_poisson(30.0, 1, 1 / 7, DELTA_V),
        "q1_by_delta": {str(int(d)): an.q1_poisson(30.0, 1, 1 / 7, d) for d in DELTAS},
        "pfr_sim_7": out["a_p7"]["mean"], "pfr_ci_7": out["a_p7"]["ci"], "pfr_formula_7": an.pfr_no_ring_poisson(30.0, 1, 1 / 7, ELL),
        "pfr_sim_30": out["a_p30"]["mean"], "pfr_ci_30": out["a_p30"]["ci"], "pfr_formula_30": an.pfr_no_ring_poisson(30.0, 1, 1 / 30, ELL),
        "q0_formula_30": an.q0_poisson(30.0, 1, 1 / 30), "pfr_carry_7": an.pfr_exp(30.0, 1, 1 / 7, ELL),
        "pfr_carry_30": an.pfr_exp(30.0, 1, 1 / 30, ELL)}

    # --- E9, E11
    res["calibrated"] = {
        "exp": {"mean_first": 1 / ICS_LAM, "q0_formula": an.q0_ring(30.0, 1, 1 / ICS_LAM), "q0_sim": out["i_exp"]["mean"], "q0_ci": out["i_exp"]["ci"],
                "q0_clock_sim": out["i_exp_clock"]["mean"], "q0_clock_ci": out["i_exp_clock"]["ci"]},
        "gamma": {"mean_first": ICS_THETA, "q0_formula": an.q0_ring(30.0, 1, ICS_THETA), "q0_sim": out["i_gamma"]["mean"], "q0_ci": out["i_gamma"]["ci"]}}
    res["sync"] = {"q0_sim": out["sync"]["mean"], "q0_ci": out["sync"]["ci"], "q0_formula": 45.0}

    # --- E5. Сравнение стратегий (формулы; контакты пуассоновские раз в 7 сут)
    lam, ea = 1 / 7, 7.0
    strategies = [{"label": "only_emergency", "q0": None, "q1": {str(int(d)): d + ea for d in DELTAS}, "pfr": 0.0, "changes_per_year": 0.0}]
    for T, w in ((30.0, 0), (30.0, 1), (30.0, 2), (60.0, 1), (90.0, 1)):
        strategies.append({"label": "planned", "T": T, "w": w, "q0": an.q0_ring(T, w, ea), "q0_worst": an.q0_worst(T, w, ea),
                           "q1": {str(int(d)): an.q1_ring(T, w, d, ea) for d in DELTAS},
                           "planned_first": {str(int(d)): an.planned_first_share(T, w, d) for d in DELTAS},
                           "pfr": an.pfr_exp(T, w, lam, ELL), "changes_per_year": 365.0 / T})
    strategies.append({"label": "clock", "T": 30.0, "w": 1, "q0": 45.0, "q0_worst": 60.0,
                       "q1": res["clock"]["q1_poisson7_by_delta"], "pfr": an.pfr_exp(30.0, 1, 1e9, ELL), "changes_per_year": 365.0 / 30})
    strategies.append({"label": "auth_channel", "T": 30.0, "w": 1, "q0": an.q0_poisson(30.0, 1, lam),
                       "q1": res["auth_channel"]["q1_by_delta"], "pfr": an.pfr_no_ring_poisson(30.0, 1, lam, ELL), "changes_per_year": 365.0 / 30})
    res["strategies"] = strategies

    # --- E6. Выбор параметров
    lag99 = res["quantiles"]["after_withdrawal"]["poisson7"]["0.01"]
    cases = [(60, 0.0, 10, 0), (60, 0.0, 10, 30), (60, 7.0, 10, 0), (90, 0.0, 10, 30), (90, 7.0, 10, 30),
             (90, lag99, 10, 0), (90, lag99, 10, 30), (120, 7.0, 20, 0), (120, 7.0, 20, 30), (90, 1 / ICS_LAM, 10, 0)]
    res["selection"] = [an.select_rule(float(q), float(lg), float(el), 0.01, float(tm)) for q, lg, el, tm in cases]

    res["elapsed_s"] = time.time() - t_start
    with open("results/results.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    with open("results/validation.csv", "w", encoding="utf-8", newline="") as fh:
        wr = csv.writer(fh)
        keys = ("mean_first", "q0_sim", "q0_ci", "q0_formula", "q1_sim", "q1_ci", "q1_formula", "pfr_sim", "pfr_ci", "pfr_formula")
        wr.writerow(["flow", "T", "w"] + list(keys))
        for r in rows:
            wr.writerow([r["flow"], r["T"], r["w"]] + [f"{r[k]:.6f}" for k in keys])
    prof = res["profile"]
    with open("results/profile.csv", "w", encoding="utf-8", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["t", "poisson7_formula", "gamma7_formula", "gamma7_clock_formula"])
        for i, t in enumerate(fine):
            wr.writerow([t] + [f"{prof['analytic_fine'][k][i]:.6f}" for k in curves])
    with open("results/profile_sim.csv", "w", encoding="utf-8", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["t", "poisson7_sim", "gamma7_sim", "gamma7_clock_sim"])
        for i, t in enumerate(grid):
            wr.writerow([t] + [f"{prof['sim'][k][i]:.6f}" for k in curves])
    print(f"готово за {res['elapsed_s']:.0f} с")


if __name__ == "__main__":
    main()
