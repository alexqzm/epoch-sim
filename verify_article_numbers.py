"""Сверка чисел второй редакции статьи с результатами расчёта (results/results.json) и формулами.

Каждое число записано так, как оно стоит в статье. Допуск равен половине единицы последнего
приведённого знака. Скрипт печатает строку на каждое число и итог.
"""
import json
import math
import re
import sys

from scipy import stats

from epochsim import analytic as an

r = json.load(open("results/results.json", encoding="utf-8"))
ok = True
count = 0


def chk(name: str, value: float, stated: float, tol: float) -> None:
    global ok, count
    count += 1
    good = abs(value - stated) <= tol + 1e-12
    ok &= good
    print(f"{'OK ' if good else 'ERR'} {name}: расчёт {value:.6g}, в статье {stated}")


lam, T, w, D, ell, k, th = 1 / 7, 30.0, 1, 10.0, 10.0, 2.0, 14.0
H = (w + 1) * T

# --- модель: среднее запаздывание E[A] для пяти потоков
mf = r["mean_first"]
for nm, stated in (("periodic7", 3.5), ("poisson7", 7), ("poisson30", 30), ("weibull7", 21), ("gamma7", 14)):
    chk(f"E[A], {nm}", mf[nm], stated, 0.05)
chk("гамма-парк: средняя интенсивность k/theta", k / th, 1 / 7, 1e-9)

# --- аналитические оценки
chk("s_eps, пуассоновский поток, сут", math.log(100) / lam, 32, 0.5)
chk("s_eps, гамма-парк, сут", th * (0.01 ** (-1 / k) - 1), 126, 0.5)
chk("гамма-парк: 5 % устройств реже раза в ... сут", 1 / stats.gamma.ppf(0.05, k, scale=1 / th), 39, 0.5)
chk("гамма-парк: 1 % устройств реже раза в ... сут", 1 / stats.gamma.ppf(0.01, k, scale=1 / th), 94, 0.5)
for delta, stated, tol in ((10.0, 0.016, 0.0005), (90.0, 0.61, 0.005), (240.0, 0.83, 0.005)):
    chk(f"g при delta = {delta:g}", an.planned_first_share(T, w, delta), stated, tol)
chk("граница g при wT = 3 delta", math.exp(-3.0), 0.05, 0.0005)

# --- таблица 1
t1 = [(48.466, 0.017, 48.500, 38.656, 0.031, 38.659, 0.0113, 0.0002, 0.0113),
      (22.001, 0.022, 22.000, 20.479, 0.022, 20.463, 0.1862, 0.0008, 0.1863),
      (51.997, 0.022, 52.000, 42.149, 0.034, 42.159, 0.0092, 0.0002, 0.0093),
      (97.027, 0.037, 97.000, 63.282, 0.067, 63.274, 0.00024, 0.00003, 0.00024),
      (59.023, None, 59.000, 49.073, None, 49.159, 0.0083, 0.0002, 0.0083),
      (66.035, 0.065, 66.000, 56.106, 0.070, 56.159, 0.0065, 0.0002, 0.0065),
      (75.012, 0.061, 75.000, 65.180, 0.066, 65.159, 0.0040, 0.0001, 0.0039)]
inside = with_ci = 0
for i, (v, s) in enumerate(zip(r["validation"], t1), 1):
    pt = 0.000005 if i == 4 else 0.00005
    chk(f"T1 строка {i}: Q0 имитация", v["q0_sim"], s[0], 0.0005)
    chk(f"T1 строка {i}: Q0 по (2)", v["q0_formula"], s[2], 0.0005)
    chk(f"T1 строка {i}: Q1 имитация", v["q1_sim"], s[3], 0.0005)
    chk(f"T1 строка {i}: Q1 по (6)", v["q1_formula"], s[5], 0.0005)
    chk(f"T1 строка {i}: P_F имитация", v["pfr_sim"], s[6], pt)
    chk(f"T1 строка {i}: P_F интервал", v["pfr_ci"], s[7], pt)
    chk(f"T1 строка {i}: P_F по (9)", v["pfr_formula"], s[8], pt)
    keys = ("q0", "q1", "pfr") if s[1] is not None else ("pfr",)
    if s[1] is not None:
        chk(f"T1 строка {i}: Q0 интервал", v["q0_ci"], s[1], 0.0005)
        chk(f"T1 строка {i}: Q1 интервал", v["q1_ci"], s[4], 0.0005)
    for key in keys:
        with_ci += 1
        inside += abs(v[key + "_sim"] - v[key + "_formula"]) <= v[key + "_ci"]
chk("сравнений с доверительным интервалом", with_ci, 19, 0)
chk("из них в пределах интервала", inside, 18, 0)
v1 = r["validation"][0]
chk("строка 1: отклонение Q0, %", (v1["q0_formula"] - v1["q0_sim"]) / v1["q0_formula"] * 100, 0.07, 0.005)
chk("макс. расхождение по экспозиции, %",
    max(max(abs(v["q0_sim"] - v["q0_formula"]) / v["q0_formula"], abs(v["q1_sim"] - v["q1_formula"]) / v["q1_formula"])
        for v in r["validation"]) * 100, 0.18, 0.005)
worst_p = max(abs(v["pfr_sim"] - v["pfr_formula"]) / v["pfr_formula"] for v in r["validation"]) * 100
ok &= worst_p <= 1.0
count += 1
print(f"{'OK ' if worst_p <= 1.0 else 'ERR'} макс. расхождение по P_F: {worst_p:.2f} %, в статье не более 1 %")

# повторные расчёты на 6 млн испытаний (results/extra_checks.txt)
extra = open("results/extra_checks.txt", encoding="utf-8").read()
m = re.findall(r"Q0 = ([0-9.]+) ± ([0-9.]+)", extra)
chk("строка 1, 6 млн испытаний: Q0", float(m[0][0]), 48.495, 0.0005)
chk("строка 1, 6 млн испытаний: интервал", float(m[0][1]), 0.007, 0.0005)
chk("обслуживание при публикации, 6 млн: Q0", float(m[1][0]), 44.996, 0.0005)
chk("обслуживание при публикации, 6 млн: интервал", float(m[1][1]), 0.007, 0.0005)

# --- рисунок 2
pr = r["profile"]
dev = max(abs(a - b) for key in pr["sim"] for a, b in zip(pr["sim"][key], pr["analytic_at_grid"][key]))
chk("рис. 2: наибольшее отклонение точек от линий", dev, 0.0011, 0.00005)
chk("рис. 2: до 1 %, однородный парк, сут", D + math.log(100) / lam, 42, 0.5)
chk("рис. 2: до 1 %, гамма-парк, сут", D + th * 9, 136, 0.5)
cu = {x["flow"]: x for x in r["clock"]["undetected"]}
chk("часы, пуассоновский поток: Q0", cu["poisson7"]["sim"], 45.00, 0.005)
chk("часы, гамма-парк: Q0", cu["gamma7"]["sim"], 45.00, 0.005)
chk("без часов, пуассоновский поток", cu["poisson7"]["no_clock"], 52, 0.5)
chk("без часов, гамма-парк", cu["gamma7"]["no_clock"], 59, 0.5)

# --- варианты протокола
u = {(x["receipts"], x["w"], x["release_mean_gap"]): x for x in r["updates"]}
chk("подтверждение, w = 1", u[("confirm", 1, None)]["q0_sim"], 22.00, 0.005)
chk("подтверждение, w = 1: интервал", u[("confirm", 1, None)]["q0_ci"], 0.02, 0.005)
chk("подтверждение, w = 2", u[("confirm", 2, None)]["q0_sim"], 21.98, 0.005)
chk("подтверждение, w = 2: интервал", u[("confirm", 2, None)]["q0_ci"], 0.02, 0.005)
chk("подтверждение по (13)", T / 2 + 7, 22, 1e-9)
chk("квитанция с новым выпуском, w = 1", u[("resign", 1, 30)]["q0_sim"], 37.4, 0.05)
chk("квитанция с новым выпуском, w = 2", u[("resign", 2, 30)]["q0_sim"], 43.1, 0.05)
chk("без обновлений, w = 1", an.q0_ring(T, 1, 7.0), 52, 1e-9)
chk("без обновлений, w = 2", an.q0_ring(T, 2, 7.0), 82, 1e-9)
chk("эпоха выпуска, w = 1", u[("issue", 1, 30)]["q0_sim"], 41.0, 0.05)
chk("эпоха выпуска, w = 2", u[("issue", 2, 30)]["q0_sim"], 47.9, 0.05)
ac = r["auth_channel"]
chk("связки от точки обновления: Q0 имитация", ac["q0_sim"], 50.39, 0.005)
chk("связки от точки обновления: Q0 интервал", ac["q0_ci"], 0.02, 0.005)
chk("связки от точки обновления: Q0 по (14)", ac["q0_formula"], 50.39, 0.005)
chk("связки от точки обновления: P_F имитация", ac["pfr_sim_7"], 0.1041, 0.00005)
chk("связки от точки обновления: P_F интервал", ac["pfr_ci_7"], 0.0006, 0.00005)
chk("связки от точки обновления: P_F по (15)", ac["pfr_formula_7"], 0.1040, 0.00005)
at = {x["eta"]: x for x in r["attack"]}
chk("атака, eta = 0,001: имитация", at[0.001]["sim"], 0.0506, 0.00005)
chk("атака, eta = 0,001: граница", at[0.001]["bound"], 0.052, 0.0005)
chk("атака, eta = 0,01: имитация", at[0.01]["sim"], 0.402, 0.0005)
chk("атака, eta = 0,01: граница", at[0.01]["bound"], 0.52, 0.005)

# --- пример по измерениям [4]
ce, cg = r["calibrated"]["exp"], r["calibrated"]["gamma"]
chk("медиана 60 сут, показательный закон: E[A]", ce["mean_first"], 87, 0.5)
chk("медиана 60 сут, показательный закон: E[A] = 60 / ln 2", 60 / math.log(2), 87, 0.5)
chk("медиана 60 сут, гамма-парк: E[A]", cg["mean_first"], 145, 0.5)
chk("пример: Q0 по (2), показательный закон", ce["q0_formula"], 132, 0.5)
chk("пример: Q0 по (2), гамма-парк", cg["q0_formula"], 190, 0.5)
chk("пример: Q0 имитация", ce["q0_sim"], 131.56, 0.005)
chk("пример: интервал", ce["q0_ci"], 0.17, 0.005)
qa = r["quantiles"]["after_withdrawal"]
chk("пример: до 1 %, показательный закон, сут", qa["ics_exp"]["0.01"], 399, 0.5)
chk("пример: до 1 %, гамма-парк, сут", qa["ics_gamma"]["0.01"], 1304, 0.5)
chk("пример: Q0 с часами", ce["q0_clock_sim"], 45, 0.5)

# --- таблица 2
t2 = [("only_emergency", None, None, None, (17.0, 97.0, 247.0), 0.0, 0.0),
      ("planned", 30, 0, 22.0, (13.8, 20.5, 21.4), 0.186, 12.2),
      ("planned", 30, 1, 52.0, (16.8, 42.2, 47.9), 0.0093, 12.2),
      ("planned", 30, 2, 82.0, (17.0, 57.7, 71.3), 0.0005, 12.2),
      ("planned", 60, 1, 97.0, (17.0, 63.3, 81.6), 0.0002, 6.1),
      ("planned", 90, 1, 142.0, (17.0, 76.1, 109.4), None, 4.1),
      ("clock", 30, 1, 45.0, (16.5, 37.5, 41.9), 0.0158, 12.2),
      ("auth_channel", 30, 1, 50.4, (15.2, 40.5, 46.3), 0.104, 12.2)]
for i, (s, st) in enumerate(zip(r["strategies"], t2), 1):
    assert s["label"] == st[0]
    if st[3] is not None:
        chk(f"T2 строка {i}: Q0", s["q0"], st[3], 0.05)
    for dl, val in zip(("10", "90", "240"), st[4]):
        chk(f"T2 строка {i}: Q1, delta = {dl}", s["q1"][dl], val, 0.05)
    if st[5] is None:
        ok &= s["pfr"] < 0.0001
        count += 1
        print(f"{'OK ' if s['pfr'] < 0.0001 else 'ERR'} T2 строка {i}: P_F = {s['pfr']:.2g}, в статье менее 0,0001")
    else:
        chk(f"T2 строка {i}: P_F", s["pfr"], st[5], 0.0005 if st[5] >= 0.1 else 0.00005)
    chk(f"T2 строка {i}: операций в год", s["changes_per_year"], st[6], 0.05)
s1, s0, sa = r["strategies"][2], r["strategies"][1], r["strategies"][7]
chk("без плановой смены, delta = 240", r["strategies"][0]["q1"]["240"], 247, 0.5)
chk("T = 30, w = 1, delta = 240", s1["q1"]["240"], 48, 0.5)
chk("перекрытие снижает долю отказов, раз", s0["pfr"] / s1["pfr"], 20, 0.5)
chk("запрет связок в пакетах: выигрыш в Q0, сут", s1["q0"] - sa["q0"], 1.6, 0.05)
chk("запрет связок в пакетах: рост доли отказов, раз", sa["pfr"] / s1["pfr"], 11, 0.5)

# --- таблица 3
t3 = [(60, 0, 10, 0, 2, 20.0, 18.3), (60, 0, 10, 30, None, None, None), (60, 7, 10, 0, 4, 10.6, 34.4),
      (90, 7, 10, 30, 1, 41.5, 8.8), (90, 32, 10, 0, 2, 19.3, 19.0), (90, 32, 10, 30, None, None, None),
      (120, 7, 20, 0, 3, 28.3, 12.9), (120, 7, 20, 30, None, None, None), (90, 87, 10, 0, None, None, None)]
sel = {(x["q_max"], round(x["lag"]), x["ell"], x["t_min"]): x for x in r["selection"]}
for i, (q, lg, el, tm, ws, Ts, ns) in enumerate(t3, 1):
    x = sel[(float(q), lg, float(el), float(tm))]
    if ws is None:
        ok &= not x["feasible"]
        count += 1
        print(f"{'OK ' if not x['feasible'] else 'ERR'} T3 строка {i}: решения нет ({x.get('reason')})")
    else:
        chk(f"T3 строка {i}: w", x["w"], ws, 0)
        chk(f"T3 строка {i}: T", x["T"], Ts, 0.051)
        chk(f"T3 строка {i}: операций в год", x["changes_per_year"], ns, 0.051)
chk("f(1) при Q' = 60, ell = 10", an.f_fail(6.0, 1), 0.016, 0.0005)
chk("остаток Q' при Z = 87, сут", 90 - 60 / math.log(2), 3, 0.5)
chk("граница ell ln(1/alpha), сут", 10 * math.log(100), 46, 0.5)

print(f"\nпроверено чисел: {count}; {'все совпадают' if ok else 'ЕСТЬ РАСХОЖДЕНИЯ'}")
sys.exit(0 if ok else 1)
