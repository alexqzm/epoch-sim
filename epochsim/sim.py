"""Имитация: устройство, расписание смены эпох, кража ключа, пакеты с задержкой доставки.

Уязвимость устройства определяется пробой на копии его состояния. Нарушитель (режим "keyrings")
предъявляет подлинную связку эпохи похищенного ключа и квитанцию, подписанную этим ключом.
В режиме "receipt" он предъявляет только квитанцию: так считалась версия 0.1.0, и так ведёт себя
протокол, в котором связки принимаются только от точки обновления.
Аналитические условия в имитации не используются.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .model import BIG, Device, Receipt, Schedule

EPOCH0 = 5   # номер эпохи, ключ которой похищают (любой номер больше w + 1)


@dataclass
class TheftResult:
    exposure: float          # X: суммарное время, когда устройство приняло бы пакет нарушителя


def simulate_theft(rng: random.Random, contacts, T: float, w: int, a: float,
                   d: float | None = None, *, adversary: str = "keyrings",
                   release_rate: float = 0.0, receipts: str = "resign",
                   grid: list[float] | None = None, grid_hits: list[int] | None = None,
                   clock: bool = False) -> TheftResult:
    """Одно устройство, одна кража ключа эпохи EPOCH0 в возрасте эпохи a.

    d - задержка обнаружения (None: кража не обнаружена).
    adversary - "keyrings": нарушитель доставляет устройству подлинную связку и квитанцию;
                "receipt": только квитанцию.
    Установка подлинных обновлений на контактах (фиксация состояния после установки поднимает
    минимальную эпоху) задаётся параметром receipts:
      "resign"  - выпуски идут пуассоновским потоком release_rate; квитанция действующего выпуска
                  переподписывается в каждой эпохе; устройство принимает её вместе с новым выпуском;
      "issue"   - то же, но квитанция несёт эпоху выпуска и не переподписывается;
      "confirm" - переподпись в каждой эпохе, и устройство на каждом контакте проверяет свежую
                  квитанцию уже установленного действующего выпуска (release_rate не нужен).
    grid / grid_hits - сетка времён после кражи для доли уязвимых устройств q(t).
    """
    e = EPOCH0
    t0 = (e - 1) * T
    t_theft = t0 + a
    t_emerg = None if d is None else t_theft + d
    sched = Schedule(T, w, t_emerg, clock=clock)
    dev = Device()
    probe = Receipt(epoch=e, key=e, svn=BIG)
    ring_e = sched.keyring(e) if adversary == "keyrings" else None

    def status(now: float) -> tuple[bool, float]:
        """Был бы принят пакет нарушителя и до какого момента (срок действия ключа по часам)."""
        c = dev
        if ring_e is not None:
            c = dev.clone()
            c.accept_keyring(ring_e)
        ok = c.check(probe, now=now if clock else None) == "ADMIT"
        return ok, (c.key_expiry(e) if clock else math.inf)

    # срок, после которого ни одна новая связка похищенный ключ уже не содержит
    t_end = t0 + (w + 1) * T if t_emerg is None else min(t_emerg, t0 + (w + 1) * T)

    updates = release_rate > 0 or receipts == "confirm"
    next_release = t0 + rng.expovariate(release_rate) if release_rate > 0 else math.inf
    svn, rel_epoch = 0, e
    t = t0 + contacts.first(rng)
    vulnerable, cut = status(t0)
    since = t0
    exposure = 0.0
    gi = 0
    while True:
        # доля уязвимых: отметить узлы сетки, пройденные до события t
        if grid is not None:
            while gi < len(grid) and t_theft + grid[gi] < t:
                if vulnerable and t_theft + grid[gi] < cut:
                    grid_hits[gi] += 1
                gi += 1
        if vulnerable:
            exposure += max(0.0, min(t, cut) - max(since, t_theft))
        dev.accept_keyring(sched.keyring_at(t))
        if updates:
            ep = sched.epoch_at(t)
            while next_release <= t:
                svn += 1
                rel_epoch = sched.epoch_at(next_release)
                next_release += rng.expovariate(release_rate)
            if receipts == "confirm":
                dev.offer(Receipt(epoch=ep, key=ep, svn=svn))
            elif svn > dev.v:
                j = ep if receipts == "resign" else rel_epoch
                dev.offer(Receipt(epoch=j, key=j, svn=svn))
        vulnerable, cut = status(t)
        since = t
        if t >= t_end and not vulnerable:
            break
        t += contacts.gap(rng)
    return TheftResult(exposure)


def simulate_package(rng: random.Random, contacts, T: float, w: int, latency,
                     carry_keyring: bool = True) -> str:
    """Подлинный пакет: выпущен в случайный момент эпохи, доставлен с задержкой latency(rng).

    До доставки устройство получает на контактах только связки. При carry_keyring пакет несёт
    связку своей эпохи; иначе связки принимаются только от точки обновления.
    Возвращает код исхода проверки квитанции.
    """
    e = EPOCH0
    t0 = (e - 1) * T
    s = t0 + rng.random() * T
    t_deliver = s + latency(rng)
    sched = Schedule(T, w)
    dev = Device()
    t = t0 + contacts.first(rng)
    while t < t_deliver:
        dev.accept_keyring(sched.keyring_at(t))
        t += contacts.gap(rng)
    if carry_keyring:
        dev.accept_keyring(sched.keyring(e))
    return dev.check(Receipt(epoch=e, key=e, svn=1))


def mean_ci(xs: list[float]) -> tuple[float, float]:
    """Среднее и полуширина 95-процентного доверительного интервала."""
    n = len(xs)
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, 1.96 * math.sqrt(var / n)


def prop_ci(k: int, n: int) -> tuple[float, float]:
    p = k / n
    return p, 1.96 * math.sqrt(max(p * (1 - p), 1e-12) / n)
