"""Автомат устройства и объекты обмена.

Правило 2 повторяет проверки квитанции допуска в scii-verify 0.1.0 (коммит 1c4ac0f):
проверка ключа (ключ есть в связке и действует в эпохе квитанции, там проверка 3), проверка
эпохи (эпоха не ниже минимальной, проверка 8), проверка версии (номер версии не ниже
установленного, проверка 9) и фиксация состояния после установки (шаг 12).
Правило приёма связки (П1) и сброс номера версии (П3) в scii-verify 0.1.0 отсутствуют:
поле состояния keyring_epoch там зарезервировано, но не обновляется. Здесь они заданы моделью.
Состояние (b, m, v) считается защищённым: установленный образ изменить его не может.
"""
from __future__ import annotations

from dataclasses import dataclass

BIG = 10**15  # номер версии, заведомо превышающий любой установленный


@dataclass(frozen=True)
class Keyring:
    """Связка эпохи: подписана корневым ключом владельца политики."""

    epoch: int                  # e, эпоха связки
    lo: int                     # наименьшая эпоха ключа в связке (обычно e - w)
    floor: int                  # наименьшая допустимая эпоха квитанций
    span: int = 0               # ключ эпохи j действует в эпохах j..j+span (в модели span = 0)
    rev_epoch: int | None = None    # эпоха внеочередной смены, после которой сброшен номер версии
    reset_svn: int | None = None    # значение v0 для сброса
    expiry: tuple[float, ...] | None = None   # вариант с часами: срок действия каждого ключа lo..epoch


@dataclass(frozen=True)
class Receipt:
    """Квитанция допуска: эпоха политики, эпоха ключа подписи, номер версии образа."""

    epoch: int
    key: int
    svn: int


class Device:
    """Состояние устройства: эпоха связки b, наименьшая эпоха m, номер версии v."""

    __slots__ = ("b", "lo", "span", "m", "v", "expiry")

    def __init__(self) -> None:
        self.b = 0      # keyring_epoch
        self.lo = 1     # наименьшая эпоха ключа в связке
        self.span = 0
        self.expiry = None
        self.m = 0      # min_policy_epoch
        self.v = 0      # installed_svn

    def clone(self) -> "Device":
        """Копия состояния: на ней проверяется, был бы принят пакет нарушителя."""
        c = Device.__new__(Device)
        c.b, c.lo, c.span, c.expiry, c.m, c.v = self.b, self.lo, self.span, self.expiry, self.m, self.v
        return c

    # П1: приём связки
    def accept_keyring(self, ring: Keyring) -> bool:
        if ring.epoch <= self.b:
            return False                     # связка не новее действующей
        if ring.rev_epoch is not None and self.b < ring.rev_epoch and ring.reset_svn is not None:
            self.v = ring.reset_svn          # П3: сброс номера версии при внеочередной смене
        self.b, self.lo, self.span, self.expiry = ring.epoch, ring.lo, ring.span, ring.expiry
        self.m = max(self.m, ring.floor)
        return True

    def key_expiry(self, key: int) -> float:
        """Срок действия ключа по часам устройства (бесконечность, если часы не используются)."""
        if self.expiry is None or not (self.lo <= key <= self.b):
            return float("inf")
        return self.expiry[key - self.lo]

    # П2: проверки 3, 8, 9
    def check(self, r: Receipt, now: float | None = None) -> str:
        in_ring = self.lo <= r.key <= self.b
        in_span = r.key <= r.epoch <= r.key + self.span
        if not (in_ring and in_span):
            return "KEY"
        if now is not None and now >= self.key_expiry(r.key):
            return "KEY"                     # вариант с часами: срок действия ключа истёк
        if r.epoch < self.m:
            return "POLICY"
        if r.svn < self.v:
            return "ROLLBACK"
        return "ADMIT"

    # шаг 12: фиксация состояния после установки
    def install(self, r: Receipt) -> None:
        self.v = r.svn
        self.m = max(self.m, r.epoch)

    def offer(self, r: Receipt) -> str:
        """Предъявить квитанцию: проверить и при допуске установить образ."""
        res = self.check(r)
        if res == "ADMIT":
            self.install(r)
        return res


class Schedule:
    """Расписание смены эпох владельцем политики.

    Плановая смена каждые T: эпоха e занимает [(e-1)T, eT). Связка эпохи e содержит ключи эпох
    max(e-w, r)..e, где r - эпоха последней внеочередной смены. Внеочередная смена в момент
    t_emerg открывает эпоху e* = (текущая эпоха) + 1 без перекрытия, расписание отсчитывается
    от t_emerg заново.
    """

    def __init__(self, T: float, w: int, t_emerg: float | None = None,
                 reset_svn: int | None = None, span: int = 0, clock: bool = False) -> None:
        self.T, self.w, self.t_emerg, self.reset_svn, self.span = T, w, t_emerg, reset_svn, span
        self.clock = clock
        self.e_star = None if t_emerg is None else int(t_emerg // T) + 2

    def key_expiry(self, j: int) -> float:
        """Плановый момент изъятия ключа эпохи j: начало эпохи j + w + 1."""
        if self.e_star is not None and j >= self.e_star:
            return self.t_emerg + (j - self.e_star + self.w + 1) * self.T
        return (j + self.w) * self.T

    def epoch_at(self, t: float) -> int:
        if self.t_emerg is not None and t >= self.t_emerg:
            return self.e_star + int((t - self.t_emerg) // self.T)
        return int(t // self.T) + 1

    def keyring(self, e: int) -> Keyring:
        if self.e_star is not None and e >= self.e_star:
            lo = max(e - self.w, self.e_star)
            rev, reset = self.e_star, self.reset_svn
        else:
            lo, rev, reset = max(e - self.w, 1), None, None
        exp = tuple(self.key_expiry(j) for j in range(lo, e + 1)) if self.clock else None
        return Keyring(e, lo, lo, self.span, rev, reset, exp)

    def keyring_at(self, t: float) -> Keyring:
        return self.keyring(self.epoch_at(t))
