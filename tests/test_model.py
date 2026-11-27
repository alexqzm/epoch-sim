"""Проверки автомата устройства (правила 1-3), расписания и модели нарушителя."""
import random

from epochsim.contacts import Periodic, Poisson
from epochsim.model import BIG, Device, Keyring, Receipt, Schedule
from epochsim.sim import simulate_theft


def ring(e, w, **kw):
    lo = max(e - w, 1)
    return Keyring(e, lo, lo, **kw)


def test_keyring_and_overlap():
    d = Device()
    assert d.accept_keyring(ring(5, 1))
    assert (d.b, d.lo, d.m) == (5, 4, 4)
    assert d.check(Receipt(5, 5, 1)) == "ADMIT"
    assert d.check(Receipt(4, 4, 1)) == "ADMIT"      # ключ прошлой эпохи в перекрытии
    assert d.check(Receipt(3, 3, 1)) == "KEY"        # ключ вне связки
    assert d.check(Receipt(6, 6, 1)) == "KEY"        # ключ будущей эпохи неизвестен


def test_keyring_monotone():
    d = Device()
    d.accept_keyring(ring(5, 1))
    assert not d.accept_keyring(ring(5, 1))
    assert not d.accept_keyring(ring(4, 1))
    assert d.accept_keyring(ring(7, 1))
    assert d.check(Receipt(5, 5, 1)) == "KEY"


def test_state_commit_ratchet_and_rollback():
    d = Device()
    d.accept_keyring(ring(5, 1))
    assert d.offer(Receipt(5, 5, 10)) == "ADMIT"
    assert (d.v, d.m) == (10, 5)
    assert d.check(Receipt(4, 4, 11)) == "POLICY"    # фиксация состояния подняла наименьшую эпоху
    assert d.check(Receipt(5, 5, 9)) == "ROLLBACK"


def test_single_epoch_key_blocks_epoch_fast_forward():
    d = Device()
    d.accept_keyring(ring(5, 0))
    assert d.check(Receipt(epoch=9, key=5, svn=1)) == "KEY"   # ключ эпохи 5 в эпохе 9 не действует


def test_multi_epoch_key_allows_epoch_fast_forward():
    d = Device()
    d.accept_keyring(ring(5, 0, span=5))                      # как --epoch-lo 5 --epoch-hi 10
    assert d.offer(Receipt(epoch=10, key=5, svn=1)) == "ADMIT"  # квитанция нарушителя
    assert d.m == 10
    d.accept_keyring(Keyring(7, 7, 7, span=5))                # штатная связка эпохи 7
    assert d.check(Receipt(epoch=7, key=7, svn=2)) == "POLICY"  # подлинная квитанция отвергнута


def test_emergency_revokes_and_reset_recovers():
    T, w, t_emerg = 30.0, 1, 4 * 30.0 + 12.0     # кража в эпохе 5, смена через 12 суток от её начала
    plain = Schedule(T, w, t_emerg)
    assert plain.epoch_at(t_emerg - 1e-9) == 5 and plain.epoch_at(t_emerg) == 6
    d = Device()
    d.accept_keyring(plain.keyring_at(4 * 30.0 + 1.0))
    assert d.offer(Receipt(5, 5, BIG)) == "ADMIT"             # нарушитель завысил номер версии
    d.accept_keyring(plain.keyring_at(t_emerg))
    assert d.check(Receipt(5, 5, BIG)) == "KEY"               # похищенный ключ отозван
    assert d.check(Receipt(6, 6, 7)) == "ROLLBACK"            # без сброса устройство заблокировано

    with_reset = Schedule(T, w, t_emerg, reset_svn=7)
    d2 = Device()
    d2.accept_keyring(with_reset.keyring_at(4 * 30.0 + 1.0))
    d2.offer(Receipt(5, 5, BIG))
    d2.accept_keyring(with_reset.keyring_at(t_emerg + 100.0))  # устройство пропустило связку e*
    assert d2.v == 7
    ep = with_reset.epoch_at(t_emerg + 100.0)
    assert d2.check(Receipt(ep, ep, 7)) == "ADMIT"
    assert d2.check(Receipt(ep, ep, 6)) == "ROLLBACK"
    assert d2.check(Receipt(5, 5, BIG)) == "KEY"


def test_overlap_never_reaches_revoked_keys():
    s = Schedule(30.0, 3, t_emerg=100.0)
    for t in (100.0, 131.0, 162.0, 400.0):
        k = s.keyring_at(t)
        assert k.lo >= s.e_star and k.floor == k.lo


def test_clock_variant_expires_key():
    s = Schedule(30.0, 1, clock=True)
    d = Device()
    d.accept_keyring(s.keyring_at(4 * 30.0 + 1.0))          # связка эпохи 5: ключи 4 и 5
    assert d.key_expiry(5) == 6 * 30.0 and d.key_expiry(4) == 5 * 30.0
    r = Receipt(5, 5, 1)
    assert d.check(r, now=179.9) == "ADMIT"
    assert d.check(r, now=180.0) == "KEY"                   # срок действия ключа истёк без контакта
    assert d.check(r) == "ADMIT"                            # без часов устройство ключ по-прежнему принимает


def test_adversary_delivers_genuine_keyring():
    s = Schedule(30.0, 1)
    d = Device()
    d.accept_keyring(s.keyring(3))                        # устройство отстало: связка эпохи 3
    probe = Receipt(epoch=5, key=5, svn=BIG)              # квитанция нарушителя, ключ эпохи 5 похищен
    assert d.check(probe) == "KEY"                        # одной квитанции недостаточно
    c = d.clone()
    assert c.accept_keyring(s.keyring(5))                 # нарушитель предъявляет подлинную связку эпохи 5
    assert c.check(probe) == "ADMIT"
    assert (d.b, d.m) == (3, 2)                           # проба на копии состояние не меняет
    d.accept_keyring(s.keyring(7))                        # после контакта: связка без ключа эпохи 5
    c = d.clone()
    assert not c.accept_keyring(s.keyring(5))             # старую связку устройство не примет
    assert c.check(probe) == "KEY"


def test_confirmed_receipt_closes_exposure():
    s = Schedule(30.0, 2)
    d = Device()
    d.accept_keyring(s.keyring(6))                        # связка эпохи 6 ещё содержит ключ эпохи 5
    probe = Receipt(epoch=5, key=5, svn=BIG)
    assert d.check(probe) == "ADMIT"
    assert d.offer(Receipt(epoch=6, key=6, svn=3)) == "ADMIT"   # подтверждена квитанция эпохи 6
    assert d.check(probe) == "POLICY"                     # квитанция нарушителя отвергнута по эпохе


def test_exposure_identity_for_strong_adversary():
    rng = random.Random(7)
    T, w = 30.0, 1
    for _ in range(2000):
        a = rng.random() * T
        x = simulate_theft(rng, Periodic(7.0), T, w, a).exposure
        r = x - ((w + 1) * T - a)                         # X = (H - a) + R, 0 <= R < 7
        assert -1e-9 <= r < 7.0 + 1e-9


def test_keyring_ban_never_increases_exposure():
    T, w = 30.0, 1
    for seed in range(200):
        a = random.Random(seed).random() * T
        strong = simulate_theft(random.Random(seed), Poisson(1 / 7), T, w, a).exposure
        weak = simulate_theft(random.Random(seed), Poisson(1 / 7), T, w, a, adversary="receipt").exposure
        assert weak <= strong + 1e-9
