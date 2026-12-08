"""Anpassung und Test der Lawinengrößen (sdh_fit): Mini-Fälle von Hand, Selbstprüfung an gezogenen Potenzgesetzen, Zweig-Tests des Verwerfens."""

import numpy as np
import pytest

import sdh_fit as F
from sdh_rng import SplitMix64
from sdh_zufall import block_gleichverteilt

LO, HI = 10, 1000


def ziehe(a, n, lo, hi, seed, abschnitt=None):
    """n Werte aus der abgeschnittenen Potenzverteilung (Inversion der Verteilungsfunktion), optional mit Abschnitt: Werte über `abschnitt` werden verworfen."""
    cdf = np.cumsum(F.pmf(a, lo, hi))
    u = block_gleichverteilt(SplitMix64(seed), n)
    s = lo + np.minimum(np.searchsorted(cdf, u, side="left"), hi - lo)
    return s if abschnitt is None else s[s <= abschnitt]


def test_pmf_summe_eins_und_verhaeltnis_wie_potenz():
    p = F.pmf(1.5, 2, 5)
    assert p.sum() == pytest.approx(1.0)
    assert p[0] / p[2] == pytest.approx((4 / 2) ** 1.5)  # s = 2 gegen s = 4
    assert len(p) == 4


def test_haeufigkeiten_zaehlen_nur_das_fenster():
    cnt = F.haeufigkeiten([1, 2, 2, 3, 5, 9, 10], 2, 5)
    assert cnt.tolist() == [2, 1, 0, 1]  # s = 2, 3, 4, 5; die 1, die 9 und die 10 liegen außerhalb


def test_ml_trifft_den_exponenten_bei_idealen_haeufigkeiten_und_d_ist_null():
    for a in (0.8, 1.2, 2.0):
        cnt = F.pmf(a, LO, HI) * 1e6  # ideale (nicht ganzzahlige) Häufigkeiten
        a_hat, D = F.anpassen(cnt, LO, HI)
        assert a_hat == pytest.approx(a, abs=0.0021)  # Gitter 0,002
        assert D < 1e-3


def test_ks_abstand_mini_fall_von_hand():
    """Fenster 1 bis 2, a = 0: die Verteilung ist (1/2, 1/2). Alle Werte bei s = 1: empirisch (1, 1), Modell (1/2, 1): D = 1/2."""
    assert F.ks_abstand(np.array([4.0, 0.0]), 0.0, 1, 2) == pytest.approx(0.5)
    assert F.ks_abstand(np.array([2.0, 2.0]), 0.0, 1, 2) == pytest.approx(0.0)


def test_ziehung_aus_dem_potenzgesetz_wird_nicht_verworfen_und_a_kommt_zurueck():
    s = ziehe(1.5, 5000, LO, HI, seed=11)
    t = F.anpassungstest(s, LO, HI, SplitMix64(1), B=200)
    assert t["ok"] and t["n"] == 5000
    assert t["a"] == pytest.approx(1.5, abs=0.06)
    assert t["p"] > 0.05
    assert t["d_95"] < t["feste_schwelle"]  # die feste Schwelle 1,36/sqrt(n) ist nach dem Neuanpassen zu milde


def test_abschnitt_im_potenzgesetz_wird_verworfen():
    """Gegenfall (Zweig „verworfen“): dasselbe Gesetz, aber nur Werte bis 300 im Fenster bis 1000: das Fenster passt nicht zu den Daten."""
    s = ziehe(1.5, 12000, LO, HI, seed=12, abschnitt=300)
    t = F.anpassungstest(s, LO, HI, SplitMix64(2), B=200)
    assert t["ok"] and t["p"] < 0.05
    assert t["p"] == pytest.approx(1 / 201, abs=1e-12)  # kleinster möglicher Wert (1 + 0) / (B + 1)
    assert t["D"] > t["feste_schwelle"]


def test_bootstrap_p_ist_ein_vielfaches_von_eins_durch_b_plus_eins_und_nie_null():
    b = F.bootstrap(1.3, 300, 0.0, LO, HI, SplitMix64(3), B=50)
    assert b["p"] == pytest.approx(1.0)  # D beobachtet = 0: jede Ziehung ist mindestens so groß
    b = F.bootstrap(1.3, 300, 1.0, LO, HI, SplitMix64(3), B=50)
    assert b["p"] == pytest.approx(1 / 51)  # D beobachtet = 1: keine Ziehung erreicht es, p bleibt über null


def test_bootstrap_ist_bei_gleichem_zufalls_seed_gleich():
    a = F.bootstrap(1.3, 200, 0.05, LO, HI, SplitMix64(4), B=20)
    b = F.bootstrap(1.3, 200, 0.05, LO, HI, SplitMix64(4), B=20)
    assert a == b


def test_weniger_als_30_lawinen_im_fenster_ergibt_keine_aussage():
    t = F.anpassungstest(np.arange(10, 39), LO, HI, SplitMix64(5), B=10)  # 29 Werte
    assert t == {"n": 29, "ok": False}
    assert F.anpassungstest(np.arange(10, 40), LO, HI, SplitMix64(5), B=10)["ok"]  # 30 Werte: genau die Grenze, inklusive


def test_binning_regel_stueck5_auf_gezogenem_potenzgesetz():
    s = ziehe(1.5, 40000, 1, 10000, seed=13)
    mitten, dichte, zahl, steigung = F.logbin_regel_stueck5(s, 1, 10000)
    assert steigung == pytest.approx(-1.5, abs=0.1)
    assert int(zahl.sum()) == len(s)
    assert np.all(np.diff(mitten) > 0)


def test_binning_weniger_als_drei_zaehlende_bins_gibt_keine_steigung():
    s = np.array([10] * 6 + [100] * 6)  # zwei Bins mit mindestens 5 Lawinen
    assert F.logbin_regel_stueck5(s, 10, 1000)[3] is None
    s = np.array([10] * 6 + [100] * 6 + [1000] * 6)  # drei Bins: Steigung vorhanden
    assert F.logbin_regel_stueck5(s, 10, 1000)[3] is not None


def test_binning_ganzzahlige_grenzen_und_dichte_ist_zahl_durch_breite():
    """Von Hand: Fenster 1 bis 5, Grenzen 10^(0 / 0,2 / 0,4 / 0,6) gerundet = 1, 2, 3, 4, dazu hi + 1 = 6; Bins [1,2) [2,3) [3,4) [4,6) mit Breiten 1, 1, 1, 2."""
    s = np.array([1, 2, 2, 3, 3, 3, 4, 4, 4, 4])
    mitten, dichte, zahl, steigung = F.logbin_regel_stueck5(s, 1, 5)
    assert zahl.tolist() == [1, 2, 3, 4]
    assert dichte.tolist() == [1.0, 2.0, 3.0, 2.0]
    assert steigung is None  # kein Bin mit mindestens 5 Lawinen
