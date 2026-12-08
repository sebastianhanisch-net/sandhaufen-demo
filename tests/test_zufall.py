"""Zufall: SplitMix64 (Kopie der Vorlage) und die blockweise numpy-Fassung. Kopier-Test gegen die Vorlage, Gleichheit Block gegen Einzelziehung, Plattformfestigkeit."""

import ast
from pathlib import Path

import numpy as np
import pytest

import sdh_rng
import sdh_zufall as Z
from sdh_rng import SplitMix64

ROOT = Path(__file__).resolve().parent.parent


def test_kopie_stimmt_mit_der_vorlage_ueberein_falls_vorhanden():
    """sdh_rng.py ist die Vorlage tools/templates/rng_splitmix64_exact.py des Website-Repos, wörtlich kopiert; gibt es die Quelle, sind alle Funktionen und Klassen gleich."""
    src = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"
    if not src.exists():
        pytest.skip("Vorlage nicht vorhanden")
    mine = Path(sdh_rng.__file__).read_text(encoding="utf-8")
    theirs = src.read_text(encoding="utf-8")

    def definitionen(text):
        return {n.name: ast.get_source_segment(text, n) for n in ast.parse(text).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}

    a, b = definitionen(mine), definitionen(theirs)
    assert set(a) == set(b)
    assert {name for name in a if a[name] != b[name]} == set()


def test_bekannte_werte_von_splitmix64():
    """Referenzwerte von SplitMix64 mit Zufalls-Seed 0 (aus der Definition von Vigna, von Hand fortgeschrieben): die ersten beiden Ausgaben."""
    r = SplitMix64(0)
    assert r.next_u64() == 0xE220A8397B1DCDAF
    assert r.next_u64() == 0x6E789E6AA1B965F4


@pytest.mark.parametrize("seed", [0, 1, 20261208, 2 ** 64 - 1])
def test_block_ist_gleich_der_einzelziehung_und_der_zustand_rueckt_gleich_weiter(seed):
    a, b = SplitMix64(seed), SplitMix64(seed)
    einzeln = [a.next_u64() for _ in range(257)]
    block = Z.block_u64(b, 257)
    assert [int(x) for x in block] == einzeln
    assert a.state == b.state
    assert a.next_u64() == b.next_u64()


def test_block_gleichverteilt_und_ganz_entsprechen_random_und_below():
    a, b = SplitMix64(7), SplitMix64(7)
    assert np.array_equal(Z.block_gleichverteilt(a, 50), np.array([b.random() for _ in range(50)]))
    a, b = SplitMix64(8), SplitMix64(8)
    assert Z.block_ganz(a, 50, 7).tolist() == [b.below(7) for _ in range(50)]


def test_block_der_laenge_null_und_gleichverteilung():
    r = SplitMix64(3)
    assert Z.block_u64(r, 0).size == 0 and r.state == 3
    u = Z.block_gleichverteilt(SplitMix64(3), 100000)
    assert 0.0 <= u.min() and u.max() < 1.0 and abs(u.mean() - 0.5) < 0.01


def test_poisson_schranken_gegen_exakte_summe():
    """P(X <= k) = e^-r * sum r^j/j!: mit Brüchen und einer Reihe für e^-r nachgerechnet (Rate 1/2 und 1/4)."""
    from fractions import Fraction

    for rate in (Fraction(1, 2), Fraction(1, 4)):
        s = Z.poisson_schranken(float(rate))
        e_neg = sum(Fraction((-1) ** m) * rate ** m / _fak(m) for m in range(40))
        p = e_neg
        summe = Fraction(0)
        for k in range(4):
            summe += p
            assert abs(float(summe) - s[k]) < 1e-12
            p = p * rate / (k + 1)


def _fak(m):
    out = 1
    for i in range(2, m + 1):
        out *= i
    return out


def test_poisson_mittel_und_varianz():
    k = Z.block_poisson(SplitMix64(5), 200000, 0.5)
    assert abs(k.mean() - 0.5) < 0.01 and abs(k.var() - 0.5) < 0.02
    assert k.min() == 0
