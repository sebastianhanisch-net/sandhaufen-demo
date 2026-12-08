"""Blockweise Zufallszahlen aus SplitMix64 (numpy), bitgleich zur Folge von `sdh_rng.SplitMix64`.

Der Zustand von SplitMix64 wächst je Ziehung um eine Konstante; die i-te Ausgabe ist eine feste Mischfunktion des Zustands. Damit lässt sich ein ganzer Block
auf einmal berechnen (uint64 mit Überlauf), und der Generator steht danach genau da, wo er nach n einzelnen Ziehungen stünde. `tests/test_zufall.py` prüft
die Gleichheit mit der einzelnen Ziehung. Kein `hash()`, kein numpy-Zufallsgenerator: gleiche Zufalls-Seeds geben auf jeder Plattform dieselben Zahlen."""

import decimal

import numpy as np

from sdh_rng import MASK, SplitMix64

_GAMMA = 0x9E3779B97F4A7C15
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB


def block_u64(rng: SplitMix64, n: int) -> np.ndarray:
    """n aufeinanderfolgende 64-Bit-Ausgaben; der Zustand von `rng` rückt um n Ziehungen weiter."""
    if n <= 0:
        return np.zeros(0, dtype=np.uint64)
    schritte = np.arange(1, n + 1, dtype=np.uint64) * np.uint64(_GAMMA)
    z = schritte + np.uint64(rng.state)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(_M1)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(_M2)
    z = z ^ (z >> np.uint64(31))
    rng.state = (rng.state + n * _GAMMA) & MASK
    return z


def block_gleichverteilt(rng: SplitMix64, n: int) -> np.ndarray:
    """n Zahlen in [0, 1) mit 53 Bit, dieselben wie n Aufrufe von `rng.random()`."""
    return (block_u64(rng, n) >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def block_ganz(rng: SplitMix64, n: int, bis: int) -> np.ndarray:
    """n Ganzzahlen in 0 .. bis-1 (Rest der Division, wie `rng.below`)."""
    return (block_u64(rng, n) % np.uint64(bis)).astype(np.int64)


def block_poisson(rng: SplitMix64, n: int, rate: float) -> np.ndarray:
    """n Poisson-verteilte Ganzzahlen (Inversion über die Verteilungsfunktion, Rate unter 2): je Zahl eine Gleichverteilte."""
    u = block_gleichverteilt(rng, n)
    return np.searchsorted(poisson_schranken(rate), u, side="right").astype(np.int64)


def poisson_schranken(rate: float) -> np.ndarray:
    """Verteilungsfunktion P(X <= k), k = 0, 1, ...; mit `decimal` gerechnet (kein `exp` der C-Bibliothek: gleiche Bits auf jeder Plattform)."""
    kontext = decimal.Context(prec=45)
    p = kontext.exp(-decimal.Decimal(rate))
    summe = p
    schranken = []
    k = 0
    while summe < 1 - decimal.Decimal("1e-15") and k < 60:
        schranken.append(float(summe))
        k += 1
        p = p * decimal.Decimal(rate) / k
        summe += p
    return np.array(schranken)
