"""Anpassung einer abgeschnittenen diskreten Potenzverteilung an Lawinengrößen: Maximum Likelihood, Kolmogorov-Smirnov-Abstand, parametrischer Bootstrap.

Vorab festgelegt (Entscheidungskriterien, bevor gemessen wird):
 * Modell: p(s) proportional zu s^(-a) für s = lo bis hi (ganze Zahlen), a aus einem Gitter 0,2 bis 3,0 in Schritten 0,002, per Maximum Likelihood
   (Clauset, Shalizi, Newman 2009: statt Gerade im Log-Log-Histogramm). Lawinen außerhalb des Fensters zählen nicht mit.
 * Abstand: D = größter Abstand zwischen empirischer und angepasster Verteilungsfunktion (Kolmogorov-Smirnov).
 * Güte: parametrischer Bootstrap. n Werte aus dem angepassten Modell ziehen, a NEU anpassen, D neu messen; p = (1 + Zahl der Ziehungen mit D >= D beobachtet) / (B + 1).
   Die feste Schwelle 1,36/sqrt(n) des KS-Tests gilt nur für feste Parameter und ist hier zu milde, weil a aus denselben Daten stammt.
 * „Verworfen“ heißt p < 0,05 und wird nur mit diesem p genannt. Unabhängige Lawinen sind angenommen (nicht geprüft).
Dazu die Steigung im Log-Log-Histogramm mit der Binning-Regel des Waldbrand-Stücks (ganzzahlige Grenzen, 5 Bins je Dekade, Bin zählt ab 5 Lawinen, mindestens
3 Bins); sie ist eine Steigungsangabe, kein Test. Zufall: SplitMix64 (`sdh_zufall`)."""

from functools import lru_cache

import numpy as np

from sdh_zufall import block_gleichverteilt

A_GITTER = np.arange(0.2, 3.0, 0.002)
SCHWELLE_VERWORFEN = 0.05


@lru_cache(maxsize=32)
def _fenster(lo: int, hi: int):
    ks = np.arange(lo, hi + 1, dtype=float)
    lk = np.log(ks)
    lnz = np.array([np.log(np.exp(-a * lk).sum()) for a in A_GITTER])
    return ks, lk, lnz


def haeufigkeiten(groessen, lo: int, hi: int) -> np.ndarray:
    """Zahl der Lawinen je Größe s = lo..hi (Größen außerhalb des Fensters zählen nicht)."""
    s = np.asarray(groessen)
    s = s[(s >= lo) & (s <= hi)].astype(np.int64)
    return np.bincount(s - lo, minlength=hi - lo + 1).astype(float)


def pmf(a: float, lo: int, hi: int) -> np.ndarray:
    ks, lk, _ = _fenster(lo, hi)
    w = np.exp(-a * lk)
    return w / w.sum()


def ml_exponent(cnt: np.ndarray, lo: int, hi: int) -> float:
    """a mit größter Likelihood für die Häufigkeiten `cnt` (je s = lo..hi); Auflösung des Gitters 0,002."""
    _, lk, lnz = _fenster(lo, hi)
    n = float(cnt.sum())
    ll = -A_GITTER * float((cnt * lk).sum()) - n * lnz
    return float(A_GITTER[int(np.argmax(ll))])


def ks_abstand(cnt: np.ndarray, a: float, lo: int, hi: int) -> float:
    n = float(cnt.sum())
    return float(np.abs(np.cumsum(cnt) / n - np.cumsum(pmf(a, lo, hi))).max())


def anpassen(cnt: np.ndarray, lo: int, hi: int) -> tuple[float, float]:
    """a (ML) und D (KS) für die Häufigkeiten im Fenster."""
    a = ml_exponent(cnt, lo, hi)
    return a, ks_abstand(cnt, a, lo, hi)


def bootstrap(a: float, n: int, D_beob: float, lo: int, hi: int, rng, B: int = 1000) -> dict:
    """Parametrischer Bootstrap: B mal n Werte aus dem angepassten Modell ziehen (Inversion der Verteilungsfunktion), a neu anpassen, D neu messen.
    Rückgabe: p, 95%-Punkt der Bootstrap-D, Streuung des neu angepassten a."""
    cdf = np.cumsum(pmf(a, lo, hi))
    Ds = np.empty(B)
    As = np.empty(B)
    letzte = hi - lo
    for b in range(B):
        u = block_gleichverteilt(rng, n)
        idx = np.minimum(np.searchsorted(cdf, u, side="left"), letzte)
        cnt = np.bincount(idx, minlength=hi - lo + 1).astype(float)
        a_b, D_b = anpassen(cnt, lo, hi)
        Ds[b] = D_b
        As[b] = a_b
    p = (1 + int((Ds >= D_beob).sum())) / (B + 1)
    return {"p": p, "d_95": float(np.quantile(Ds, 0.95)), "a_streuung": float(As.std(ddof=1)), "B": B}


def anpassungstest(groessen, lo: int, hi: int, rng, B: int = 1000) -> dict:
    """Komplette Prüfung im Fenster [lo, hi]: Zahl n der Lawinen darin, a, D, Bootstrap-p. Bei weniger als 30 Lawinen im Fenster: keine Aussage (n_zu_klein)."""
    cnt = haeufigkeiten(groessen, lo, hi)
    n = int(cnt.sum())
    if n < 30:
        return {"n": n, "ok": False}
    a, D = anpassen(cnt, lo, hi)
    bs = bootstrap(a, n, D, lo, hi, rng, B)
    return {"n": n, "ok": True, "a": a, "D": D, "feste_schwelle": 1.36 / np.sqrt(n), **bs}


def logbin_regel_stueck5(groessen, lo: int, hi: int, je_dekade: int = 5):
    """Binning wie im Waldbrand-Stück: ganzzahlige Grenzen, `je_dekade` Bins je Zehnerpotenz, Dichte = Zahl/Breite, Bin zählt ab 5 Lawinen.
    Rückgabe: (Mitten, Dichten, Zahl je Bin, Steigung der Geraden im Log-Log; None bei weniger als 3 zählenden Bins)."""
    s = np.asarray(groessen)
    s = s[(s >= lo) & (s <= hi)]
    kanten = np.unique(np.round(10 ** np.arange(np.log10(lo), np.log10(hi) + 1e-9, 1.0 / je_dekade)).astype(int))
    if kanten[-1] < hi:
        kanten = np.append(kanten, hi + 1)
    zahl, _ = np.histogram(s, bins=kanten)
    dichte = zahl / np.diff(kanten)
    mitten = np.sqrt(kanten[:-1] * (kanten[1:] - 1 + 1e-9))
    gut = zahl >= 5
    if gut.sum() < 3:
        return mitten, dichte, zahl, None
    steigung = float(np.polyfit(np.log10(mitten[gut]), np.log10(dichte[gut]), 1)[0])
    return mitten, dichte, zahl, steigung
