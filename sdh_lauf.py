"""Läufe des zufällig gefütterten Sandhaufens: Einschwingen durch Sammelzugabe, stationäre Lawinen, Dichte, Anfangszustände.

Zufall: SplitMix64 (`sdh_rng`), blockweise über `sdh_zufall`. Die Zufalls-Seeds stehen immer im Aufruf; kein Zustand außerhalb der Argumente.

Sammelzugabe: viele Körner auf einmal (je Zelle Poisson-verteilt), danach stabilisieren. Nach der abelschen Eigenschaft ist das Ergebnis dasselbe wie die
Einzelzugabe derselben Körner in beliebiger Reihenfolge (Zustand und Gesamtkippzahl); das verkürzt das Einschwingen. Die einzelnen Lawinen entstehen nur bei
Einzelzugabe."""

from dataclasses import dataclass

import numpy as np

import sdh_kern as K
from sdh_rng import SplitMix64
from sdh_zufall import block_ganz, block_poisson

BLOECKE = 10  # Standardfehler aus Blockmitteln der Zeitreihe


def anfangszustand(L: int, start: str, rng: SplitMix64) -> np.ndarray:
    """Stabile Anfangszustände: "null" (alle 0), "gleich" (je Zelle gleichverteilt 0 bis 3, Mittel 1,5), "drei" (alle 3)."""
    if start == "null":
        return np.zeros((L, L), dtype=np.int32)
    if start == "drei":
        return np.full((L, L), 3, dtype=np.int32)
    if start == "gleich":
        return block_ganz(rng, L * L, 4).reshape(L, L).astype(np.int32)
    raise ValueError(f"unbekannter Start: {start}")


def sammelzugabe(P: np.ndarray, rate: float, rng: SplitMix64) -> tuple[int, int]:
    """Je Zelle Poisson(rate) Körner dazu, dann das ganze Gitter stabilisieren (in place). Rückgabe: Zahl der Körner, Zahl der Kippungen."""
    L = P.shape[0] - 2
    koerner = block_poisson(rng, L * L, rate).reshape(L, L).astype(np.int32)
    P[1:-1, 1:-1] += koerner
    kipp, _ = K.stabilisiere_polster(P)
    return int(koerner.sum()), kipp


def einschwingen(L: int, start: str, rng: SplitMix64, koerner_je_zelle: float, rate: float = 0.25) -> tuple[np.ndarray, list[float]]:
    """Gepolstertes Feld im Zustand nach `koerner_je_zelle` Körnern je Zelle (in Schritten der Sammelzugabe). Rückgabe: Feld, Dichte nach jedem Schritt
    (Index 0 = Anfangsdichte)."""
    P = K.mit_polster(anfangszustand(L, start, rng))
    K.stabilisiere_polster(P)
    dichte = [float(K.innen(P).mean())]
    for _ in range(int(round(koerner_je_zelle / rate))):
        sammelzugabe(P, rate, rng)
        dichte.append(float(K.innen(P).mean()))
    return P, dichte


@dataclass(frozen=True)
class Mittelwert:
    wert: float
    se: float          # Standardfehler aus 10 Blockmitteln
    n: int             # Zahl der Körner (Einzelzugabe) bzw. Körner der Sammelzugaben


def block_mittel(werte: np.ndarray, gewichte: np.ndarray | None = None, bloecke: int = BLOECKE) -> tuple[float, float]:
    """Mittel und Standardfehler aus `bloecke` gleich großen Blöcken (Rest am Ende entfällt). Mit Gewichten: Summe der Werte / Summe der Gewichte je Block."""
    m = len(werte) // bloecke
    if m == 0:
        return float(np.mean(werte)) if len(werte) else 0.0, float("nan")
    w = werte[: m * bloecke].reshape(bloecke, m).astype(float)
    if gewichte is None:
        bm = w.mean(axis=1)
        gesamt = float(w.mean())
    else:
        g = gewichte[: m * bloecke].reshape(bloecke, m).astype(float)
        bm = w.sum(axis=1) / g.sum(axis=1)
        gesamt = float(w.sum() / g.sum())
    return gesamt, float(np.std(bm, ddof=1) / np.sqrt(bloecke))


def mittlere_kippzahl_gemessen(P: np.ndarray, schritte: int, rate: float, rng: SplitMix64) -> Mittelwert:
    """Mittlere Kippzahl je Korn im (angenommen) stationären Zustand, aus Sammelzugaben: je Schritt Körner und Kippungen zählen; Block = zehnter Teil der Schritte.
    Gleich dem Mittel der Einzelzugabe, weil die Kippzahl nach der abelschen Eigenschaft nicht von der Reihenfolge abhängt."""
    koerner = np.zeros(schritte)
    kipp = np.zeros(schritte)
    for k in range(schritte):
        koerner[k], kipp[k] = sammelzugabe(P, rate, rng)
    wert, se = block_mittel(kipp, koerner)
    return Mittelwert(wert, se, int(koerner.sum()))


@dataclass(frozen=True)
class LawinenLauf:
    L: int
    seed: int
    koerner: int
    groessen: np.ndarray     # Kippungen je Korn (0 = keine Lawine), Länge = koerner
    runden: np.ndarray       # parallele Runden je Korn
    dichte: np.ndarray       # Dichte nach jedem `dichte_alle`-ten Korn
    dichte_alle: int
    verlust_je_korn: float
    einschwingen_dichte: tuple


def stationaerer_lauf(L: int, koerner: int, seed: int, einschwing_je_zelle: float = 12.0, dichte_alle: int = 500) -> LawinenLauf:
    """Einschwingen durch Sammelzugabe aus gleichverteilt 0 bis 3, dann `koerner` Einzelkörner auf gleichverteilt gezogene Zellen; je Korn die Größe der Lawine."""
    rng = SplitMix64(seed)
    P, spur = einschwingen(L, "gleich", rng, einschwing_je_zelle, rate=0.5)
    zeilen = 1 + block_ganz(rng, koerner, L)
    spalten = 1 + block_ganz(rng, koerner, L)
    groessen = np.zeros(koerner, dtype=np.int64)
    runden = np.zeros(koerner, dtype=np.int32)
    dichte = []
    senke0 = K.senke(P)
    for k in range(koerner):
        if k % dichte_alle == 0:
            dichte.append(float(K.innen(P).mean()))
        groessen[k], runden[k] = K.zugabe(P, int(zeilen[k]), int(spalten[k]))
    verlust = (K.senke(P) - senke0) / koerner
    return LawinenLauf(L, seed, koerner, groessen, runden, np.array(dichte), dichte_alle, verlust, tuple(spur))


def lauf_zusammenfassung(lauf: LawinenLauf) -> dict:
    """Kennzahlen eines Laufs: Mittel der Kippzahl je Korn (Standardfehler aus 10 Blöcken), Zeitmittel der Dichte, Zählungen."""
    s = lauf.groessen
    mittel, se = block_mittel(s)
    dichte, dichte_se = block_mittel(lauf.dichte)
    return {
        "L": lauf.L, "seed": lauf.seed, "koerner": lauf.koerner,
        "lawinen": int((s > 0).sum()), "mittel_kippzahl": mittel, "mittel_se": se,
        "dichte": dichte, "dichte_se": dichte_se, "verlust_je_korn": lauf.verlust_je_korn,
        "s_max": int(s.max()), "runden_max": int(lauf.runden.max()),
        "zahl_ab_10": int((s >= 10).sum()), "zahl_ab_100": int((s >= 100).sum()),
        "zahl_ab_1000": int((s >= 1000).sum()), "zahl_ab_10000": int((s >= 10000).sum()),
    }


# ----------------------------------------------------------------------------- Anfangszustände für die Experimente
def rekurrenter_zufallszustand(L: int, rng: SplitMix64, koerner_je_zelle: float = 6.0) -> np.ndarray:
    """Ein rekurrenter Zustand: der Maximalzustand ist rekurrent, und Zugaben führen nie aus der Klasse heraus; nach einigen Körnern je Zelle ist der
    Zustand ein Zufallszustand der Klasse (ob gleichverteilt über die Klasse, ist nicht geprüft; für die Experimente genügt „rekurrent“)."""
    P = K.mit_polster(np.full((L, L), 3, dtype=np.int32))
    for _ in range(int(round(koerner_je_zelle / 0.5))):
        sammelzugabe(P, 0.5, rng)
    return K.innen(P).copy()


def zufall_stabil(L: int, rng: SplitMix64) -> np.ndarray:
    """Gleichverteilt 0 bis 3 je Zelle."""
    return block_ganz(rng, L * L, 4).reshape(L, L).astype(np.int32)


def zufall_zustand_werte(L: int, rng: SplitMix64, werte: tuple[int, ...]) -> np.ndarray:
    """Je Zelle gleichverteilt aus `werte` (z. B. (2, 3))."""
    idx = block_ganz(rng, L * L, len(werte))
    return np.array(werte, dtype=np.int32)[idx].reshape(L, L)
