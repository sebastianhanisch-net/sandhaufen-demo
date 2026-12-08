"""Kern des Sandhaufens (Abelian Sandpile) auf dem L x L-Gitter: Schwelle 4, vierer Nachbarschaft, offener Rand = Senke.

Eine Zelle mit mindestens 4 Körnern kippt: sie gibt je ein Korn an jeden der vier Nachbarn ab; was über den Rand fällt, geht in die Senke (Ecken verlieren
zwei Körner, Randzellen eins). Stabil heißt: jede Zelle hat höchstens 3 Körner. Die Größe einer Lawine ist die Zahl der Kippungen (nicht die Fläche, nicht die Zeit).

Jede Regel ist eine eigene Funktion mit expliziten Ein- und Ausgaben (DEMO-PLAYBOOK §1b); Zufall nur über einen übergebenen Generator (SplitMix64).
Die Gruppen-Seite (Burning, Identität, Smith-Normalform) steht in `sdh_gruppe.py`, die exakte Formel in `sdh_exakt.py`.

Zwei Bauformen derselben Regel, die gegeneinander geprüft werden: die parallele Runde (`stabilisiere`, auch als Stapel über viele Zustände) und das einzelne
Kippen in vorgegebener Reihenfolge (`stabilisiere_seriell`); dazu die Fenster-Fassung für einzelne Körner (`zugabe`), die nur das Rechteck bearbeitet, in dem
instabile Zellen liegen können."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

SCHWELLE = 4


# ----------------------------------------------------------------------------- Nachbarschaft
@lru_cache(maxsize=None)
def nachbarn(L: int) -> tuple[tuple[int, ...], ...]:
    """Nachbarn jeder Zelle (Index i*L + j) im Gitter mit offenem Rand: vier im Inneren, drei am Rand, zwei in der Ecke."""
    liste = []
    for i in range(L):
        for j in range(L):
            liste.append(tuple(p * L + q for p, q in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)) if 0 <= p < L and 0 <= q < L))
    return tuple(liste)


def verlust_je_kippung(L: int) -> np.ndarray:
    """Körner, die eine Kippung der Zelle in die Senke schickt: 4 minus Zahl der Nachbarn im Gitter."""
    return np.array([4 - len(nb) for nb in nachbarn(L)], dtype=np.int64).reshape(L, L)


# ----------------------------------------------------------------------------- parallele Runden
def kippe_runde(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eine parallele Runde: alle instabilen Zellen kippen gleichzeitig, jede so oft, wie sie vier Körner hat (t = z // 4).
    z: (..., L, L) mit ganzen Zahlen >= 0. Rückgabe: neuer Zustand, Kippzahlen t dieser Runde. Verändert z nicht."""
    t = z >> 2
    neu = z - 4 * t
    neu[..., 1:, :] += t[..., :-1, :]
    neu[..., :-1, :] += t[..., 1:, :]
    neu[..., :, 1:] += t[..., :, :-1]
    neu[..., :, :-1] += t[..., :, 1:]
    return neu, t


def stabilisiere(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Alle Kippungen bis zum Stillstand. Rückgabe: Endzustand, Kippzahl je Zelle (Odometer), Zahl der Runden (bei einem Stapel: die längste).
    Funktioniert für ein Gitter (L, L) und für einen Stapel (N, L, L); verändert die Eingabe nicht."""
    z = np.array(z, copy=True)
    odo = np.zeros_like(z)
    runden = 0
    while True:
        neu, t = kippe_runde(z)
        if not t.any():
            return z, odo, runden
        odo += t
        z = neu
        runden += 1


def stabilisiere_verlauf(z: np.ndarray, max_runden: int = 400) -> tuple[list[np.ndarray], np.ndarray, int]:
    """Wie `stabilisiere` für ein Gitter, aber mit allen Zuständen nach jeder Runde (Index 0 = Anfang). Rückgabe: Zustände, Odometer, verlorene Körner."""
    z = np.array(z, copy=True)
    zustaende = [z]
    odo = np.zeros_like(z)
    for _ in range(max_runden):
        neu, t = kippe_runde(z)
        if not t.any():
            break
        odo += t
        z = neu
        zustaende.append(z)
    verlust = int((odo * verlust_je_kippung(z.shape[-1])).sum())
    return zustaende, odo, verlust


def verlorene_koerner(odo: np.ndarray) -> int:
    """Körner, die über den Rand in die Senke gefallen sind, aus dem Odometer (Kippzahl je Zelle)."""
    return int((odo * verlust_je_kippung(odo.shape[-1])).sum())


@dataclass(frozen=True)
class Lawine:
    endzustand: np.ndarray
    odometer: np.ndarray
    kippungen: int        # Größe s = Zahl aller Kippungen
    runden: int           # parallele Runden bis zum Stillstand
    verlust: int          # in die Senke gefallene Körner
    zustaende: tuple      # Zustand nach jeder Runde, Index 0 = nach Zugabe des Korns


def lawine_von_zugabe(z: np.ndarray, i: int, j: int, koerner: int = 1) -> Lawine:
    """Ein Korn (oder mehrere) auf Zelle (i, j) legen und stabilisieren, mit allen Zwischenzuständen (nur für kleine Gitter)."""
    start = np.array(z, copy=True)
    start[i, j] += koerner
    zustaende, odo, verlust = stabilisiere_verlauf(start)
    return Lawine(zustaende[-1], odo, int(odo.sum()), len(zustaende) - 1, verlust, tuple(zustaende))


# ----------------------------------------------------------------------------- einzelnes Kippen in vorgegebener Reihenfolge
def stabilisiere_seriell(z: np.ndarray, wahl: str, gegenregel: bool = False, rng=None, max_kippungen: int = 5_000_000) -> tuple[np.ndarray, np.ndarray]:
    """Kippt immer genau eine instabile Zelle, bis keine mehr da ist. `wahl`: "erste" (kleinster Index), "letzte" (größter Index) oder "zufall"
    (gleichverteilt unter den instabilen Zellen, braucht `rng` mit `below`). `gegenregel=True` ist die Fehlform, in der ein Korn verloren geht, wenn sein
    Nachbar schon instabil ist (kein Teil des Modells; sie zeigt, was der Satz von Dhar braucht). Rückgabe: Endzustand, Kippzahl je Zelle."""
    L = z.shape[0]
    nb = nachbarn(L)
    zellen = [int(v) for v in np.asarray(z).ravel()]
    odo = [0] * (L * L)
    instabil = {c for c, v in enumerate(zellen) if v >= SCHWELLE}
    schritte = 0
    while instabil:
        if wahl == "erste":
            c = min(instabil)
        elif wahl == "letzte":
            c = max(instabil)
        elif wahl == "zufall":
            c = sorted(instabil)[rng.below(len(instabil))]
        else:
            raise ValueError(f"unbekannte Wahl: {wahl}")
        zellen[c] -= SCHWELLE
        odo[c] += 1
        if zellen[c] < SCHWELLE:
            instabil.discard(c)
        for q in nb[c]:
            if gegenregel and zellen[q] >= SCHWELLE:
                continue
            zellen[q] += 1
            if zellen[q] >= SCHWELLE:
                instabil.add(q)
        schritte += 1
        if schritte > max_kippungen:
            raise RuntimeError("zu viele Kippungen")
    return np.array(zellen, dtype=z.dtype).reshape(L, L), np.array(odo, dtype=np.int64).reshape(L, L)


# ----------------------------------------------------------------------------- einzelne Körner auf großen Gittern (gepolstert)
def mit_polster(z: np.ndarray) -> np.ndarray:
    """Zustand (L, L) in ein Feld (L+2, L+2) legen; der Rahmen sammelt die Körner der Senke und wird nie gekippt."""
    L = z.shape[0]
    P = np.zeros((L + 2, L + 2), dtype=np.int32)
    P[1:-1, 1:-1] = z
    return P


def innen(P: np.ndarray) -> np.ndarray:
    return P[1:-1, 1:-1]


def senke(P: np.ndarray) -> int:
    """Körner im Rahmen (= in die Senke gefallen)."""
    return int(P.sum() - P[1:-1, 1:-1].sum())


def stabilisiere_polster(P: np.ndarray) -> tuple[int, int]:
    """Ganzes Gitter stabilisieren (parallele Runden auf dem gepolsterten Feld, in place). Rückgabe: Zahl der Kippungen, Zahl der Runden."""
    gesamt = 0
    runden = 0
    while True:
        innen_ = P[1:-1, 1:-1]
        t = innen_ >> 2
        c = int(t.sum())
        if c == 0:
            return gesamt, runden
        gesamt += c
        runden += 1
        innen_ -= t << 2
        P[0:-2, 1:-1] += t
        P[2:, 1:-1] += t
        P[1:-1, 0:-2] += t
        P[1:-1, 2:] += t


def zugabe(P: np.ndarray, i: int, j: int) -> tuple[int, int]:
    """Ein Korn auf die Zelle (i, j) (Index im gepolsterten Feld, 1 bis L) legen und die Lawine bearbeiten, aber nur im Rechteck, in dem Zellen instabil sein
    können (Fenster-Fassung; ergibt dasselbe wie `stabilisiere_polster`). Rückgabe: Kippungen s, parallele Runden."""
    L = P.shape[0] - 2
    P[i, j] += 1
    if P[i, j] < SCHWELLE:
        return 0, 0
    lo_i = hi_i = i
    lo_j = hi_j = j
    s = 0
    runden = 0
    while True:
        teil = P[lo_i:hi_i + 1, lo_j:hi_j + 1]
        t = teil >> 2
        c = int(t.sum())
        if c == 0:
            return s, runden
        s += c
        runden += 1
        teil -= t << 2
        P[lo_i - 1:hi_i, lo_j:hi_j + 1] += t
        P[lo_i + 1:hi_i + 2, lo_j:hi_j + 1] += t
        P[lo_i:hi_i + 1, lo_j - 1:hi_j] += t
        P[lo_i:hi_i + 1, lo_j + 1:hi_j + 2] += t
        zeilen = np.flatnonzero(t.any(axis=1))
        spalten = np.flatnonzero(t.any(axis=0))
        lo_i, hi_i = max(lo_i + int(zeilen[0]) - 1, 1), min(lo_i + int(zeilen[-1]) + 1, L)
        lo_j, hi_j = max(lo_j + int(spalten[0]) - 1, 1), min(lo_j + int(spalten[-1]) + 1, L)


# ----------------------------------------------------------------------------- Torus ohne Senke
@dataclass(frozen=True)
class TorusLauf:
    endet: bool
    runden: int             # Runden bis zum Stillstand, oder bis zur ersten Wiederkehr eines Zustands
    kippungen: int          # Kippungen bis dahin
    periode: int            # bei endet=False: Zahl der Runden zwischen den beiden gleichen Zuständen; sonst 0
    endzustand: np.ndarray  # bei endet=False: der Zustand, der zum zweiten Mal auftritt


def torus_runde(z: np.ndarray) -> tuple[np.ndarray, int]:
    """Eine parallele Runde auf dem Torus (Ränder verbunden, nichts geht verloren). Rückgabe: neuer Zustand, Zahl der Kippungen."""
    t = z >> 2
    neu = z - 4 * t + np.roll(t, 1, axis=0) + np.roll(t, -1, axis=0) + np.roll(t, 1, axis=1) + np.roll(t, -1, axis=1)
    return neu, int(t.sum())


def torus_lauf(z: np.ndarray, max_runden: int = 100_000) -> TorusLauf:
    """Kippt synchron, bis der Zustand stabil ist oder ein Zustand zum zweiten Mal auftritt. Die Rechnung ist deterministisch: Wiederkehr eines Zustands
    heißt, dass das Kippen nie endet (ein Beweis im Einzelfall, keine Schrittgrenze). Für kleine Tori (der Zustandsraum ist endlich) endet jede Rechnung."""
    z = np.array(z, copy=True)
    gesehen = {z.tobytes(): 0}
    kippungen = 0
    for r in range(1, max_runden + 1):
        neu, c = torus_runde(z)
        if c == 0:
            return TorusLauf(True, r - 1, kippungen, 0, z)
        kippungen += c
        z = neu
        key = z.tobytes()
        if key in gesehen:
            return TorusLauf(False, r, kippungen, r - gesehen[key], z)
        gesehen[key] = r
    raise RuntimeError("keine Entscheidung innerhalb von max_runden")
