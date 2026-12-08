"""Rekurrente Zustände und ihre Gruppe (Dhar 1990), alles ganzzahlig und exakt.

Rekurrent heißt: nach genügend Zugaben immer wieder vorkommend, also in der abgeschlossenen Klasse der Markov-Kette „Korn zugeben, stabilisieren“. Die
rekurrenten Zustände bilden mit der Verknüpfung „addieren, stabilisieren“ (⊕) eine endliche abelsche Gruppe; ihre Ordnung ist die Determinante der Matrix
4I - A (A: Nachbarschaftsmatrix des Gitters), also die Zahl der Spannbäume des (L+1) x (L+1)-Gitterpunkt-Graphen. Das Burning-Kriterium (Dhar) entscheidet
Rekurrenz in einem Durchlauf: Zugabe von beta (je Randzelle so viele Körner, wie sie Kanten zur Senke hat), und jede Zelle muss genau einmal kippen."""

import math
from functools import lru_cache

import numpy as np

from sdh_kern import nachbarn, stabilisiere


# ----------------------------------------------------------------------------- Matrizen und exakte Ganzzahlrechnung
def laplace_matrix(L: int) -> list[list[int]]:
    """4I - A für das L x L-Gitter mit Senke (Zeilen und Spalten nach Zellindex i*L + j)."""
    nb = nachbarn(L)
    n = L * L
    M = [[0] * n for _ in range(n)]
    for c in range(n):
        M[c][c] = 4
        for q in nb[c]:
            M[c][q] -= 1
    return M


def determinante(M: list[list[int]]) -> int:
    """Determinante einer ganzzahligen Matrix nach Bareiss (exakt, ohne Brüche)."""
    A = [r[:] for r in M]
    n = len(A)
    vorzeichen = 1
    vorher = 1
    for k in range(n - 1):
        if A[k][k] == 0:
            tausch = next((r for r in range(k + 1, n) if A[r][k] != 0), None)
            if tausch is None:
                return 0
            A[k], A[tausch] = A[tausch], A[k]
            vorzeichen = -vorzeichen
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                A[i][j] = (A[i][j] * A[k][k] - A[i][k] * A[k][j]) // vorher
        vorher = A[k][k]
    return vorzeichen * A[n - 1][n - 1]


@lru_cache(maxsize=None)
def zahl_rekurrenter_zustaende(L: int) -> int:
    """Ordnung der Gruppe: Determinante von 4I - A."""
    return determinante(laplace_matrix(L))


def gitter_laplace_reduziert(K: int) -> list[list[int]]:
    """Laplace-Matrix des K x K-Gittergraphen (Knoten = Gitterpunkte, Kanten = Nachbarn) ohne die letzte Zeile und Spalte (Matrix-Baum-Satz)."""
    n = K * K
    M = [[0] * n for _ in range(n)]
    for i in range(K):
        for j in range(K):
            c = i * K + j
            for p, q in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if 0 <= p < K and 0 <= q < K:
                    M[c][c] += 1
                    M[c][p * K + q] -= 1
    return [r[: n - 1] for r in M[: n - 1]]


@lru_cache(maxsize=None)
def spannbaumzahl_gitter(K: int) -> int:
    """Zahl der Spannbäume des K x K-Gittergraphen nach dem Matrix-Baum-Satz (Kirchhoff): Determinante der reduzierten Laplace-Matrix."""
    return determinante(gitter_laplace_reduziert(K))


def invariantenteiler(M: list[list[int]]) -> list[int]:
    """Diagonale der Smith-Normalform einer ganzzahligen quadratischen Matrix (nur Einträge ungleich 1 sind interessant). Die Gruppe ist das Produkt
    der zyklischen Gruppen Z_d über diese Teiler d; ihr Produkt ist die Determinante."""
    A = [r[:] for r in M]
    n = len(A)
    diag = []
    for t in range(n):
        while True:
            best = None
            for i in range(t, n):
                for j in range(t, n):
                    if A[i][j] != 0 and (best is None or abs(A[i][j]) < abs(A[best[0]][best[1]])):
                        best = (i, j)
            if best is None:
                return diag + [0] * (n - t)
            i, j = best
            A[t], A[i] = A[i], A[t]
            for r in range(n):
                A[r][t], A[r][j] = A[r][j], A[r][t]
            p = A[t][t]
            fertig = True
            for i in range(t + 1, n):
                q = A[i][t] // p
                if q:
                    for j in range(t, n):
                        A[i][j] -= q * A[t][j]
                if A[i][t]:
                    fertig = False
            for j in range(t + 1, n):
                q = A[t][j] // p
                if q:
                    for i in range(t, n):
                        A[i][j] -= q * A[i][t]
                if A[t][j]:
                    fertig = False
            if fertig:
                schlecht = next(((i, j) for i in range(t + 1, n) for j in range(t + 1, n) if A[i][j] % p), None)
                if schlecht is None:
                    diag.append(abs(p))
                    break
                for j in range(t, n):
                    A[t][j] += A[schlecht[0]][j]
    return diag


@lru_cache(maxsize=None)
def gruppenstruktur(L: int) -> tuple[int, ...]:
    """Invariantenteiler (ohne die Einsen) der Gruppe der rekurrenten Zustände: Z_d1 x Z_d2 x ..."""
    return tuple(d for d in invariantenteiler(laplace_matrix(L)) if d != 1)


# ----------------------------------------------------------------------------- Burning, Verknüpfung, Identität
def burning_zugabe(L: int) -> np.ndarray:
    """beta: je Zelle so viele Körner, wie sie Kanten zur Senke hat (Ecke 2, Randzelle 1, innen 0)."""
    b = np.zeros((L, L), dtype=np.int16)
    b[0, :] += 1
    b[-1, :] += 1
    b[:, 0] += 1
    b[:, -1] += 1
    return b


def ist_rekurrent(z: np.ndarray) -> np.ndarray:
    """Burning-Test (Dhar) für ein Gitter (L, L) oder einen Stapel (N, L, L) stabiler Zustände: nach Zugabe von beta kippt jede Zelle genau einmal."""
    z = np.asarray(z)
    L = z.shape[-1]
    _, odo, _ = stabilisiere(z.astype(np.int16) + burning_zugabe(L))
    return (odo == 1).all(axis=(-2, -1))


def addiere(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Verknüpfung ⊕: Zellen addieren und stabilisieren."""
    return stabilisiere(np.asarray(a).astype(np.int16) + np.asarray(b).astype(np.int16))[0]


def maximalzustand(L: int) -> np.ndarray:
    """Alle Zellen 3: der größte stabile Zustand, rekurrent."""
    return np.full((L, L), 3, dtype=np.int16)


def identitaet(L: int) -> np.ndarray:
    """Neutrales Element e der Gruppe: e = stab(2 c - stab(2 c)) mit c = Maximalzustand (Dhar)."""
    c2 = 2 * maximalzustand(L)
    return stabilisiere(c2 - stabilisiere(c2)[0])[0]


def ordnung_des_elements(c: np.ndarray, e: np.ndarray, grenze: int = 100_000) -> int:
    """Kleinstes k >= 1 mit c ⊕ ... ⊕ c (k-mal) = e."""
    aktuell = np.asarray(c).astype(np.int16)
    for k in range(1, grenze + 1):
        if np.array_equal(aktuell, e):
            return k
        aktuell = addiere(aktuell, c)
    raise RuntimeError("Ordnung nicht gefunden")


def anzahl_mit_ordnung_teilt(struktur: tuple[int, ...], k: int) -> int:
    """Zahl der Elemente von Z_d1 x Z_d2 x ..., deren Ordnung k teilt: Produkt der ggT(k, d)."""
    return math.prod(math.gcd(k, d) for d in struktur)


# ----------------------------------------------------------------------------- alle Zustände (nur für L <= 3)
def alle_stabilen_zustaende(L: int) -> np.ndarray:
    """Alle 4^(L*L) stabilen Zustände als Stapel (N, L, L); Index = Zahl zur Basis 4 mit Zelle 0 als niedrigster Ziffer."""
    n = L * L
    if n > 9:
        raise ValueError("nur für L <= 3")
    idx = np.arange(4 ** n, dtype=np.int64)
    z = np.empty((4 ** n, n), dtype=np.int16)
    for c in range(n):
        z[:, c] = (idx >> (2 * c)) & 3
    return z.reshape(-1, L, L)


def zustandscode(z: np.ndarray) -> np.ndarray:
    n = z.shape[1] * z.shape[2]
    return z.reshape(z.shape[0], n).astype(np.int64) @ (1 << (2 * np.arange(n, dtype=np.int64)))


def rekurrent_nach_definition(L: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """Rekurrenz nach DEFINITION, ohne Burning: Übergänge „Korn auf Zelle v, stabilisieren“ für alle Zustände; die abgeschlossene Klasse ist die Menge der vom
    Maximalzustand aus erreichbaren Zustände, und sie ist die einzige, wenn jeder Zustand den Maximalzustand erreicht.
    Rückgabe: alle Zustände, Maske der rekurrenten, ob es genau eine abgeschlossene Klasse gibt."""
    n = L * L
    Z = alle_stabilen_zustaende(L)
    N = Z.shape[0]
    nachfolger = np.empty((n, N), dtype=np.int64)
    for v in range(n):
        a = Z.copy()
        a[:, v // L, v % L] += 1
        nachfolger[v] = zustandscode(stabilisiere(a)[0])
    mx = int(zustandscode(maximalzustand(L)[None])[0])
    erreicht = np.zeros(N, dtype=bool)
    erreicht[mx] = True
    front = np.array([mx])
    while front.size:
        neu = np.unique(nachfolger[:, front].ravel())
        neu = neu[~erreicht[neu]]
        erreicht[neu] = True
        front = neu
    erreicht_max = np.zeros(N, dtype=bool)
    erreicht_max[mx] = True
    while True:
        alt = int(erreicht_max.sum())
        for v in range(n):
            erreicht_max |= erreicht_max[nachfolger[v]]
        if int(erreicht_max.sum()) == alt:
            break
    return Z, erreicht, bool(erreicht_max.all())
