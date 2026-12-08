"""Exakte Größen des Sandhaufens: mittlere Kippzahl je Korn im stationären Zustand.

Im stationären Zustand gilt für ein Korn auf einer gleichverteilt gezogenen Zelle: E[Kippzahl] = (1/L^2) * 1^T (4I - A)^(-1) 1. Der Grund ist die
Linearität: das Odometer u (Kippzahl je Zelle) erfüllt (4I - A) u = Zugabe - Änderung des Zustands, und im Mittel ändert sich der Zustand nicht (stationär).
Das Mittel ist exakt, die Verteilung der Lawinengrößen (der schwere Tail) ist es nicht.

Die Matrix 4I - A ist eine Kronecker-Summe zweier Pfad-Matrizen mit Eigenwerten 2 - 2 cos(j pi/(L+1)); daraus folgt die Rechnung in O(L^3) ohne die große Matrix."""

from fractions import Fraction

import numpy as np


def mittlere_kippzahl(L: int) -> float:
    """(1/L^2) * 1^T (4I - A)^(-1) 1 über die Eigenzerlegung (Sinus-Basis) der Pfad-Matrix."""
    j = np.arange(1, L + 1)
    lam = 2 - 2 * np.cos(j * np.pi / (L + 1))
    S = np.sqrt(2 / (L + 1)) * np.sin(np.outer(np.arange(1, L + 1), j) * np.pi / (L + 1))
    a = S.T @ np.ones(L)
    return float((np.outer(a ** 2, a ** 2) / (lam[:, None] + lam[None, :])).sum()) / (L * L)


def mittlere_kippzahl_bruch(L: int) -> Fraction:
    """Dieselbe Größe als exakter Bruch (Gauß-Elimination mit Brüchen; nur für kleine L, die Matrix hat L^4 Einträge)."""
    from sdh_gruppe import laplace_matrix

    M = laplace_matrix(L)
    n = L * L
    A = [[Fraction(v) for v in M[i]] + [Fraction(1)] for i in range(n)]
    for k in range(n):
        p = next(r for r in range(k, n) if A[r][k] != 0)
        A[k], A[p] = A[p], A[k]
        piv = A[k][k]
        A[k] = [v / piv for v in A[k]]
        for r in range(n):
            if r != k and A[r][k] != 0:
                f = A[r][k]
                A[r] = [x - f * y for x, y in zip(A[r], A[k])]
    return sum(A[i][n] for i in range(n)) / n


def konstante_einheitsquadrat(M: int = 4000) -> float:
    """c = Mittel der Lösung von -Laplace(phi) = 1 auf dem Einheitsquadrat (Reihe über ungerade m, n); es gilt mittlere_kippzahl(L) ~ c (L+1)^4 / L^2."""
    ung = np.arange(1, M + 1, 2, dtype=float)
    m, n = np.meshgrid(ung, ung)
    return float((64 / (np.pi ** 6 * m ** 2 * n ** 2 * (m ** 2 + n ** 2))).sum())


def naeherung(L: int, c: float | None = None) -> float:
    """c (L+1)^4 / L^2: die Form, in der die exakte Zahl mit L wächst (Näherung, nicht exakt)."""
    return (konstante_einheitsquadrat() if c is None else c) * (L + 1) ** 4 / L ** 2
