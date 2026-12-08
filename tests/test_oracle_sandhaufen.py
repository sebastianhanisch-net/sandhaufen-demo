"""Orakel-Tests des Sandhaufens (DEMO-PLAYBOOK §12, ORACLE-PLAYBOOK §2): jede Kernaussage gegen einen anderen Rechenweg als den der Demo.

* Rekurrent: durch Aufzählung der abgeschlossenen Klasse der Markov-Kette (nicht durch Burning), dagegen Burning, Determinante (Bareiss, Eigenwertprodukt, exakte
  Brüche), Spannbäume des Gitters (Kirchhoff und Aufzählung aller Kantenmengen) und das Kriterium der verbotenen Teilkonfigurationen.
* Mittleres Kippen: exakte Brüche gegen Aufzählung aller rekurrenten Zustände und aller Zugabestellen, dazu scipy (falls vorhanden) für größere L.
* Gruppe: Ordnung jedes Elements durch wiederholtes Addieren gegen die Smith-Normalform (Zahl der Elemente je Teiler), Identität gegen alle rekurrenten Zustände.
Alles zusammen unter etwa 15 s."""

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

import sdh_exakt as X
import sdh_gruppe as G
import sdh_kern as K


@pytest.fixture(scope="module")
def definition():
    """Rekurrenz nach Definition für L = 2 und 3 (alle Zustände, abgeschlossene Klasse)."""
    return {L: G.rekurrent_nach_definition(L) for L in (2, 3)}


# ----------------------------------------------------------------------------- Rekurrenz
def test_rekurrent_nach_definition_gleich_burning_und_determinante(definition):
    for L, erwartet in ((2, 192), (3, 100352)):
        Z, rek, einzige = definition[L]
        assert einzige, "jeder Zustand muss den Maximalzustand erreichen: genau eine abgeschlossene Klasse"
        assert int(rek.sum()) == erwartet == G.zahl_rekurrenter_zustaende(L)
        assert int((G.ist_rekurrent(Z) != rek).sum()) == 0  # Burning gegen Definition auf allen 4^(L*L) Zuständen
    assert 100352 / 4 ** 9 == pytest.approx(49 / 128)


def test_determinante_bareiss_gegen_eigenwertprodukt_und_exakte_brueche():
    for L in range(2, 7):
        d = G.zahl_rekurrenter_zustaende(L)
        prod = 1.0
        for j, k in itertools.product(range(1, L + 1), repeat=2):
            prod *= 4 - 2 * math.cos(j * math.pi / (L + 1)) - 2 * math.cos(k * math.pi / (L + 1))
        assert prod == pytest.approx(d, rel=1e-9)
    for L in (2, 3, 4):  # Gauß mit Brüchen: Produkt der Pivots
        M = [[Fraction(v) for v in r] for r in G.laplace_matrix(L)]
        n = L * L
        det = Fraction(1)
        for k in range(n):
            p = next(r for r in range(k, n) if M[r][k] != 0)
            if p != k:
                M[k], M[p] = M[p], M[k]
                det = -det
            det *= M[k][k]
            for r in range(k + 1, n):
                f = M[r][k] / M[k][k]
                M[r] = [x - f * y for x, y in zip(M[r], M[k])]
        assert det == G.zahl_rekurrenter_zustaende(L)


def spannbaeume_aufzaehlen(K_):
    kanten = []
    for i in range(K_):
        for j in range(K_):
            if j + 1 < K_:
                kanten.append((i * K_ + j, i * K_ + j + 1))
            if i + 1 < K_:
                kanten.append((i * K_ + j, (i + 1) * K_ + j))
    n = K_ * K_
    zahl = 0
    for menge in itertools.combinations(kanten, n - 1):
        eltern = list(range(n))
        gut = True
        for a, b in menge:
            while eltern[a] != a:
                a = eltern[a]
            while eltern[b] != b:
                b = eltern[b]
            if a == b:
                gut = False
                break
            eltern[a] = b
        zahl += gut
    return zahl


def test_spannbaeume_des_gitters_kirchhoff_gegen_aufzaehlung_und_gegen_rekurrente_zustaende():
    assert spannbaeume_aufzaehlen(3) == G.spannbaumzahl_gitter(3) == 192 == G.zahl_rekurrenter_zustaende(2)
    # bekannte Folge der Spannbaumzahlen quadratischer Gitter (aus der Literatur erinnert, hier nur als Gegenprobe): 1, 192, 100352, 557568000
    assert [G.spannbaumzahl_gitter(k) for k in (2, 4, 5)] == [4, 100352, 557568000]
    for L in range(2, 7):
        assert G.spannbaumzahl_gitter(L + 1) == G.zahl_rekurrenter_zustaende(L)


def test_verbotene_teilkonfigurationen_gleich_burning_zustandsweise_zwei_mal_zwei():
    """Zweites Kriterium (Dhar): c ist rekurrent genau dann, wenn es keine nichtleere Zellmenge F gibt, in der jede Zelle weniger Körner hat als Nachbarn in F."""
    L = 2
    nb = K.nachbarn(L)
    teilmengen = [[c for c in range(4) if m >> c & 1] for m in range(1, 16)]
    Z = G.alle_stabilen_zustaende(L)
    burning = G.ist_rekurrent(Z)
    for idx in range(256):
        z = Z[idx].ravel()
        verboten = any(all(z[c] < sum(1 for q in nb[c] if q in F) for c in F) for F in teilmengen)
        assert burning[idx] == (not verboten), idx


def test_transiente_beispiele():
    assert not G.ist_rekurrent(np.zeros((3, 3), dtype=np.int16))  # lauter Nullen
    z = np.full((3, 3), 3, dtype=np.int16)
    assert G.ist_rekurrent(z)
    z[0, 0] = z[0, 1] = 0  # zwei benachbarte Zellen ohne Körner: verboten
    assert not G.ist_rekurrent(z)


# ----------------------------------------------------------------------------- Mittleres Kippen
def test_mittlere_kippzahl_exakt_bruch_gegen_aufzaehlung_aller_rekurrenten_zustaende(definition):
    for L, erwartet in ((2, Fraction(1, 2)), (3, Fraction(59, 72))):
        Z, rek, _ = definition[L]
        R = Z[rek]
        gesamt = 0
        verlust = 0
        for v in range(L * L):
            a = R.copy()
            a[:, v // L, v % L] += 1
            vorher = int(a.sum())
            ende, odo, _ = K.stabilisiere(a)
            gesamt += int(odo.sum())
            verlust += vorher - int(ende.sum())
        paare = len(R) * L * L
        assert Fraction(gesamt, paare) == X.mittlere_kippzahl_bruch(L) == erwartet
        assert float(erwartet) == pytest.approx(X.mittlere_kippzahl(L), rel=1e-12)
        assert Fraction(verlust, paare) == 1  # im stationären Zustand geht im Mittel genau ein Korn je Zugabe in die Senke


def test_mittlere_kippzahl_aus_nicht_rekurrentem_zustand_stimmt_nicht():
    """Gegenprobe: aus einem Zustand mit lauter Nullen (nicht rekurrent) ist das Mittel über eine Zugabe nicht der stationäre Wert (hier 0, weil keine Lawine ausgelöst wird)."""
    z = np.zeros((9, 3, 3), dtype=np.int32)
    for v in range(9):
        z[v, v // 3, v % 3] = 4
    assert K.stabilisiere(z)[1].sum() / 9 != pytest.approx(float(X.mittlere_kippzahl(3)))


def test_mittlere_kippzahl_eigenwertformel_gegen_scipy():
    sp = pytest.importorskip("scipy.sparse")
    spla = pytest.importorskip("scipy.sparse.linalg")
    for L in (8, 16, 24):
        e = sp.eye(L, format="csr")
        pfad = sp.diags([np.ones(L - 1), np.ones(L - 1)], [-1, 1], format="csr")
        D = (4 * sp.eye(L * L, format="csr") - sp.kron(e, pfad) - sp.kron(pfad, e)).tocsc()
        g = spla.spsolve(D, np.ones(L * L))
        assert X.mittlere_kippzahl(L) == pytest.approx(float(g.mean()), rel=1e-9)


def test_konstante_und_naeherungsform():
    c = X.konstante_einheitsquadrat()
    assert c == pytest.approx(0.0351, abs=2e-4)
    reste = [abs(X.mittlere_kippzahl(L) / X.naeherung(L, c) - 1) for L in (8, 16, 32, 64)]
    assert all(a > b for a, b in zip(reste, reste[1:])) and reste[-1] < 1e-3


# ----------------------------------------------------------------------------- Gruppe
def test_identitaet_ist_neutral_fuer_alle_rekurrenten_zustaende_drei_mal_drei(definition):
    Z, rek, _ = definition[3]
    R = Z[rek]
    e = G.identitaet(3)
    assert e.tolist() == [[2, 1, 2], [1, 0, 1], [2, 1, 2]] == G.burning_zugabe(3).tolist()
    assert bool(G.ist_rekurrent(e))
    assert (K.stabilisiere(R + e.astype(np.int16))[0] == R).all()
    # jedes Element hat ein Inverses, also ist die Abbildung c -> c ⊕ d für festes d eine Bijektion der Klasse: Stichprobe
    d = R[12345]
    bild = K.stabilisiere(R + d)[0]
    assert len({tuple(x.ravel()) for x in bild}) == len(R)


def test_ordnung_jedes_elements_gegen_smith_normalform_zwei_mal_zwei():
    L = 2
    Z, rek, _ = G.rekurrent_nach_definition(L)
    R = Z[rek]
    e = G.identitaet(L)
    ordnungen = [G.ordnung_des_elements(c, e) for c in R]
    struktur = G.gruppenstruktur(L)
    assert struktur == (8, 24) and math.prod(struktur) == 192 == len(R)
    for k in (1, 2, 3, 4, 6, 8, 12, 24, 48):
        teilt = sum(1 for o in ordnungen if k % o == 0)
        assert teilt == G.anzahl_mit_ordnung_teilt(struktur, k), k
    assert max(ordnungen) == 24  # Exponent der Gruppe = größter Invariantenteiler


def test_smith_normalform_produkt_gleich_determinante_und_teilerkette():
    for L in range(2, 6):
        voll = G.invariantenteiler(G.laplace_matrix(L))
        assert math.prod(voll) == G.zahl_rekurrenter_zustaende(L)
        d = [x for x in voll if x != 1]
        assert all(d[i + 1] % d[i] == 0 for i in range(len(d) - 1))  # Invariantenteiler: jeder teilt den nächsten
    assert G.gruppenstruktur(3) == (4, 112, 224)


def test_abschluss_und_assoziativitaet_an_zufallszustaenden():
    from sdh_lauf import rekurrenter_zufallszustand
    from sdh_rng import SplitMix64

    rng = SplitMix64(9)
    L = 4
    for _ in range(20):
        a, b, c = (rekurrenter_zufallszustand(L, rng).astype(np.int16) for _ in range(3))
        assert bool(G.ist_rekurrent(a)) and bool(G.ist_rekurrent(G.addiere(a, b)))
        assert np.array_equal(G.addiere(G.addiere(a, b), c), G.addiere(a, G.addiere(b, c)))
        assert np.array_equal(G.addiere(a, b), G.addiere(b, a))


def test_burning_anteil_in_zufallsstichproben_stimmt_mit_der_determinante_ueberein():
    """Unabhängiger Rechenweg für den Anteil: Burning an Zufallszuständen gegen det(4I − A) / 4^(L²); vier Zufalls-Seeds, Abstand höchstens 3 Standardabweichungen
    (die eingefrorene Stichprobe der Tabelle liegt bei L = 4 und 6 bei etwa +2,5 Standardabweichungen: Zufall eines festen Zufalls-Seeds, kein Fehler)."""
    from sdh_rng import SplitMix64
    from sdh_zufall import block_ganz

    for L in (4, 5):
        exakt = G.zahl_rekurrenter_zustaende(L) / 4 ** (L * L)
        n = 100_000
        k = 0
        for seed in (101, 102, 103, 104):
            z = block_ganz(SplitMix64(seed * 1000 + L), n * L * L, 4).reshape(n, L, L).astype(np.int16)
            k += int(G.ist_rekurrent(z).sum())
        gesamt = 4 * n
        sd = math.sqrt(gesamt * exakt * (1 - exakt))
        assert abs(k - gesamt * exakt) <= 3 * sd, (L, k, gesamt * exakt)
