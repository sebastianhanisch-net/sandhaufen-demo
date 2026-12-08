"""Kern des Sandhaufens: Handbeispiele von Hand, kleine Einheiten gegen eine zweite Fassung und gegen die Aufzählung aller Kippwege (DEMO-PLAYBOOK §1b und §12).

Die Zweitfassungen stehen hier in tests/ (reine Python-Listen, keine Vektoroperationen) und benutzen nichts aus dem Kern."""

import numpy as np
import pytest

import sdh_kern as K
from sdh_rng import SplitMix64
from sdh_zufall import block_ganz


# ----------------------------------------------------------------------------- Zweitfassung in reinem Python
def nachbarn_naiv(L):
    return [[p * L + q for p, q in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)) if 0 <= p < L and 0 <= q < L] for i in range(L) for j in range(L)]


def stabilisiere_naiv(z, L):
    """Immer die erste instabile Zelle kippen (eine Kippung nach der anderen). Rückgabe: Zustand, Kippzahl je Zelle, verlorene Körner."""
    nb = nachbarn_naiv(L)
    z = list(z)
    odo = [0] * (L * L)
    verlust = 0
    while True:
        inst = [c for c in range(L * L) if z[c] >= 4]
        if not inst:
            return z, odo, verlust
        c = inst[0]
        z[c] -= 4
        odo[c] += 1
        for q in nb[c]:
            z[q] += 1
        verlust += 4 - len(nb[c])


def laplace_naiv(L):
    nb = nachbarn_naiv(L)
    M = [[0] * (L * L) for _ in range(L * L)]
    for c in range(L * L):
        M[c][c] = 4
        for q in nb[c]:
            M[c][q] -= 1
    return M


def alle_wege(z0, L):
    """Alle möglichen Kippfolgen (jede instabile Zelle darf als nächste kippen): Menge der Endpunkte (Zustand, Kippzahlen)."""
    nb = nachbarn_naiv(L)
    start = (tuple(z0), (0,) * (L * L))
    gesehen = {start}
    stapel = [start]
    ende = set()
    while stapel:
        z, odo = stapel.pop()
        inst = [c for c in range(L * L) if z[c] >= 4]
        if not inst:
            ende.add((z, odo))
            continue
        for c in inst:
            zz, oo = list(z), list(odo)
            zz[c] -= 4
            oo[c] += 1
            for q in nb[c]:
                zz[q] += 1
            nxt = (tuple(zz), tuple(oo))
            if nxt not in gesehen:
                gesehen.add(nxt)
                stapel.append(nxt)
    return ende, len(gesehen)


# ----------------------------------------------------------------------------- Handbeispiel A (von Hand)
def test_handbeispiel_a_drei_mal_drei_maximalzustand_plus_ein_korn_in_die_mitte():
    """Alle Zellen 3, ein Korn in die Mitte: die Mitte kippt in Runde 1 (4 Körner), dann alle vier Kantenzellen (je 4), dann die Ecken (je 4), dann die Mitte noch einmal.
    Von Hand: Mitte 2 Kippungen, jede andere Zelle 1: 10 Kippungen in 3 Runden; Körner: 28 vorher, 16 nachher, 12 verloren (4 Ecken je 2, 4 Randzellen je 1)."""
    z = np.full((3, 3), 3, dtype=np.int32)
    lw = K.lawine_von_zugabe(z, 1, 1)
    assert lw.kippungen == 10 and lw.runden == 3 and lw.verlust == 12
    assert lw.endzustand.tolist() == [[1, 3, 1], [3, 0, 3], [1, 3, 1]]
    assert lw.odometer.tolist() == [[1, 1, 1], [1, 2, 1], [1, 1, 1]]
    assert int(z.sum()) + 1 - lw.verlust == int(lw.endzustand.sum()) == 16
    assert len(lw.zustaende) == 4 and lw.zustaende[0].tolist() == [[3, 3, 3], [3, 4, 3], [3, 3, 3]]


def test_verlust_je_kippung_ecke_zwei_rand_eins_innen_null():
    assert K.verlust_je_kippung(3).tolist() == [[2, 1, 2], [1, 0, 1], [2, 1, 2]]
    assert K.verlust_je_kippung(1).tolist() == [[4]]
    assert K.verlust_je_kippung(2).tolist() == [[2, 2], [2, 2]]


def test_ein_mal_ein_gitter_gruppe_z4():
    """L = 1: eine Zelle, vier Kanten zur Senke; jede Zelle mit 4 Körnern verliert alle vier."""
    z, odo, runden = K.stabilisiere(np.array([[7]], dtype=np.int32))
    assert z.tolist() == [[3]] and odo.tolist() == [[1]] and runden == 1
    z, odo, _ = K.stabilisiere(np.array([[12]], dtype=np.int32))
    assert z.tolist() == [[0]] and odo.tolist() == [[3]]


def test_stabiler_zustand_bleibt_und_leeres_gitter():
    z = np.array([[0, 1, 2], [3, 0, 1], [2, 2, 3]], dtype=np.int32)
    ende, odo, runden = K.stabilisiere(z)
    assert np.array_equal(ende, z) and odo.sum() == 0 and runden == 0
    assert K.stabilisiere(np.zeros((4, 4), dtype=np.int32))[2] == 0


# ----------------------------------------------------------------------------- Zweitfassung und Erhaltung
@pytest.mark.parametrize("L", [2, 3, 5, 8])
def test_parallele_runden_gleich_einzelnem_kippen_endzustand_kippzahl_und_verlust(L):
    rng = SplitMix64(100 + L)
    for _ in range(60):
        z = block_ganz(rng, L * L, 12).reshape(L, L).astype(np.int32)  # Werte 0 bis 11: auch Zellen, die in einer Runde mehrfach kippen
        ende, odo, _ = K.stabilisiere(z)
        z2, odo2, verlust2 = stabilisiere_naiv(z.ravel().tolist(), L)
        assert ende.ravel().tolist() == z2 and odo.ravel().tolist() == odo2
        assert K.verlorene_koerner(odo) == verlust2
        assert int(z.sum()) - verlust2 == int(ende.sum())  # Körnererhaltung
        assert ende.max() <= 3  # stabil


@pytest.mark.parametrize("L", [3, 6])
def test_kippgleichung_delta_mal_odometer_gleich_zugabe_minus_aenderung(L):
    M = np.array(laplace_naiv(L))
    rng = SplitMix64(7)
    for _ in range(40):
        z = block_ganz(rng, L * L, 4).reshape(L, L).astype(np.int32)
        z[1, 1] += 1
        z[L - 1, 0] += 3
        ende, odo, _ = K.stabilisiere(z)
        zugabe_minus_aenderung = (z - ende).ravel()  # Zustand vorher (mit Zugabe) minus nachher
        assert (M @ odo.ravel()).tolist() == zugabe_minus_aenderung.tolist()


def test_stapel_gleich_einzeln():
    L = 4
    rng = SplitMix64(11)
    stapel = block_ganz(rng, 30 * L * L, 9).reshape(30, L, L).astype(np.int32)
    ende, odo, runden = K.stabilisiere(stapel)
    for k in range(30):
        e1, o1, r1 = K.stabilisiere(stapel[k])
        assert np.array_equal(ende[k], e1) and np.array_equal(odo[k], o1) and r1 <= runden


# ----------------------------------------------------------------------------- abelsche Eigenschaft: alle Kippwege
def test_alle_kippfolgen_enden_im_selben_zustand_mit_denselben_kippzahlen():
    """Zwei Körner in gegenüberliegende Ecken von 3 x 3 (beide instabil): ALLE möglichen Kippfolgen aufgezählt, ein einziger Endpunkt (Zustand und Kippzahlen)."""
    z0 = [3] * 9
    z0[0] += 1
    z0[8] += 1
    ende, n = alle_wege(z0, 3)
    assert len(ende) == 1 and n > 20
    (zustand, odo), = ende
    ref, odo_ref, _ = K.stabilisiere(np.array(z0, dtype=np.int32).reshape(3, 3))
    assert list(zustand) == ref.ravel().tolist() and list(odo) == odo_ref.ravel().tolist()


def test_zwei_mal_zwei_alle_256_zustaende_zwei_koerner_in_beiden_reihenfolgen_gleich():
    for code in range(256):
        z = np.array([(code >> (2 * c)) & 3 for c in range(4)], dtype=np.int32).reshape(2, 2)
        for p in range(4):
            for q in range(4):
                a = z.copy()
                a[p // 2, p % 2] += 1
                a = K.stabilisiere(a)[0]
                a[q // 2, q % 2] += 1
                a = K.stabilisiere(a)[0]
                b = z.copy()
                b[q // 2, q % 2] += 1
                b = K.stabilisiere(b)[0]
                b[p // 2, p % 2] += 1
                b = K.stabilisiere(b)[0]
                assert np.array_equal(a, b), (code, p, q)


def test_serielle_reihenfolgen_erste_letzte_zufall_gleicher_endzustand_standardregel():
    L = 5
    rng = SplitMix64(31)
    for _ in range(60):
        z = block_ganz(rng, L * L, 4).reshape(L, L).astype(np.int32)
        z[2, 2] += 1
        z[0, 4] += 1
        ref = K.stabilisiere(z)
        for wahl in ("erste", "letzte", "zufall", "zufall"):
            e, odo = K.stabilisiere_seriell(z, wahl, rng=rng)
            assert np.array_equal(e, ref[0]) and np.array_equal(odo, ref[1]), wahl


def test_gegenregel_aendert_den_endzustand_mindestens_einmal_zweig_test():
    """Die Gegenregel (Korn an instabilen Nachbarn geht verloren) muss auf mindestens einem Fall von der Standardregel abweichen, sonst prüft Experiment 2 nichts."""
    verschieden = 0
    for code in range(512):
        z = np.array([2 + ((code >> c) & 1) for c in range(9)], dtype=np.int32).reshape(3, 3)
        z[1, 1] += 1
        a = K.stabilisiere_seriell(z, "erste", gegenregel=True)[0]
        b = K.stabilisiere_seriell(z, "letzte", gegenregel=True)[0]
        verschieden += int(not np.array_equal(a, b))
    assert verschieden > 0


def test_unbekannte_wahl_ist_ein_fehler():
    with pytest.raises(ValueError):
        K.stabilisiere_seriell(np.full((2, 2), 4, dtype=np.int32), "mitte")


# ----------------------------------------------------------------------------- Fenster-Fassung und Sammelzugabe
@pytest.mark.parametrize("L", [3, 7, 15])
def test_fenster_fassung_gleich_ganzes_gitter(L):
    rng = SplitMix64(500 + L)
    for _ in range(80):
        z = block_ganz(rng, L * L, 4).reshape(L, L).astype(np.int32)
        i, j = int(rng.below(L)), int(rng.below(L))
        P = K.mit_polster(z)
        Q = P.copy()
        s, runden = K.zugabe(P, i + 1, j + 1)
        Q[i + 1, j + 1] += 1
        s2, runden2 = K.stabilisiere_polster(Q)
        assert (s, runden) == (s2, runden2)
        assert np.array_equal(K.innen(P), K.innen(Q)) and K.senke(P) == K.senke(Q)
        lw = K.lawine_von_zugabe(z, i, j)
        assert lw.kippungen == s and np.array_equal(lw.endzustand, K.innen(P))


def test_zugabe_ohne_lawine():
    P = K.mit_polster(np.zeros((4, 4), dtype=np.int32))
    assert K.zugabe(P, 2, 2) == (0, 0) and P[2, 2] == 1


def test_sammelzugabe_gleich_einzelzugabe_in_zufaelliger_reihenfolge():
    """Nach der abelschen Eigenschaft: viele Körner auf einmal stabilisieren = dieselben Körner einzeln in beliebiger Reihenfolge (Zustand und Gesamtkippzahl)."""
    rng = SplitMix64(77)
    for L in (3, 6, 9):
        for _ in range(25):
            z = block_ganz(rng, L * L, 4).reshape(L, L).astype(np.int32)
            zugaben = block_ganz(rng, L * L, 3).reshape(L, L).astype(np.int32)
            voll = K.mit_polster(z)
            voll[1:-1, 1:-1] += zugaben
            gesamt, _ = K.stabilisiere_polster(voll)
            einzeln = K.mit_polster(z)
            zellen = [(i, j) for i in range(L) for j in range(L) for _ in range(int(zugaben[i, j]))]
            for k in range(len(zellen) - 1, 0, -1):  # gemischt mit SplitMix64
                m = rng.below(k + 1)
                zellen[k], zellen[m] = zellen[m], zellen[k]
            summe = 0
            for i, j in zellen:
                summe += K.zugabe(einzeln, i + 1, j + 1)[0]
            assert np.array_equal(K.innen(voll), K.innen(einzeln)) and gesamt == summe


def test_verlauf_enthaelt_alle_runden_und_endet_stabil():
    z = np.full((4, 4), 3, dtype=np.int32)
    z[1, 2] += 1
    zustaende, odo, verlust = K.stabilisiere_verlauf(z)
    assert zustaende[0].tolist() == z.tolist() and zustaende[-1].max() <= 3
    assert all(x.sum() >= y.sum() for x, y in zip(zustaende, zustaende[1:]))  # nichts kommt hinzu
    assert int(z.sum()) - verlust == int(zustaende[-1].sum())


# ----------------------------------------------------------------------------- Torus
def torus_naiv(z, kippungen_max):
    """Zweite Fassung: Kippen eine Zelle nach der anderen auf dem 4 x 4-Torus; gibt (Zahl der Kippungen, stabil) zurück."""
    n = 4
    zl = [int(v) for v in np.asarray(z).ravel()]
    nb = [[((i + 1) % n) * n + j, ((i - 1) % n) * n + j, i * n + (j + 1) % n, i * n + (j - 1) % n] for i in range(n) for j in range(n)]
    k = 0
    while any(v >= 4 for v in zl) and k < kippungen_max:
        c = next(i for i in range(16) if zl[i] >= 4)
        zl[c] -= 4
        for q in nb[c]:
            zl[q] += 1
        k += 1
    return k, not any(v >= 4 for v in zl), sum(zl)


def test_torus_maximalzustand_plus_ein_korn_endet_nie():
    z = np.full((4, 4), 3, dtype=np.int32)
    z[0, 0] += 1
    lauf = K.torus_lauf(z)
    assert not lauf.endet and lauf.periode >= 1
    k, stabil, summe = torus_naiv(z, 20000)  # zweiter Weg: nach 20 000 einzelnen Kippungen noch instabil, Körnerzahl unverändert
    assert k == 20000 and not stabil and summe == 49


def test_torus_unter_32_koernern_endet_in_allen_gepruefen_faellen():
    rng = SplitMix64(41)
    n = 0
    while n < 150:
        z = block_ganz(rng, 16, 4).reshape(4, 4).astype(np.int32)
        v = int(rng.below(16))
        z[v // 4, v % 4] += 1
        if z[v // 4, v % 4] < 4 or z.sum() >= 32:
            continue
        n += 1
        lauf = K.torus_lauf(z)
        k, stabil, summe = torus_naiv(z, 100000)
        assert lauf.endet and stabil and summe == int(z.sum())  # keine Körner gehen verloren
        assert lauf.kippungen == k  # Zahl der Kippungen hängt auch hier nicht von der Reihenfolge ab


def test_torus_schubfach_mehr_als_48_koerner_enden_nie():
    rng = SplitMix64(42)
    for _ in range(30):
        z = np.zeros(16, dtype=np.int32)
        for c in block_ganz(rng, 49, 16):
            z[int(c)] += 1
        assert not K.torus_lauf(z.reshape(4, 4)).endet


def test_torus_stabiler_zustand_und_keine_loesung_ohne_instabilitaet():
    z = np.array([[0, 1, 2, 3]] * 4, dtype=np.int32)
    lauf = K.torus_lauf(z)
    assert lauf.endet and lauf.runden == 0 and lauf.kippungen == 0
