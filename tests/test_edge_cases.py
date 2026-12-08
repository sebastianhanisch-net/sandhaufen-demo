"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12): kleinste Gitter, nichts zu tun, Grenzen inklusive, Erhaltung der Körner."""

import numpy as np
import pytest

import sdh_constants as C
import sdh_evaluation as ev
import sdh_fit as F
import sdh_gruppe as G
import sdh_kern as K
import sdh_lauf as Lf
from sdh_rng import SplitMix64
from sdh_zufall import block_poisson


def test_ein_mal_ein_gitter_ist_z4():
    """L = 1: eine Zelle, alle vier Kanten zur Senke. Zustände 0 bis 3 sind alle rekurrent, die Gruppe ist Z4, das neutrale Element ist 0."""
    assert G.zahl_rekurrenter_zustaende(1) == 4 and G.gruppenstruktur(1) == (4,)
    assert G.ist_rekurrent(np.array([[[0]], [[1]], [[2]], [[3]]])).tolist() == [True] * 4
    assert G.identitaet(1).tolist() == [[0]] and G.burning_zugabe(1).tolist() == [[4]]
    ende, odo, runden = K.stabilisiere(np.array([[4]]))
    assert ende.tolist() == [[0]] and odo.tolist() == [[1]] and runden == 1 and K.verlorene_koerner(odo) == 4


def test_zwei_mal_zwei_jede_zelle_ist_eine_ecke_mit_zwei_koernern_verlust():
    z = np.zeros((2, 2), dtype=np.int32)
    z[0, 0] = 4
    ende, odo, _ = K.stabilisiere(z)
    assert ende.tolist() == [[0, 1], [1, 0]] and odo.sum() == 1 and K.verlorene_koerner(odo) == 2


def test_stabiler_zustand_loest_nichts_aus():
    z = np.array([[3, 0, 2], [1, 3, 3], [0, 0, 1]], dtype=np.int32)
    ende, odo, runden = K.stabilisiere(z)
    assert np.array_equal(ende, z) and odo.sum() == 0 and runden == 0
    lw = K.lawine_von_zugabe(z, 2, 0)  # Zelle (2,0) hatte 0 Körner: danach 1, nichts kippt
    assert lw.kippungen == 0 and lw.runden == 0 and lw.verlust == 0 and len(lw.zustaende) == 1


def test_leerer_stapel_und_grenze_vier_koerner():
    ende, odo, runden = K.stabilisiere(np.zeros((0, 3, 3), dtype=np.int32))
    assert ende.shape == (0, 3, 3) and runden == 0
    z = np.full((3, 3), 3, dtype=np.int32)
    assert K.stabilisiere(z)[1].sum() == 0  # genau 3 Körner: stabil, die Schwelle 4 ist inklusive für „kippt“
    z[1, 1] = 4
    assert K.stabilisiere(z)[1].sum() > 0


@pytest.mark.parametrize("L,i,j,k", [(3, 0, 0, 1000), (5, 2, 2, 777), (4, 3, 0, 64)])
def test_hoher_haufen_auf_einer_zelle_erhaelt_koernerzahl(L, i, j, k):
    """Körner vorher = Körner nachher + Verlust in die Senke, und der Endzustand ist stabil."""
    z = np.zeros((L, L), dtype=np.int32)
    z[i, j] = k
    ende, odo, _ = K.stabilisiere(z)
    assert int(ende.max()) <= 3 and int(ende.min()) >= 0
    assert k == int(ende.sum()) + K.verlorene_koerner(odo)


def test_torus_ohne_koerner_und_mit_lauter_dreien_endet_sofort():
    for z in (np.zeros((4, 4), dtype=np.int32), np.full((4, 4), 3, dtype=np.int32)):
        lauf = K.torus_lauf(z)
        assert lauf.endet and lauf.runden == 0 and lauf.kippungen == 0


def test_sammelzugabe_mit_rate_null_legt_nichts():
    assert block_poisson(SplitMix64(1), 5, 0.0).tolist() == [0] * 5
    P = K.mit_polster(np.full((3, 3), 3, dtype=np.int32))
    assert Lf.sammelzugabe(P, 0.0, SplitMix64(1)) == (0, 0) and int(K.innen(P).sum()) == 27


def test_zwei_reihenfolgen_ist_die_untere_grenze_von_experiment_2():
    e = ev.rechne_e2(ev.Settings(e2_n=C.E2_N_MIN))
    assert e.n_reihenfolgen == 2 and e.abweichend == 0 and e.endzustaende == 1
    assert ev.verdict_e2(e, {"werte_2_3_drei_mal_drei": {"faelle": 4608, "standard_abweichend": 0, "gegenregel_abweichend": 929}})[1].count("von 1 Reihenfolgen") == 1


def test_ein_korn_live_lauf_hat_eine_groesse_und_keine_division_durch_null():
    lauf = Lf.stationaerer_lauf(8, 1, seed=3)
    assert len(lauf.groessen) == 1 and lauf.groessen[0] >= 0
    assert Lf.lauf_zusammenfassung(lauf)["koerner"] == 1


def test_fenster_mit_zu_wenigen_lawinen_im_live_lauf_wird_nicht_angepasst():
    e = ev.rechne_e5(ev.Settings(e5_quelle="live32", e5_koerner=C.E5_KOERNER_MIN, e5_fenster="1000-10000"))
    assert not e.ok and e.n < 30 and ev.verdict_e5(e)[0] == "info" and "zu wenige für die Anpassung" in ev.verdict_e5(e)[1]


def test_live_koernerzahl_wird_auf_das_rechenbudget_begrenzt():
    e = ev.rechne_e5(ev.Settings(e5_quelle="live64", e5_koerner=C.E5_KOERNER_MAX, e5_fenster="10-100", e5_verfahren="binning"))
    assert e.koerner == C.E5_LIVE_MAX["live64"] < C.E5_KOERNER_MAX


def test_anpassung_im_einpunktfenster_und_leere_haeufigkeiten():
    assert F.haeufigkeiten([], 10, 20).tolist() == [0.0] * 11
    assert F.pmf(1.0, 7, 7).tolist() == [1.0]


def test_torus_l_ist_vier_und_schubfachschranke_ist_48():
    assert C.TORUS_L == 4 and C.TORUS_MAX_STABIL == 48 and C.TORUS_KANTEN == 32
