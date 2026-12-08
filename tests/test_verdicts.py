"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jeder Zweig, jede Schwelle der Art und jede genannte Zahl steht hier.

Ein Verdikt ist eine reine Funktion `verdict_*(...) -> (Art, Text)` und bekommt Werte, nicht Seeds. Dazu je Experiment eine Reihe über alle Reglerstellungen,
die prüft, dass die Art zur Rechnung passt (ein Verdikt „kein Effekt“ nur, wo wirklich nichts kippt)."""

import itertools

import numpy as np
import pytest

import sdh_constants as C
import sdh_evaluation as ev
from sdh_evaluation import E1, E2, E3, E4, E5, E6


# ----------------------------------------------------------------------------- Formate
def test_zahlenformate():
    assert ev.de(1.5, 1) == "1,5" and ev.de(-1.31, 2) == "-1,31"
    assert ev.de(2.125, 3) == "2,125"
    assert ev.ganz(1234567) == "1 234 567" and ev.ganz(999) == "999"
    assert ev.gross(10 ** 11) == "100 000 000 000"
    assert ev.gross(10 ** 12) == "1,000e+12"
    assert ev.prozent(0.004, 2) == "0,40 %"


# ----------------------------------------------------------------------------- E1
def _e1(**kw):
    basis = dict(rand="offen", L=3, start_text="Maximalzustand", stelle_text="Mitte", hinweis="", wert_vorher=3, koerner_gesamt=28, zustaende=(), odometer=None,
                 kippungen=10, runden=3, verlust=12, endet=True, periode=0)
    basis.update(kw)
    return E1(**basis)


def test_e1_offener_rand_mit_lawine_nennt_kippungen_runden_verlust():
    art, text = ev.verdict_e1(_e1())
    assert art == "success"
    assert "**10 Kippungen in 3 Runden, 12 Körner gingen in die Senke.**" in text and "Mitte" in text


def test_e1_offener_rand_ohne_lawine_ist_kein_effekt():
    art, text = ev.verdict_e1(_e1(kippungen=0, runden=0, verlust=0, wert_vorher=1))
    assert art == "info" and "vorher 1 Körner, danach 2" in text and "Kein Effekt" in text


def test_e1_torus_mit_mehr_als_48_koernern_endet_nie_schubfach():
    art, text = ev.verdict_e1(_e1(rand="torus", L=4, koerner_gesamt=49, runden=5, periode=2, endet=False))
    assert art == "warning" and "49 Körner passen nicht stabil" in text and "höchstens 3 je Zelle, also 48" in text and "Periode 2" in text


def test_e1_torus_genau_48_koerner_ist_noch_kein_schubfach():
    art, text = ev.verdict_e1(_e1(rand="torus", L=4, koerner_gesamt=48, runden=5, periode=2, endet=False))
    assert art == "warning" and "passen nicht stabil" not in text and "obwohl nur 48 Körner" in text


def test_e1_torus_endet_oder_keine_lawine():
    art, text = ev.verdict_e1(_e1(rand="torus", L=4, koerner_gesamt=20, runden=7, kippungen=9, endet=True))
    assert art == "success" and "**7 Runden mit 9 Kippungen**" in text and "keine Körner gehen verloren" in text
    art, text = ev.verdict_e1(_e1(rand="torus", L=4, koerner_gesamt=20, runden=0, kippungen=0, endet=True, wert_vorher=0))
    assert art == "info" and "nichts kippt" in text


@pytest.mark.parametrize("rand,start,stelle", list(itertools.product(("offen", "torus"), ("max", "zufall", "rekurrent"), ("mitte", "ecke", "rand"))))
def test_e1_art_passt_zur_rechnung_bei_jeder_reglerstellung(rand, start, stelle):
    for L in (3, 12) if rand == "offen" else (4,):
        e = ev.rechne_e1(ev.Settings(e1_L=L, e1_start=start, e1_stelle=stelle, e1_rand=rand, seed=5))
        art, _ = ev.verdict_e1(e)
        if e.kippungen == 0:
            assert art == "info"
        elif rand == "offen" or e.endet and e.koerner_gesamt <= C.TORUS_MAX_STABIL:
            assert art == "success"
        else:
            assert art == "warning"
        assert (e.kippungen == 0) == (e.wert_vorher < 3)  # ab Start stabil: ein Korn löst genau dann etwas aus, wenn die Zelle vorher 3 Körner hatte


# ----------------------------------------------------------------------------- E2
TAB_R = {"werte_2_3_drei_mal_drei": {"faelle": 4608, "standard_abweichend": 0, "gegenregel_abweichend": 929}}


def _e2(**kw):
    basis = dict(L=3, regel="standard", n_reihenfolgen=22, abweichend=0, endzustaende=1, kippzahlen_gleich=True, stichprobe_faelle=100, stichprobe_abweichend=0,
                 anfang=np.zeros((3, 3), dtype=int), stelle=(1, 1), koerner=20)
    basis.update(kw)
    return E2(**basis)


def test_e2_standardregel_kein_effekt():
    art, text = ev.verdict_e2(_e2(), TAB_R)
    assert art == "success" and "**0 von 21 Reihenfolgen**" in text and "Eingefroren (3 × 3, 4 608 Fälle, 22 Reihenfolgen): 0 Fälle" in text
    assert "in allen Reihenfolgen gleich" in text and "Kein Effekt der Reihenfolge" in text


def test_e2_standardregel_mit_abweichung_waere_ein_fehler():
    art, text = ev.verdict_e2(_e2(abweichend=1, endzustaende=2), TAB_R)
    assert art == "error" and "widerspricht dem Satz von Dhar" in text
    assert ev.verdict_e2(_e2(stichprobe_abweichend=1), TAB_R)[0] == "error"
    assert "NICHT gleich" in ev.verdict_e2(_e2(kippzahlen_gleich=False), TAB_R)[1]


def test_e2_gegenregel_mit_abweichung_ist_eine_warnung_mit_den_gefrorenen_zahlen():
    art, text = ev.verdict_e2(_e2(regel="gegen", abweichend=7, endzustaende=3, stichprobe_abweichend=12, n_reihenfolgen=200), TAB_R)
    assert art == "warning" and "7 von 199 Reihenfolgen" in text and "3 verschiedene Endzustände" in text and "12 Fälle" in text and "**929 von 4 608 Fällen**" in text


def test_e2_gegenregel_ohne_abweichung_ist_kein_effekt_und_sagt_warum():
    art, text = ev.verdict_e2(_e2(regel="gegen"), TAB_R)
    assert art == "info" and "keinen Effekt" in text and "schon instabile Zelle" in text


def test_e2_preset_gegenregel_weicht_wirklich_ab_und_standard_nie():
    """Die Presets zeigen, was ihr Name sagt: Gegenregel bricht die Reihenfolge, Standardregel nie (Zweig-Test am Preset-Seed)."""
    for name, preset in C.PRESETS.items():
        if "e2_regel" not in preset:
            continue
        e = ev.rechne_e2(ev.Settings(e2_L=preset["e2_L"], e2_regel=preset["e2_regel"], e2_n=preset["e2_n"]))
        if preset["e2_regel"] == "gegen":
            assert e.abweichend > 0 or e.stichprobe_abweichend > 0, name
            assert ev.verdict_e2(e, TAB_R)[0] == "warning"
        else:
            assert e.abweichend == 0 and e.stichprobe_abweichend == 0 and e.kippzahlen_gleich, name
            assert ev.verdict_e2(e, TAB_R)[0] == "success"


# ----------------------------------------------------------------------------- E3
def test_e3_alle_zustaende_und_stichprobe():
    e = E3(L=3, stabil=262144, rekurrent=100352, spannbaeume=100352, methode="alle Zustände", geprueft=262144, burning_rekurrent=100352)
    art, text = ev.verdict_e3(e)
    assert art == "success" and "**100 352 von 262 144**" in text and "38,3 %" in text and "Burning über alle 262 144 Zustände: 100 352 rekurrent" in text
    assert "61,7 %" in text and "nicht** rekurrent" in text
    art, text = ev.verdict_e3(E3(3, 262144, 100352, 100352, "alle Zustände", 262144, 100000))
    assert art == "error"
    e6 = E3(L=6, stabil=4 ** 36, rekurrent=3_000_000_000, spannbaeume=3_000_000_000, methode="Stichprobe", geprueft=200000, burning_rekurrent=0)
    art, text = ev.verdict_e3(e6)
    assert art == "success" and "Burning an 200 000 Zufallszuständen: 0 rekurrent (0,00 %" in text  # Stichprobe: kein Fehler bei Abweichung, es ist eine Schätzung


@pytest.mark.parametrize("L", range(2, 7))
def test_e3_jede_reglerstellung_rechnet_und_stimmt(L):
    e = ev.rechne_e3(ev.Settings(e3_L=L))
    assert e.rekurrent == e.spannbaeume
    art, text = ev.verdict_e3(e)
    assert art == "success"
    if L <= 3:
        assert e.burning_rekurrent == e.rekurrent and e.geprueft == 4 ** (L * L)
    else:
        assert e.methode == "Stichprobe" and e.geprueft == C.E3_STICHPROBE


# ----------------------------------------------------------------------------- E4
def test_e4_erfolg_mit_struktur_und_ohne():
    e = E4(L=3, identitaet=np.zeros((3, 3)), identitaet_rekurrent=True, proben=200, proben_ok=200, summe_ok=True, struktur=(4, 112, 224), ordnung=100352)
    art, text = ev.verdict_e4(e)
    assert art == "success" and "**e ⊕ c = c in 200 von 200 Fällen**" in text and "Z4 × Z112 × Z224" in text and "100 352 Elemente" in text
    art, text = ev.verdict_e4(E4(16, np.zeros((16, 16)), True, 200, 200, True, None, 10 ** 100))
    assert art == "success" and "nur bis L = 6 berechnet" in text and "1,000e+100 Elemente" in text


@pytest.mark.parametrize("kw", [dict(proben_ok=199), dict(identitaet_rekurrent=False), dict(summe_ok=False)])
def test_e4_jede_abweichung_ist_ein_fehler(kw):
    basis = dict(L=3, identitaet=np.zeros((3, 3)), identitaet_rekurrent=True, proben=200, proben_ok=200, summe_ok=True, struktur=(4, 112, 224), ordnung=100352)
    basis.update(kw)
    assert ev.verdict_e4(E4(**basis))[0] == "error"


@pytest.mark.parametrize("L", (2, 3, 6, 7, 16))
def test_e4_bei_jeder_gittergroesse_gilt_die_probe(L):
    e = ev.rechne_e4(ev.Settings(e4_L=L))
    assert e.proben_ok == e.proben and e.identitaet_rekurrent and e.summe_ok
    assert (e.struktur is not None) == (L <= C.E4_STRUKTUR_BIS)
    assert ev.verdict_e4(e)[0] == "success"


# ----------------------------------------------------------------------------- E5
def _e5(**kw):
    basis = dict(L=64, quelle="eingefroren", quelle_text="L = 64, eingefroren", koerner=100000, lawinen=43826, bins_mitten=(), bins_dichte=(), bins_zahl=(), verfahren="ml",
                 lo=10, hi=10000, n=27874, ok=True, a=1.192, D=0.0615, d95=0.0054, p=1 / 1001, B=1000, steigung=-1.31, zufalls_seed=7064, lauf_nr=1)
    basis.update(kw)
    return E5(**basis)


def test_e5_verworfen_nennt_p_fenster_n_und_annahme():
    art, text = ev.verdict_e5(_e5())
    assert art == "warning" and "**verworfen**" in text and "a = 1,192" in text and "D = 0,0615" in text and "p ≤ 0,001" in text
    assert "s = 10 bis 10 000" in text and "n = 27 874" in text and "unabhängige Lawinen" in text and "Zufalls-Seed 7064 (Lauf 1)" in text
    assert "kein Beleg" not in text


def test_e5_schwelle_p_005_ist_exklusiv():
    assert ev.verdict_e5(_e5(p=0.0499))[0] == "warning"
    art, text = ev.verdict_e5(_e5(p=0.05))
    assert art == "info" and "**nicht verworfen**" in text and "kein Beleg für ein Potenzgesetz und nicht für einen festen Exponenten" in text


def test_e5_nicht_verworfen_nennt_p_als_zahl():
    art, text = ev.verdict_e5(_e5(p=0.3986, a=1.098, D=0.0065))
    assert art == "info" and "p = 0,40" in text and "a = 1,098" in text


def test_e5_zu_wenige_lawinen_und_live_herkunft():
    art, text = ev.verdict_e5(_e5(ok=False, n=12, quelle="live", lauf_nr=0, zufalls_seed=2026))
    assert art == "info" and "nur 12 Lawinen" in text and "(live)" in text


def test_e5_binning_ist_eine_angabe_kein_test():
    art, text = ev.verdict_e5(_e5(verfahren="binning"))
    assert art == "info" and "**-1,31**" in text and "kein Test" in text
    assert "weniger als 3 Bins" in ev.verdict_e5(_e5(verfahren="binning", steigung=None))[1]


def test_e5_p_text_kleinstes_p_wird_als_schranke_genannt():
    assert ev.p_text(1 / 1001, 1000) == "p ≤ 0,001" and ev.p_text(1 / 201, 200) == "p ≤ 0,005"
    assert ev.p_text(0.0216, 1000) == "p = 0,022" and ev.p_text(0.002, 1000) == "p = 0,002" and ev.p_text(2 / 1001, 1000) == "p = 0,002" and ev.p_text(0.4, 1000) == "p = 0,40"


def test_e5_zusammenfassung_nennt_fuer_jedes_l_die_zahl_der_verworfenen_laeufe():
    def lauf(p, D, a):
        return {"fenster": {"10-10000": {"p": p, "D": D}, "10-1000": {"a": a}}}

    tab = {"lawinen": {str(L): {str(k): lauf(1 / 1001 if (L == 64 or k < 3) else 0.4, 0.01 * k, 1.0 + 0.1 * k) for k in (1, 2, 3)} for L in (64, 128, 256)}}
    art, text = ev.zusammenfassung_e5(tab)
    assert art == "info" and "L = 64: in 3 von 3 Läufen verworfen (D 0,0100 bis 0,0300; Bootstrap-p 0,001 bis 0,001)" in text
    assert "L = 128: in 2 von 3 Läufen verworfen (D 0,0100 bis 0,0300; Bootstrap-p 0,001 bis 0,400)" in text
    assert "L = 128: in 2 von 3 Läufen verworfen" in text and "Mittel über die drei Läufe" in text and "1,200 (L = 64, Spanne 1,100 bis 1,300)" in text


# ----------------------------------------------------------------------------- E6
def _e6(**kw):
    basis = dict(L=64, start="gleich", spuren={}, schritt_koerner=0.25, endwerte={"null": 2.1, "gleich": 2.11, "drei": 2.12}, bild=np.zeros((2, 2)), exakt=153.04, gemessen=152.79,
                 se=0.26, n_koerner=10000)
    basis.update(kw)
    return E6(**basis)


ZM = {32: 2.08, 64: 2.10, 128: 2.11, 256: 2.115}


def test_e6_nennt_endwerte_zeitmittel_und_mittel():
    art, text = ev.verdict_e6(_e6(), ZM)
    assert art == "info" and "2,100; 2,110; 2,120" in text and "steigt sie mit L" in text and "2,080; 2,100; 2,110; 2,115 für L = 32, 64, 128, 256" in text
    assert "exakt 153,04, gemessen 152,79 ± 0,26" in text and "vereinbar innerhalb von 3 Standardfehlern" in text and "NICHT" not in text


def test_e6_dreifacher_standardfehler_ist_noch_vereinbar_und_darueber_nicht():
    assert "NICHT" not in ev.verdict_e6(_e6(exakt=153.0, se=0.25, gemessen=153.75), ZM)[1]  # genau 3 Standardfehler: inklusive
    assert "NICHT vereinbar" in ev.verdict_e6(_e6(exakt=153.0, se=0.25, gemessen=153.76), ZM)[1]
    assert "NICHT" not in ev.verdict_e6(_e6(exakt=153.0, se=0.25, gemessen=152.25), ZM)[1]  # nach unten ebenso
    assert "NICHT vereinbar" in ev.verdict_e6(_e6(se=0.0), ZM)[1]


def test_e6_zeitmittel_ohne_anstieg_wird_nicht_als_anstieg_beschrieben():
    assert "steigt sie nicht in jedem Schritt mit L" in ev.verdict_e6(_e6(), {32: 2.1, 64: 2.1, 128: 2.11, 256: 2.115})[1]
