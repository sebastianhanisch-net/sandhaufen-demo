"""Jede Zahl der README und der App wird hier nachgerechnet (DEMO-PLAYBOOK §4, ORACLE-PLAYBOOK).

Drei Wege:
* Was unter etwa 10 s rechnet, wird neu gerechnet und mit `sdh_tabellen.json` verglichen (exakte Zahlen genau, Gleitkomma mit enger Toleranz).
* Die langen Läufe (Dichte, Lawinen) stehen nur eingefroren in der Datei; `tools/sdh_make_tables.py --check --voll` rechnet sie neu und vergleicht (rund 25 Minuten,
  nicht Teil der Suite). Hier hängt an ihnen nur, was sich ohne Neurechnung prüfen lässt: Folgerichtigkeit der Datei (Mittel gegen exakten Wert, p gegen D) und der
  „Kontroll“-Teil, der die ganze Rechenkette an kurzen Läufen mit festen Zufalls-Seeds nachrechnet (ganzzahlig, plattformunabhängig).
* Jede Zeile der README-Tabelle „Befunde“ wird aus der Datei gebildet und muss wörtlich in der README stehen. Plattformabhängiges (Laufzeiten) steht nirgends als Schwelle.
Zufall: SplitMix64, nie numpy-Zufallsgeneratoren."""

import math
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import sdh_constants as C  # noqa: E402
import sdh_evaluation as ev  # noqa: E402
import sdh_exakt as X  # noqa: E402
import sdh_gruppe as G  # noqa: E402
import sdh_make_tables as M  # noqa: E402
import sdh_tabellen as T  # noqa: E402

README = (ROOT / "README.md").read_text(encoding="utf-8")
TAB = T.tabellen()


# ----------------------------------------------------------------------------- Neurechnung der schnellen Teile gegen die Datei
@pytest.mark.parametrize("teil", ["exakt", "torus", "reihenfolge", "kontrolle"])
def test_schnelle_teile_stimmen_mit_der_datei_ueberein(teil):
    neu = M.TEILE[teil]()
    assert M.vergleiche(TAB[teil], neu, teil) == []


def test_rekurrent_teil_stimmt_mit_der_datei_ueberein():
    neu = M.teil_rekurrent(schnell_pruefen=True)
    alt = dict(TAB["rekurrent"])
    alt["spannbaeume_aufgezaehlt"] = {k: v for k, v in alt["spannbaeume_aufgezaehlt"].items() if k in neu["spannbaeume_aufgezaehlt"]}
    assert M.vergleiche(alt, neu, "rekurrent") == []
    assert TAB["rekurrent"]["spannbaeume_aufgezaehlt"]["4"] == G.spannbaumzahl_gitter(4) == 100352  # die lange Aufzählung steht nur in der Datei; Kirchhoff bestätigt sie


def test_gruppe_teil_folgerichtig_und_struktur_neu_gerechnet():
    g = TAB["gruppe"]
    assert {L: tuple(v) for L, v in g["struktur"].items()} == {str(L): G.gruppenstruktur(L) for L in range(2, 7)}
    s3 = tuple(g["struktur"]["3"])
    assert math.prod(s3) == g["elemente"] == G.zahl_rekurrenter_zustaende(3)
    for k, v in g["ordnung_teilt_k"].items():
        assert v["aufgezaehlt"] == v["formel"] == G.anzahl_mit_ordnung_teilt(s3, int(k))
    ordn = {int(k): v for k, v in g["ordnungen_3"].items()}
    assert sum(ordn.values()) == g["elemente"]
    assert max(ordn) == 224 and g["identitaet_3"] == G.identitaet(3).tolist() and g["identitaet_neutral"] == g["elemente"]
    for k, v in g["ordnung_teilt_k"].items():  # „Ordnung teilt k“ aus der Ordnungstabelle zurückgerechnet
        assert v["aufgezaehlt"] == sum(n for o, n in ordn.items() if int(k) % o == 0)


# ----------------------------------------------------------------------------- Folgerichtigkeit der eingefrorenen Läufe
def test_dichte_und_lawinenlaeufe_mittel_vereinbar_mit_exakt():
    """Kernaussage Mittel: gemessene mittlere Kippzahl je Korn und exakter Wert, Abstand in Standardfehlern (Kriterium K3: höchstens 3)."""
    for L, z in TAB["dichte"]["zeitmittel"].items():
        assert z["exakt"] == pytest.approx(X.mittlere_kippzahl(int(L)), rel=1e-9)
        assert abs(z["mittel_kippzahl"] - z["exakt"]) <= 3 * z["mittel_se"], L
    for L in (64, 128, 256):
        for r in T.laeufe(L):
            assert r["exakt"] == pytest.approx(X.mittlere_kippzahl(L), rel=1e-9)
            assert abs(r["mittel_kippzahl"] - r["exakt"]) <= 3 * r["mittel_se"], (L, r["seed"])
            assert abs(r["verlust_je_korn"] - 1) < 0.01  # stationär: im Mittel ein Korn je Zugabe in die Senke
            assert 2.0 < r["dichte"] < 2.2


def test_lawinenlaeufe_enthalten_die_vorab_festgelegten_fenster_und_p_ist_mindestens_1_durch_1001():
    for L in (64, 128, 256):
        for r in T.laeufe(L):
            assert set(r["fenster"]) == set(C.E5_FENSTER)
            ausserhalb = r["lawinen"] - sum(r["bins"]["zahl"])  # das Bild reicht bis s = 100 000; größere Lawinen sind nicht gebinnt
            assert r["bins"]["zahl"] and ausserhalb >= 0 and (r["s_max"] > 100_000 or ausserhalb == 0)
            for w in r["fenster"].values():
                if w["ok"]:
                    assert w["p"] >= 1 / 1001 - 1e-12 and w["B"] == 1000
                    assert w["p"] * 1001 == pytest.approx(round(w["p"] * 1001))
                    assert 0 < w["D"] < 1 and 0.2 <= w["a"] <= 3.0


def test_lawinenanzahlen_im_fenster_gegen_die_zaehlungen_ab_10_und_ab_10000():
    for L in (64, 128, 256):
        for r in T.laeufe(L):
            n = r["fenster"]["10-10000"]["n"]
            assert r["zahl_ab_10"] - r["zahl_ab_10000"] <= n <= r["zahl_ab_10"]  # Größen über 10 000 fehlen im Fenster, höchstens die ab 10 000 zählenden
            assert r["fenster"]["10-100"]["n"] + r["fenster"]["100-1000"]["n"] + r["fenster"]["1000-10000"]["n"] >= n  # Fenstergrenzen gehören zu zwei Fenstern


def test_kernaussage_potenzgesetz_verworfen_bei_l64_und_l128_in_allen_laeufen():
    """Entscheidungskriterium K4: „verworfen“ nur bei Bootstrap-p < 0,05. Messergebnis: L = 64 und 128 in allen drei Läufen verworfen."""
    for L in (64, 128):
        for r in T.laeufe(L):
            assert r["fenster"]["10-10000"]["p"] < C.E5_P_VERWORFEN


def test_zusammenfassung_e5_spiegelt_die_datei():
    art, text = ev.zusammenfassung_e5(TAB)
    for L in (64, 128, 256):
        verw = sum(1 for r in T.laeufe(L) if r["fenster"]["10-10000"]["p"] < C.E5_P_VERWORFEN)
        assert f"L = {L}: in {verw} von 3 Läufen verworfen" in text


# ----------------------------------------------------------------------------- README-Zeilen aus der Datei
def _ganz(n):
    return ev.ganz(n)


def befund_zeilen() -> list[str]:
    """Zeilen der README-Tabellen, aus der Datei gebildet (die README muss jede wörtlich enthalten)."""
    z = []
    rk = TAB["rekurrent"]
    for L in ("2", "3"):
        d = rk["definition"][L]
        z.append(f"| {L} × {L} | {_ganz(d['zustaende'])} | {_ganz(d['rekurrent'])} | {ev.prozent(d['rekurrent'] / d['zustaende'], 2)} |")
    r = TAB["reihenfolge"]
    f = r["werte_2_3_drei_mal_drei"]
    z.append(f"| 3 × 3, Werte 2 und 3 | {_ganz(f['faelle'])} | {f['standard_abweichend']} | {_ganz(f['gegenregel_abweichend'])} |")
    for k in ("3", "5"):
        q = r[f"zufallszustaende_{k}"]
        z.append(f"| {k} × {k}, Zufallszustände (je {_ganz(q['zustaende'])}) | {_ganz(q['ausloesende_zugaben'])} | {q['standard_abweichend']} | {_ganz(q['gegenregel_abweichend'])} |")
    for L in ("16", "32", "64"):
        d = TAB["dichte"]["zeitmittel"][L]
        z.append(f"| {L} × {L} | {_ganz(d['koerner'])} | {ev.de(d['exakt'], 3)} | {ev.de(d['mittel_kippzahl'], 3)} ± {ev.de(d['mittel_se'], 3)} |")
    for L in (128, 256):
        for nr, r2 in enumerate(T.laeufe(L), start=1):
            z.append(f"| {L} × {L}, Lauf {nr} (Zufalls-Seed {r2['seed']}) | {_ganz(r2['koerner'])} | {ev.de(r2['exakt'], 3)} | {ev.de(r2['mittel_kippzahl'], 3)} ± {ev.de(r2['mittel_se'], 3)} |")
    for L in (64, 128, 256):
        for nr, r2 in enumerate(T.laeufe(L), start=1):
            w = r2["fenster"]["10-10000"]
            p = ev.p_text(w["p"], w["B"])
            z.append(f"| {L} × {L}, Lauf {nr} (Zufalls-Seed {r2['seed']}) | {_ganz(r2['lawinen'])} | {_ganz(w['n'])} | {ev.de(w['a'], 3)} | {ev.de(w['D'], 4)} | {ev.de(w['d_95'], 4)} | {p} | {'verworfen' if w['p'] < C.E5_P_VERWORFEN else 'nicht verworfen'} |")
    z += fenster_zeilen()
    return z


def fenster_zeilen() -> list[str]:
    """Je Gitter und Fenster: in wie vielen der drei Läufe verworfen, Spanne von p und von a."""
    z = []
    for L in (64, 128, 256):
        for k, (lo, hi) in C.E5_FENSTER.items():
            ws = [r["fenster"][k] for r in T.laeufe(L)]
            verw = sum(1 for w in ws if w["p"] < C.E5_P_VERWORFEN)
            ps = [w["p"] for w in ws]
            a = [w["a"] for w in ws]
            z.append(f"| {L} × {L} | {ev.ganz(lo)} bis {ev.ganz(hi)} | {verw} von 3 | {ev.de(min(ps), 3)} bis {ev.de(max(ps), 3)} | {ev.de(min(a), 3)} bis {ev.de(max(a), 3)} |")
    return z


@pytest.mark.parametrize("zeile", befund_zeilen())
def test_jede_befundzeile_steht_woertlich_in_der_readme(zeile):
    assert zeile in README, zeile


def test_readme_kernzahlen_stehen_in_der_datei():
    """Zahlen im Fließtext der README, einzeln gegen die Datei oder die Rechnung."""
    assert "929 von 4 608" in README and TAB["reihenfolge"]["werte_2_3_drei_mal_drei"]["gegenregel_abweichend"] == 929
    assert "100 352" in README and "Z4 × Z112 × Z224" in README and tuple(TAB["gruppe"]["struktur"]["3"]) == (4, 112, 224)
    assert "59/72" in README and X.mittlere_kippzahl_bruch(3) == Fraction(59, 72)
    assert "0,0351" in README and round(TAB["exakt"]["konstante"], 4) == 0.0351
    for L in (16, 32, 64, 128, 256):
        assert ev.de(TAB["exakt"]["mittel"][str(L)], 3) in README, L
    t = TAB["torus"]
    assert f"{t['zufallszustand_plus_1']['unter_32']['enden']} von {t['zufallszustand_plus_1']['unter_32']['faelle']}" in README
    assert t["maximalzustand_plus_1"]["koerner"] == 49 and not t["maximalzustand_plus_1"]["endet"]
    anteil = TAB["rekurrent"]["stichprobe"]["6"]["anteil_exakt"]
    assert 1 - anteil == pytest.approx(0.9958, abs=1e-4) and "99,6 %" in README
    p_werte = {L: {k: [r["fenster"][k]["p"] for r in T.laeufe(L)] for k in C.E5_FENSTER} for L in (64, 128, 256)}
    ohne_verwerfung = {L: sum(all(p >= C.E5_P_VERWORFEN for p in ps) for ps in w.values()) for L, w in p_werte.items()}
    assert ohne_verwerfung == {64: 2, 128: 1, 256: 4}
    assert "bei L = 64 zwei, bei L = 128 eines und bei L = 256 vier der fünf Fenster" in README
    # Schwelle von Clauset, Shalizi, Newman (p <= 0,1 verwirft) gegen die Schwelle der Demo (p < 0,05)
    clauset = {(L, k): sum(p <= 0.1 for p in ps) for L, w in p_werte.items() for k, ps in w.items()}
    demo = {(L, k): sum(p < C.E5_P_VERWORFEN for p in ps) for L, w in p_werte.items() for k, ps in w.items()}
    assert {key: (demo[key], clauset[key]) for key in demo if demo[key] != clauset[key]} == {(128, "100-1000"): (0, 1), (256, "10-1000"): (0, 1), (256, "10-10000"): (0, 2)}
    assert [ev.de(p, 3) for p in p_werte[256]["10-10000"][:2]] == ["0,055", "0,095"] and "(p = 0,055 und 0,095)" in README


def test_zahl_der_tests_in_der_readme_stimmt_mit_der_suite():
    import re
    import subprocess

    m = re.search(r"\*\*(\d+) Tests\*\*", README)
    assert m, "die README nennt die Zahl der Tests nicht als „**N Tests**“"
    ausgabe = subprocess.run([sys.executable, "-m", "pytest", str(ROOT / "tests"), "--collect-only", "-q", "-p", "no:cacheprovider"], capture_output=True, text=True, cwd=ROOT).stdout
    n = int(re.search(r"(\d+) tests? collected", ausgabe).group(1))
    assert int(m.group(1)) == n
