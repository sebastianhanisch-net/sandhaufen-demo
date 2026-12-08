"""Erzeuger der eingefrorenen Tabellen `sdh_tabellen.json` (alles, was länger als 10 s je Klick rechnen würde oder in der README als Messung steht).

Aufruf (Python des Test-venv, mit vollem Pfad):
    python tools/sdh_make_tables.py --teil rekurrent gruppe exakt reihenfolge torus dichte lawinen   (einzelne Teile oder `alle`)
    python tools/sdh_make_tables.py --check            vergleicht die schnellen Teile mit der Datei (ohne die langen Läufe)
    python tools/sdh_make_tables.py --check --voll     vergleicht alles (Lawinenläufe dauern zusammen etwa 20 Minuten)

ENTSCHEIDUNGSKRITERIEN, VOR DEM LAUF FESTGELEGT
 K1  Reihenfolge-Unabhängigkeit (Satz von Dhar, hier nur geprüft): gemessen an 512 Zuständen mit Werten 2 und 3 (3 x 3) x 9 Zugabestellen = 4 608 Fällen mit den
     Reihenfolgen „kleinster Index zuerst“, „größter Index zuerst“ und 20 zufälligen. Erwartung: 0 Fälle mit mehr als einem Endzustand. Die Gegenregel (Korn an einen
     schon instabilen Nachbarn geht verloren) muss mindestens einen Fall mit mehr als einem Endzustand liefern, sonst ist die Prüfung zahnlos (Zweig-Test).
 K2  Rekurrent nach Definition (abgeschlossene Klasse) gegen Burning: 0 Abweichungen an allen Zuständen (L = 2, 3); Zahl der rekurrenten = Determinante von 4I - A
     = Zahl der Spannbäume des (L+1) x (L+1)-Gitters (Matrix-Baum-Satz; Aufzählung der Kantenmengen für 3 x 3 und 4 x 4).
 K3  Mittlere Kippzahl je Korn im stationären Zustand = (1/L^2) 1^T (4I - A)^(-1) 1: gemessen gilt als vereinbar, wenn |Messung - exakt| <= 3 Standardfehler
     (10 Blöcke); sonst „nicht vereinbar“ und der Befund wird so berichtet.
 K4  Lawinenverteilung: abgeschnittene diskrete Potenzverteilung per Maximum Likelihood, Kolmogorov-Smirnov-Abstand, parametrischer Bootstrap mit 1 000 Ziehungen;
     „verworfen“ nur bei Bootstrap-p < 0,05, das kleinste p ist 1/1001. Fenster s = 10 bis 100, 100 bis 1 000, 1 000 bis 10 000, 10 bis 1 000, 10 bis 10 000.
     Drei Zufalls-Seeds je L (64, 128, 256). Unabhängige Lawinen sind angenommen (nicht geprüft). Kein Exponent wird als „der“ Exponent genannt.
 K5  Dichte: Zeitmittel (10 Blöcke) nach dem Einschwingen durch Sammelzugabe (12 Körner je Zelle); Einzelaufnahmen nach 6 Körnern je Zelle nur als Band.
 K6  Torus 4 x 4 ohne Senke: „endet nie“ nur durch Wiederkehr eines Zustands (deterministische synchrone Runden) oder durch Schubfach (mehr als 3 Körner je Zelle im Mittel).
Zufall: SplitMix64 mit den im Code genannten Zufalls-Seeds, nie numpy-Zufallsgeneratoren."""

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import sdh_exakt as X  # noqa: E402
import sdh_fit as F  # noqa: E402
import sdh_gruppe as G  # noqa: E402
import sdh_kern as K  # noqa: E402
import sdh_lauf as Lf  # noqa: E402
from sdh_rng import SplitMix64  # noqa: E402
from sdh_zufall import block_ganz  # noqa: E402

DATEI = ROOT / "sdh_tabellen.json"
FENSTER = ((10, 100), (100, 1000), (1000, 10000), (10, 1000), (10, 10000))
LAUF_SEEDS = {64: (7064, 7164, 7264), 128: (7128, 7228, 7328), 256: (7256, 7356, 7456)}
LAUF_KOERNER = {64: 100_000, 128: 80_000, 256: 40_000}
BOOTSTRAP_SEED = 20261208
SCHNELL = ("rekurrent", "exakt", "reihenfolge", "torus", "kontrolle")  # "gruppe" (39 s) nur mit --voll


def lade() -> dict:
    return json.loads(DATEI.read_text(encoding="utf-8")) if DATEI.exists() else {}


def speichere(daten: dict) -> None:
    DATEI.write_text(json.dumps(daten, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def log(text: str) -> None:
    print(text, flush=True)


# ----------------------------------------------------------------------------- Teil: rekurrent (K2)
def spannbaeume_aufzaehlen(Kn: int) -> int:
    """Zahl der Spannbäume des Kn x Kn-Gittergraphen durch Aufzählung aller Kantenmengen der Größe Kn*Kn - 1 (Vereinigen und Suchen)."""
    kanten = []
    for i in range(Kn):
        for j in range(Kn):
            if j + 1 < Kn:
                kanten.append((i * Kn + j, i * Kn + j + 1))
            if i + 1 < Kn:
                kanten.append((i * Kn + j, (i + 1) * Kn + j))
    n = Kn * Kn
    zahl = 0
    for menge in itertools.combinations(kanten, n - 1):
        eltern = list(range(n))
        gut = True
        for a, b in menge:
            while eltern[a] != a:
                eltern[a] = eltern[eltern[a]]
                a = eltern[a]
            while eltern[b] != b:
                eltern[b] = eltern[eltern[b]]
                b = eltern[b]
            if a == b:
                gut = False
                break
            eltern[a] = b
        if gut:
            zahl += 1
    return zahl


def teil_rekurrent(schnell_pruefen: bool = False) -> dict:
    out = {"definition": {}, "determinante": {}, "stichprobe": {}}
    for L in (2, 3):
        Z, rek, einzige = G.rekurrent_nach_definition(L)
        burn = G.ist_rekurrent(Z)
        out["definition"][str(L)] = {"zustaende": int(Z.shape[0]), "rekurrent": int(rek.sum()), "eine_abgeschlossene_klasse": bool(einzige),
                                     "burning_abweichungen": int((burn != rek).sum())}
    for L in range(2, 7):
        out["determinante"][str(L)] = {"det": str(G.zahl_rekurrenter_zustaende(L)), "spannbaeume_gitter": str(G.spannbaumzahl_gitter(L + 1)),
                                       "stabile_zustaende": str(4 ** (L * L))}
    out["spannbaeume_aufgezaehlt"] = {"3": spannbaeume_aufzaehlen(3)}
    if not schnell_pruefen:
        out["spannbaeume_aufgezaehlt"]["4"] = spannbaeume_aufzaehlen(4)
    for L in (4, 5, 6):
        rng = SplitMix64(20261208 + L)
        n = 200_000
        z = block_ganz(rng, n * L * L, 4).reshape(n, L, L).astype(np.int16)
        k = int(G.ist_rekurrent(z).sum())
        out["stichprobe"][str(L)] = {"n": n, "rekurrent": k, "anteil": k / n, "anteil_exakt": G.zahl_rekurrenter_zustaende(L) / 4 ** (L * L)}
    return out


# ----------------------------------------------------------------------------- Teil: gruppe
def teil_gruppe() -> dict:
    out = {"struktur": {str(L): list(G.gruppenstruktur(L)) for L in range(2, 7)}}
    L = 3
    e = G.identitaet(L)
    out["identitaet_3"] = e.tolist()
    Z, rek, _ = G.rekurrent_nach_definition(L)
    R = Z[rek]
    out["identitaet_neutral"] = int((K.stabilisiere(R + e.astype(np.int16))[0] == R).all(axis=(1, 2)).sum())
    out["elemente"] = int(len(R))
    # Ordnung jedes Elements durch wiederholtes Addieren (Stapel), Zahl je Ordnung
    cur = R.copy()
    ordnung = np.zeros(len(R), dtype=int)
    offen = np.ones(len(R), dtype=bool)
    k = 1
    while offen.any():
        treffer = offen & (cur == e).all(axis=(1, 2))
        ordnung[treffer] = k
        offen &= ~treffer
        cur = K.stabilisiere(cur + R)[0]
        k += 1
        assert k < 2000
    werte, zahlen = np.unique(ordnung, return_counts=True)
    out["ordnungen_3"] = {str(int(w)): int(c) for w, c in zip(werte, zahlen)}
    struktur = G.gruppenstruktur(3)
    pruef = {}
    for kk in (1, 2, 3, 4, 6, 7, 8, 14, 16, 28, 32, 56, 112, 224, 448):
        pruef[str(kk)] = {"aufgezaehlt": int(sum(c for w, c in zip(werte, zahlen) if kk % int(w) == 0)), "formel": G.anzahl_mit_ordnung_teilt(struktur, kk)}
    out["ordnung_teilt_k"] = pruef
    return out


# ----------------------------------------------------------------------------- Teil: exakt
def teil_exakt() -> dict:
    out = {"bruch": {}, "mittel": {}}
    for L in (2, 3):
        f = X.mittlere_kippzahl_bruch(L)
        out["bruch"][str(L)] = f"{f.numerator}/{f.denominator}"
    for L in (16, 32, 64, 128, 256):
        out["mittel"][str(L)] = X.mittlere_kippzahl(L)
    out["konstante"] = X.konstante_einheitsquadrat()
    return out


# ----------------------------------------------------------------------------- Teil: reihenfolge (K1)
def teil_reihenfolge() -> dict:
    out = {}
    rng = SplitMix64(20261208)

    def endzustaende(z, gegen):
        ende = {K.stabilisiere_seriell(z, "erste", gegen)[0].tobytes(), K.stabilisiere_seriell(z, "letzte", gegen)[0].tobytes()}
        for _ in range(20):
            ende.add(K.stabilisiere_seriell(z, "zufall", gegen, rng)[0].tobytes())
        return len(ende)

    faelle = std = geg = 0
    for code in range(512):
        z0 = np.array([2 + ((code >> c) & 1) for c in range(9)], dtype=np.int32).reshape(3, 3)
        for v in range(9):
            z = z0.copy()
            z[v // 3, v % 3] += 1
            faelle += 1
            std += int(endzustaende(z, False) > 1)
            geg += int(endzustaende(z, True) > 1)
    out["werte_2_3_drei_mal_drei"] = {"zustaende": 512, "stellen": 9, "faelle": faelle, "standard_abweichend": std, "gegenregel_abweichend": geg,
                                      "reihenfolgen": "kleinster Index, größter Index, 20 zufällige"}
    for L, n_z in ((3, 1000), (5, 300)):
        ausgeloest = std = geg = 0
        for _ in range(n_z):
            z0 = block_ganz(rng, L * L, 4).reshape(L, L).astype(np.int32)
            for v in range(L * L):
                if z0[v // L, v % L] < 3:
                    continue
                z = z0.copy()
                z[v // L, v % L] += 1
                ausgeloest += 1
                std += int(endzustaende(z, False) > 1)
                geg += int(endzustaende(z, True) > 1)
        out[f"zufallszustaende_{L}"] = {"zustaende": n_z, "ausloesende_zugaben": ausgeloest, "standard_abweichend": std, "gegenregel_abweichend": geg}
    return out


# ----------------------------------------------------------------------------- Teil: torus (K6)
def teil_torus() -> dict:
    out = {}
    rng = SplitMix64(20261209)
    z = np.full((4, 4), 3, dtype=np.int32)
    z[0, 0] += 1
    lauf = K.torus_lauf(z)
    out["maximalzustand_plus_1"] = {"koerner": int(z.sum()), "endet": lauf.endet, "runden_bis_wiederkehr": lauf.runden, "periode": lauf.periode}
    klasse = {"unter_32": [0, 0], "ab_32": [0, 0]}
    n = 0
    while n < 400:
        z = block_ganz(rng, 16, 4).reshape(4, 4).astype(np.int32)
        v = int(rng.below(16))
        z[v // 4, v % 4] += 1
        if z[v // 4, v % 4] < 4:
            continue
        n += 1
        key = "unter_32" if z.sum() < 32 else "ab_32"
        klasse[key][0] += 1
        klasse[key][1] += int(K.torus_lauf(z).endet)
    out["zufallszustand_plus_1"] = {"faelle": 400, "unter_32": {"faelle": klasse["unter_32"][0], "enden": klasse["unter_32"][1]},
                                    "ab_32": {"faelle": klasse["ab_32"][0], "enden": klasse["ab_32"][1]}}
    for summe in (24, 32, 40, 48):
        nie = 0
        faelle = 0
        for _ in range(400):
            z = np.zeros(16, dtype=np.int32)
            for c in block_ganz(rng, summe, 16):
                z[int(c)] += 1
            if z.max() < 4:
                continue
            faelle += 1
            nie += int(not K.torus_lauf(z.reshape(4, 4)).endet)
        out.setdefault("gestreut", {})[str(summe)] = {"versuche": 400, "mit_instabiler_zelle": faelle, "enden_nie": nie}
    return out


# ----------------------------------------------------------------------------- Teil: dichte (K3, K5)
def teil_dichte() -> dict:
    out = {"zeitmittel": {}, "einzelaufnahmen": {}}
    for L, koerner in ((16, 200_000), (32, 150_000), (64, 60_000)):
        t0 = time.time()
        lauf = Lf.stationaerer_lauf(L, koerner, 20261300 + L)
        z = Lf.lauf_zusammenfassung(lauf)
        z["exakt"] = X.mittlere_kippzahl(L)
        out["zeitmittel"][str(L)] = z
        log(f"dichte L={L}: Dichte {z['dichte']:.4f} +- {z['dichte_se']:.4f}, Kippzahl {z['mittel_kippzahl']:.3f} +- {z['mittel_se']:.3f} (exakt {z['exakt']:.3f}), {time.time() - t0:.0f} s")
    for L in (16, 32, 64):
        out["einzelaufnahmen"][str(L)] = {}
        for start in ("null", "gleich", "drei"):
            werte = []
            for s in range(5):
                P, spur = Lf.einschwingen(L, start, SplitMix64(20261400 + 10 * L + s), 6.0)
                werte.append(spur[-1])
            out["einzelaufnahmen"][str(L)][start] = {"werte": werte, "min": min(werte), "max": max(werte)}
        log(f"einzelaufnahmen L={L}: " + str({k: (round(v['min'], 3), round(v['max'], 3)) for k, v in out['einzelaufnahmen'][str(L)].items()}))
    return out


# ----------------------------------------------------------------------------- Teil: kontrolle (Fingerabdruck der ganzen Rechenkette, schnell)
def teil_kontrolle() -> dict:
    """Kurze Läufe mit festen Zufalls-Seeds: Einschwingen, Ziehen der Zellen, Kippen. Die Zahlen sind ganzzahlig und plattformunabhängig; die Tests rechnen sie nach und
    fangen damit jede Änderung der Rechenkette, auch wenn die langen Läufe nicht neu gerechnet werden."""
    out = {}
    for L, seed, koerner in ((8, 7008, 3000), (16, 7016, 5000)):
        lauf = Lf.stationaerer_lauf(L, koerner, seed)
        s = lauf.groessen
        out[str(L)] = {"seed": seed, "koerner": koerner, "summe": int(s.sum()), "maximum": int(s.max()), "lawinen": int((s > 0).sum()), "ab_10": int((s >= 10).sum()),
                       "runden_summe": int(lauf.runden.sum()), "erste_zwanzig": [int(x) for x in s[:20]]}
    return out


# ----------------------------------------------------------------------------- Teil: lawinen (K4)
def fenster_ergebnisse(s: np.ndarray, L: int, lauf_nr: int) -> dict:
    erg = {}
    for wi, (lo, hi) in enumerate(FENSTER):
        rng = SplitMix64(BOOTSTRAP_SEED + 1000 * L + 10 * lauf_nr + wi)
        t = F.anpassungstest(s, lo, hi, rng, B=1000)
        _, _, _, steigung = F.logbin_regel_stueck5(s, lo, hi)
        t["steigung_gebinnt"] = steigung
        erg[f"{lo}-{hi}"] = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in t.items()}
    return erg


def teil_lawinen(nur_L=None, nur_lauf=None) -> dict:
    daten = lade().get("lawinen", {})
    for L in (64, 128, 256):
        if nur_L and L not in nur_L:
            continue
        for nr, seed in enumerate(LAUF_SEEDS[L], start=1):
            if nur_lauf and nr not in nur_lauf:
                continue
            t0 = time.time()
            lauf = Lf.stationaerer_lauf(L, LAUF_KOERNER[L], seed)
            zus = Lf.lauf_zusammenfassung(lauf)
            zus["exakt"] = X.mittlere_kippzahl(L)
            sekunden = time.time() - t0  # nur im Protokoll: plattformabhängig, steht nicht in der Datei
            s = lauf.groessen[lauf.groessen > 0]
            mitten, dichte, zahl, _ = F.logbin_regel_stueck5(s, 1, 100_000)
            zus["bins"] = {"mitten": [float(m) for m in mitten], "dichte": [float(d) for d in dichte], "zahl": [int(z) for z in zahl]}
            zus["fenster"] = fenster_ergebnisse(s, L, nr)
            daten.setdefault(str(L), {})[str(nr)] = zus
            ges = lade()
            ges["lawinen"] = daten
            speichere(ges)
            log(f"lawinen L={L} Lauf {nr} (Zufalls-Seed {seed}): {sekunden:.1f} s, Mittel {zus['mittel_kippzahl']:.2f} +- {zus['mittel_se']:.2f} (exakt {zus['exakt']:.2f}), "
                f"Dichte {zus['dichte']:.4f}, Fenster 10-10000: " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in zus['fenster']['10-10000'].items()}))
    return daten


TEILE = {"rekurrent": teil_rekurrent, "gruppe": teil_gruppe, "exakt": teil_exakt, "reihenfolge": teil_reihenfolge, "torus": teil_torus, "kontrolle": teil_kontrolle, "dichte": teil_dichte}


def vergleiche(a, b, pfad="") -> list[str]:
    """Abweichungen zwischen zwei verschachtelten Strukturen (Gleitkomma mit relativer Toleranz 1e-9)."""
    if isinstance(a, dict) and isinstance(b, dict):
        diffs = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                diffs.append(f"{pfad}/{k}: fehlt")
            else:
                diffs += vergleiche(a[k], b[k], f"{pfad}/{k}")
        return diffs
    if isinstance(a, float) or isinstance(b, float):
        ok = isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
        return [] if ok else [f"{pfad}: {a} gegen {b}"]
    return [] if a == b else [f"{pfad}: {a} gegen {b}"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--teil", nargs="*", default=[], help="Teile: " + ", ".join(list(TEILE) + ["lawinen", "alle"]))
    ap.add_argument("--check", action="store_true", help="schnelle Teile neu rechnen und mit der Datei vergleichen")
    ap.add_argument("--voll", action="store_true", help="mit --check: auch Dichte und Lawinen (lang)")
    ap.add_argument("--L", nargs="*", type=int, help="nur diese Gittergrößen (Teil lawinen)")
    ap.add_argument("--lauf", nargs="*", type=int, help="nur diese Läufe 1 bis 3 (Teil lawinen)")
    args = ap.parse_args(argv)
    daten = lade()
    if args.check:
        teile = list(SCHNELL) + (["gruppe", "dichte", "lawinen"] if args.voll else [])
        diffs = []
        for t in teile:
            if t == "lawinen":
                neu = {}
                for L in (64, 128, 256):
                    for nr, seed in enumerate(LAUF_SEEDS[L], start=1):
                        lauf = Lf.stationaerer_lauf(L, LAUF_KOERNER[L], seed)
                        zus = Lf.lauf_zusammenfassung(lauf)
                        zus["exakt"] = X.mittlere_kippzahl(L)
                        s = lauf.groessen[lauf.groessen > 0]
                        mitten, dichte, zahl, _ = F.logbin_regel_stueck5(s, 1, 100_000)
                        zus["bins"] = {"mitten": [float(m) for m in mitten], "dichte": [float(d) for d in dichte], "zahl": [int(z) for z in zahl]}
                        zus["fenster"] = fenster_ergebnisse(s, L, nr)
                        alt = daten.get("lawinen", {}).get(str(L), {}).get(str(nr), {})
                        diffs += vergleiche({k: alt.get(k) for k in zus}, json.loads(json.dumps(zus)), f"lawinen/{L}/{nr}")
                        log(f"check lawinen L={L} Lauf {nr}: {len(diffs)} Abweichungen bisher")
                continue
            neu = TEILE[t](schnell_pruefen=True) if t == "rekurrent" else TEILE[t]()
            alt = daten.get(t, {})
            if t == "rekurrent":  # die Aufzählung der Spannbäume 4 x 4 (lang) wird nur beim Erzeugen gerechnet
                alt = {k: v for k, v in alt.items()}
                alt["spannbaeume_aufgezaehlt"] = {k: v for k, v in alt.get("spannbaeume_aufgezaehlt", {}).items() if k in neu["spannbaeume_aufgezaehlt"]}
            diffs += vergleiche(alt, neu, t)
        print("ABWEICHUNGEN:" if diffs else "OK: Datei stimmt mit der Neurechnung überein", *diffs[:20], sep="\n  ")
        return 1 if diffs else 0
    teile = args.teil
    if "alle" in teile:
        teile = list(TEILE) + ["lawinen"]
    for t in teile:
        if t == "lawinen":
            teil_lawinen(args.L, args.lauf)
        elif t in TEILE:
            t0 = time.time()
            daten[t] = TEILE[t]()
            speichere({**lade(), t: daten[t]})
            log(f"Teil {t}: {time.time() - t0:.0f} s")
        else:
            ap.error(f"unbekannter Teil {t}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
