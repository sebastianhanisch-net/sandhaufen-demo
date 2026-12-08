"""Auswertung der sechs Experimente und ihre Verdikte (reine Funktionen: `verdict_*(...) -> (Art, Text)`; die App ruft `getattr(st, Art)(Text)`).

Jede Aussage nennt „offener Rand, Schwelle 4, vierer Nachbarschaft“, wo das für sie gilt. Zahlen im Text kommen aus der Rechnung oder aus
`sdh_tabellen.json`; `tests/test_claims.py` rechnet sie nach. Zufall: SplitMix64, je Experiment ein eigener Strom aus dem Zufalls-Seed der Seitenleiste."""

from dataclasses import dataclass

import numpy as np

import sdh_constants as C
import sdh_exakt as X
import sdh_fit as F
import sdh_gruppe as G
import sdh_kern as K
import sdh_lauf as Lf
import sdh_tabellen as T
from sdh_rng import SplitMix64
from sdh_zufall import block_ganz


# ----------------------------------------------------------------------------- Zahlenformat (deutsch)
def de(x: float, nd: int = 1) -> str:
    """Dezimalkomma statt Punkt, nd Nachkommastellen."""
    return f"{x:.{nd}f}".replace(".", ",")


def ganz(n: int) -> str:
    """Ganze Zahl mit Leerzeichen als Tausendertrenner (123 456)."""
    return f"{int(n):,}".replace(",", " ")


def gross(n: int) -> str:
    """Ganze Zahl mit Tausenderleerzeichen bis 10^12, darüber in wissenschaftlicher Schreibweise mit Dezimalkomma (für Kennzahlen)."""
    return ganz(n) if n < 10 ** 12 else f"{n:.3e}".replace(".", ",")


def prozent(anteil: float, nd: int = 1) -> str:
    return de(100.0 * anteil, nd) + " %"


def strom(seed: int, nr: int) -> SplitMix64:
    """Eigener Zufallsstrom je Experiment aus dem Zufalls-Seed der Seitenleiste."""
    return SplitMix64(seed * 16 + nr)


@dataclass(frozen=True)
class Settings:
    seed: int = C.DEFAULT_SEED
    e1_L: int = C.E1_L_DEFAULT
    e1_start: str = "max"
    e1_stelle: str = "mitte"
    e1_rand: str = "offen"
    e2_L: int = C.E2_L_DEFAULT
    e2_regel: str = "standard"
    e2_n: int = C.E2_N_DEFAULT
    e3_L: int = C.E3_L_DEFAULT
    e4_L: int = C.E4_L_DEFAULT
    e5_quelle: str = "fix128"
    e5_lauf: int = 1
    e5_fenster: str = "10-10000"
    e5_verfahren: str = "ml"
    e5_koerner: int = C.E5_KOERNER_DEFAULT
    e6_L: int = 64
    e6_start: str = "gleich"


# ============================================================================= Experiment 1: eine Lawine, Runde für Runde
@dataclass(frozen=True)
class E1:
    rand: str                      # "offen" oder "torus"
    L: int
    start_text: str
    stelle_text: str
    hinweis: str                   # z. B. Ersatz des rekurrenten Zustands auf dem Torus; sonst ""
    wert_vorher: int               # Körner auf der Zelle vor der Zugabe
    koerner_gesamt: int            # Körner im Gitter nach der Zugabe
    zustaende: tuple               # Zustand nach Zugabe, dann nach jeder Runde
    odometer: np.ndarray | None    # Kippzahl je Zelle (nur offener Rand)
    kippungen: int
    runden: int
    verlust: int                   # nur offener Rand
    endet: bool                    # nur Torus; offener Rand endet immer
    periode: int = 0               # Torus ohne Ende: Runden zwischen zwei gleichen Zuständen


def stelle_von(L: int, stelle: str) -> tuple[int, int]:
    return {"mitte": (L // 2, L // 2), "ecke": (0, 0), "rand": (0, L // 2)}[stelle]


def anfangszustand_e1(L: int, start: str, rand: str, rng: SplitMix64) -> tuple[np.ndarray, str]:
    """Anfangszustand und Hinweis. Auf dem Torus gibt es keine rekurrenten Zustände (keine Senke, keine Gruppe): dort wird ein zufällig stabiler Zustand genommen."""
    if start == "max":
        return G.maximalzustand(L).astype(np.int32), ""
    if start == "zufall" or rand == "torus":
        hinweis = "Auf dem Torus gibt es keine rekurrenten Zustände (keine Senke); es wird ein zufällig stabiler Zustand genommen." if start == "rekurrent" else ""
        return Lf.zufall_stabil(L, rng), hinweis
    return Lf.rekurrenter_zufallszustand(L, rng), ""


def rechne_e1(s: Settings) -> E1:
    rng = strom(s.seed, 1)
    torus = s.e1_rand == "torus"
    L = C.TORUS_L if torus else s.e1_L
    z, hinweis = anfangszustand_e1(L, s.e1_start, s.e1_rand, rng)
    i, j = stelle_von(L, s.e1_stelle)
    vorher = int(z[i, j])
    if not torus:
        lw = K.lawine_von_zugabe(z, i, j)
        return E1("offen", L, C.E1_START[s.e1_start], C.E1_STELLE[s.e1_stelle], hinweis, vorher, int(z.sum()) + 1, lw.zustaende, lw.odometer, lw.kippungen, lw.runden,
                  lw.verlust, True)
    start = z.copy()
    start[i, j] += 1
    lauf = K.torus_lauf(start)
    zustaende = [start]
    cur = start
    for _ in range(min(lauf.runden, 40)):
        cur, _ = K.torus_runde(cur)
        zustaende.append(cur)
    return E1("torus", L, C.E1_START["zufall" if s.e1_start == "rekurrent" else s.e1_start], C.E1_STELLE[s.e1_stelle], hinweis, vorher, int(start.sum()), tuple(zustaende), None,
              lauf.kippungen, lauf.runden, 0, lauf.endet, lauf.periode)


def verdict_e1(e: E1) -> tuple[str, str]:
    """Verdikt zu Experiment 1 als (Art, Text)."""
    if e.rand == "offen":
        if e.kippungen == 0:
            return "info", (f"Das Korn löst keine Lawine aus: die Zelle hatte vorher {e.wert_vorher} Körner, danach {e.wert_vorher + 1}, und eine Zelle kippt erst ab 4. "
                            "Kein Effekt, nichts kippt.")
        return "success", (f"Ein Korn auf die Zelle „{e.stelle_text}“ ({e.L} × {e.L}, offener Rand, {e.start_text}): **{e.kippungen} Kippungen in {e.runden} Runden, "
                           f"{e.verlust} Körner gingen in die Senke.**")
    gesamt = e.koerner_gesamt
    if gesamt > C.TORUS_MAX_STABIL:
        return "warning", (f"**Das Kippen endet nie** (4 × 4-Torus ohne Senke): {gesamt} Körner passen nicht stabil in 16 Zellen, denn stabil sind höchstens 3 je Zelle, also "
                           f"{C.TORUS_MAX_STABIL} (Schubfachschluss). Nach {e.runden} Runden kehrt ein Zustand wieder, Periode {e.periode} Runden.")
    if e.endet:
        if e.kippungen == 0:
            return "info", f"Das Korn löst keine Lawine aus (die Zelle hatte vorher {e.wert_vorher} Körner): nichts kippt, {gesamt} Körner im Gitter."
        return "success", (f"Auf dem 4 × 4-Torus endet das Kippen hier nach **{e.runden} Runden mit {e.kippungen} Kippungen** ({gesamt} Körner im Gitter; "
                           f"keine Körner gehen verloren, keine Senke).")
    return "warning", (f"Das Kippen endet hier nie: nach {e.runden} Runden kehrt ein Zustand wieder (Periode {e.periode} Runden), obwohl nur {gesamt} Körner im Gitter liegen "
                       f"(nicht mehr als {C.TORUS_MAX_STABIL}); das Gitter ist kein Gegenbeispiel zum Schubfachschluss, nur ein Beispiel ohne Ende bei {gesamt} Körnern.")


# ============================================================================= Experiment 2: ist die Reihenfolge egal?
@dataclass(frozen=True)
class E2:
    L: int
    regel: str
    n_reihenfolgen: int
    abweichend: int                # Reihenfolgen, deren Endzustand von dem der Reihenfolge „kleinster Index zuerst“ abweicht
    endzustaende: int              # Zahl verschiedener Endzustände unter allen Reihenfolgen
    kippzahlen_gleich: bool        # alle Reihenfolgen kippen jede Zelle gleich oft
    stichprobe_faelle: int
    stichprobe_abweichend: int     # Fälle der Stichprobe mit mehr als einem Endzustand
    anfang: np.ndarray             # Zustand vor dem Korn (Werte 2 und 3)
    stelle: tuple[int, int]
    koerner: int = 0


def rechne_e2(s: Settings) -> E2:
    rng = strom(s.seed, 2)
    L = s.e2_L
    gegen = s.e2_regel == "gegen"
    z0 = Lf.zufall_zustand_werte(L, rng, (2, 3))
    v = rng.below(L * L)
    z = z0.copy()
    z[v // L, v % L] += 1
    ergebnisse = [K.stabilisiere_seriell(z, "erste", gegen), K.stabilisiere_seriell(z, "letzte", gegen)]
    for _ in range(max(0, s.e2_n - 2)):
        ergebnisse.append(K.stabilisiere_seriell(z, "zufall", gegen, rng))
    erste = ergebnisse[0][0]
    abw = sum(1 for e, _ in ergebnisse[1:] if not np.array_equal(e, erste))
    verschieden = len({e.tobytes() for e, _ in ergebnisse})
    odo_gleich = all(np.array_equal(o, ergebnisse[0][1]) for _, o in ergebnisse)
    faelle = C.E2_STICHPROBE
    stich = 0
    for _ in range(faelle):
        a = Lf.zufall_zustand_werte(L, rng, (2, 3))
        w = rng.below(L * L)
        a[w // L, w % L] += 1
        enden = {K.stabilisiere_seriell(a, "erste", gegen)[0].tobytes(), K.stabilisiere_seriell(a, "letzte", gegen)[0].tobytes()}
        for _ in range(2):
            enden.add(K.stabilisiere_seriell(a, "zufall", gegen, rng)[0].tobytes())
        stich += int(len(enden) > 1)
    return E2(L, s.e2_regel, s.e2_n, abw, verschieden, odo_gleich, faelle, stich, z0, (v // L, v % L), int(z.sum()))


def verdict_e2(e: E2, tab: dict) -> tuple[str, str]:
    """Verdikt zu Experiment 2; `tab` = eingefrorene Reihenfolge-Tabelle (Fälle 3 x 3, Werte 2 und 3)."""
    n_andere = e.n_reihenfolgen - 1
    fr = tab["werte_2_3_drei_mal_drei"]
    ein = (f"{e.L} × {e.L}, Werte 2 und 3, ein Korn, {e.n_reihenfolgen} Reihenfolgen (kleinster Index zuerst, größter zuerst, der Rest zufällig)")
    stich = f"Stichprobe von {e.stichprobe_faelle} Fällen mit je 4 Reihenfolgen: {e.stichprobe_abweichend} Fälle mit mehr als einem Endzustand."
    if e.regel == "standard":
        eingefroren = f"Eingefroren (3 × 3, {ganz(fr['faelle'])} Fälle, 22 Reihenfolgen): {fr['standard_abweichend']} Fälle mit mehr als einem Endzustand."
        if e.abweichend == 0 and e.stichprobe_abweichend == 0:
            return "success", (f"Standardregel: **{e.abweichend} von {n_andere} Reihenfolgen** weichen im Endzustand ab ({ein}). {stich} {eingefroren} "
                               f"Auch die Kippzahl je Zelle ist {'in allen Reihenfolgen gleich' if e.kippzahlen_gleich else 'NICHT gleich'}. Kein Effekt der Reihenfolge, wie es der Satz von Dhar sagt.")
        return "error", f"Standardregel: {e.abweichend} von {n_andere} Reihenfolgen weichen ab, in der Stichprobe {e.stichprobe_abweichend} von {e.stichprobe_faelle} Fällen: das widerspricht dem Satz von Dhar, die Rechnung ist fehlerhaft."
    eingefroren = f"Eingefroren (3 × 3, {ganz(fr['faelle'])} Fälle): **{ganz(fr['gegenregel_abweichend'])} von {ganz(fr['faelle'])} Fällen** mit mehr als einem Endzustand."
    kopf = f"Gegenregel (kein Teil des Modells): {e.abweichend} von {n_andere} Reihenfolgen weichen in diesem einen Fall ab ({ein}); {e.endzustaende} verschiedene Endzustände. {stich} {eingefroren}"
    return ("warning", kopf) if (e.abweichend > 0 or e.stichprobe_abweichend > 0) else ("info", kopf + " In diesem Fall hat die Gegenregel keinen Effekt; sie wirkt nur dort, wo ein Korn auf eine schon instabile Zelle fällt.")


# ============================================================================= Experiment 3: wie viele Zustände überleben?
@dataclass(frozen=True)
class E3:
    L: int
    stabil: int                    # 4^(L^2)
    rekurrent: int                 # Determinante von 4I - A
    spannbaeume: int               # Zahl der Spannbäume des (L+1) x (L+1)-Gitters (Kirchhoff, unabhängig gerechnet)
    methode: str                   # "alle Zustände" oder "Stichprobe"
    geprueft: int                  # Zahl der mit Burning geprüften Zustände
    burning_rekurrent: int         # davon rekurrent nach Burning


def rechne_e3(s: Settings) -> E3:
    L = s.e3_L
    stabil = 4 ** (L * L)
    if L <= C.E3_ALLE_BIS:
        Z = G.alle_stabilen_zustaende(L)
        n = int(Z.shape[0])
        k = int(G.ist_rekurrent(Z).sum())
        methode = "alle Zustände"
    else:
        rng = strom(s.seed, 3)
        n = C.E3_STICHPROBE
        Z = block_ganz(rng, n * L * L, 4).reshape(n, L, L).astype(np.int16)
        k = int(G.ist_rekurrent(Z).sum())
        methode = "Stichprobe"
    return E3(L, stabil, G.zahl_rekurrenter_zustaende(L), G.spannbaumzahl_gitter(L + 1), methode, n, k)


def verdict_e3(e: E3) -> tuple[str, str]:
    anteil = e.rekurrent / e.stabil
    kopf = (f"{e.L} × {e.L}: **{ganz(e.rekurrent)} von {ganz(e.stabil)}** stabilen Zuständen ({prozent(anteil, 2 if anteil < 0.1 else 1)}) sind rekurrent; "
            f"der {e.L + 1} × {e.L + 1}-Gittergraph (Gitterpunkte als Knoten) hat {ganz(e.spannbaeume)} Spannbäume.")
    if e.methode == "alle Zustände":
        burn = f"Burning über alle {ganz(e.geprueft)} Zustände: {ganz(e.burning_rekurrent)} rekurrent."
    else:
        burn = (f"Burning an {ganz(e.geprueft)} Zufallszuständen: {ganz(e.burning_rekurrent)} rekurrent ({prozent(e.burning_rekurrent / e.geprueft, 2)}; exakt {prozent(anteil, 2)}).")
    gegen = f" Gegenfall: {prozent(1 - anteil, 1)} der stabilen Zustände sind **nicht** rekurrent und kehren nach genügend Zugaben nie wieder."
    art = "error" if e.methode == "alle Zustände" and e.burning_rekurrent != e.rekurrent else "success"
    return art, f"{kopf} {burn}{gegen}"


# ============================================================================= Experiment 4: Gruppe und Identität
@dataclass(frozen=True)
class E4:
    L: int
    identitaet: np.ndarray
    identitaet_rekurrent: bool
    proben: int
    proben_ok: int                 # e ⊕ c = c
    summe_ok: bool                 # e ⊕ e = e
    struktur: tuple | None         # Invariantenteiler, nur für L <= 6
    ordnung: int                   # Ordnung der Gruppe (Determinante)


def rekurrente_zufallszustaende(L: int, n: int, rng: SplitMix64, koerner_je_zelle: float = 6.0) -> np.ndarray:
    """n rekurrente Zustände als Stapel: Maximalzustand plus Sammelzugabe (Zugaben führen nie aus der abgeschlossenen Klasse heraus)."""
    z = np.full((n, L, L), 3, dtype=np.int32)
    from sdh_zufall import block_poisson

    for _ in range(int(round(koerner_je_zelle / 0.5))):
        z = K.stabilisiere(z + block_poisson(rng, n * L * L, 0.5).reshape(n, L, L).astype(np.int32))[0]
    return z


def rechne_e4(s: Settings) -> E4:
    L = s.e4_L
    e = G.identitaet(L)
    rng = strom(s.seed, 4)
    R = rekurrente_zufallszustaende(L, C.E4_PROBEN, rng)
    ok = int((K.stabilisiere(R + e.astype(np.int32))[0] == R).all(axis=(1, 2)).sum())
    rek = bool(G.ist_rekurrent(e))
    ee = bool(np.array_equal(G.addiere(e, e), e))
    struktur = G.gruppenstruktur(L) if L <= C.E4_STRUKTUR_BIS else None
    return E4(L, e, rek, C.E4_PROBEN, ok, ee, struktur, G.zahl_rekurrenter_zustaende(L))


def gruppentext(struktur: tuple) -> str:
    return " × ".join(f"Z{d}" for d in struktur)


def verdict_e4(e: E4) -> tuple[str, str]:
    kopf = f"**e ⊕ c = c in {e.proben_ok} von {e.proben} Fällen** (rekurrente Zufallszustände c, {e.L} × {e.L}, offener Rand)."
    if e.proben_ok != e.proben or not e.identitaet_rekurrent or not e.summe_ok:
        return "error", kopf + " Das widerspricht der Gruppenstruktur: die Rechnung ist fehlerhaft."
    teil = " e selbst ist rekurrent, und e ⊕ e = e."
    if e.struktur is not None:
        teil += f" Die Gruppe hat {gross(e.ordnung)} Elemente und ist isomorph zu {gruppentext(e.struktur)} (Smith-Normalform von 4I − A)."
    else:
        teil += f" Die Gruppe hat {gross(e.ordnung)} Elemente (Struktur nur bis L = {C.E4_STRUKTUR_BIS} berechnet)."
    return "success", kopf + teil


# ============================================================================= Experiment 5: Lawinenverteilung und Exponent
@dataclass(frozen=True)
class E5:
    L: int
    quelle: str                    # "live" oder "eingefroren"
    quelle_text: str
    koerner: int
    lawinen: int                   # Lawinen mit s > 0
    bins_mitten: tuple
    bins_dichte: tuple
    bins_zahl: tuple
    verfahren: str
    lo: int
    hi: int
    n: int                         # Lawinen im Fenster
    ok: bool                       # genug Lawinen im Fenster (mindestens 30) für die Anpassung
    a: float | None
    D: float | None
    d95: float | None
    p: float | None
    B: int
    steigung: float | None         # Steigung im gebinnten Log-Log-Histogramm, Regel des Waldbrand-Stücks
    zufalls_seed: int
    lauf_nr: int


def rechne_e5(s: Settings) -> E5:
    """Live (L = 32 oder 64, wenige tausend Körner) oder aus der eingefrorenen Tabelle. Beide Wege liefern dieselbe Struktur."""
    lo, hi = C.E5_FENSTER[s.e5_fenster]
    if s.e5_quelle in C.E5_LIVE_L:
        L = C.E5_LIVE_L[s.e5_quelle]
        koerner = min(s.e5_koerner, C.E5_LIVE_MAX[s.e5_quelle])
        seed = s.seed
        lauf = Lf.stationaerer_lauf(L, koerner, seed)
        gr = lauf.groessen[lauf.groessen > 0]
        mitten, dichte, zahl, _ = F.logbin_regel_stueck5(gr, 1, 100_000)
        _, _, _, steigung = F.logbin_regel_stueck5(gr, lo, hi)
        rng = strom(seed, 5)
        t = F.anpassungstest(gr, lo, hi, rng, B=C.E5_BOOTSTRAP_LIVE)
        return E5(L, "live", C.E5_QUELLE[s.e5_quelle], koerner, int(len(gr)), tuple(mitten), tuple(dichte), tuple(int(z) for z in zahl), s.e5_verfahren, lo, hi, t["n"], t["ok"],
                  t.get("a"), t.get("D"), t.get("d_95"), t.get("p"), C.E5_BOOTSTRAP_LIVE, steigung, seed, 0)
    L = int(s.e5_quelle[3:])
    r = T.lauf(L, s.e5_lauf)
    w = r["fenster"][s.e5_fenster]
    b = r["bins"]
    return E5(L, "eingefroren", C.E5_QUELLE[s.e5_quelle], r["koerner"], r["lawinen"], tuple(b["mitten"]), tuple(b["dichte"]), tuple(b["zahl"]), s.e5_verfahren, lo, hi, w["n"], w["ok"],
              w.get("a"), w.get("D"), w.get("d_95"), w.get("p"), w.get("B", C.E5_BOOTSTRAP_FIX), w.get("steigung_gebinnt"), r["seed"], s.e5_lauf)


def p_text(p: float, B: int) -> str:
    kleinste = 1.0 / (B + 1)
    return f"p ≤ {de(kleinste, 3)}" if p <= kleinste + 1e-12 else f"p = {de(p, 3 if p < 0.1 else 2)}"


def verdict_e5(e: E5) -> tuple[str, str]:
    """Verdikt zur gewählten Ansicht: Anpassungstest (ML) oder Steigung (Binning); jede Aussage mit Fenster, L, Zahl der Lawinen, Quelle."""
    herkunft = f"{e.L} × {e.L}, offener Rand, {ganz(e.koerner)} Körner, {ganz(e.lawinen)} Lawinen, Zufalls-Seed {e.zufalls_seed}" + (f" (Lauf {e.lauf_nr})" if e.lauf_nr else " (live)")
    if e.verfahren == "binning":
        if e.steigung is None:
            return "info", f"Im Fenster s = {ganz(e.lo)} bis {ganz(e.hi)} zählen weniger als 3 Bins mit mindestens 5 Lawinen: keine Steigung ({herkunft})."
        return "info", (f"Gebinnte Steigung im Fenster s = {ganz(e.lo)} bis {ganz(e.hi)}: **{de(e.steigung, 2)}** (Regel des Waldbrand-Stücks: 5 Bins je Dekade, Bin ab 5 Lawinen; {herkunft}). "
                        "Eine Steigung ist eine Angabe, kein Test und kein Beleg für einen festen Exponenten; für den Test: Verfahren „Maximum Likelihood“ wählen.")
    if not e.ok:
        return "info", f"Im Fenster s = {ganz(e.lo)} bis {ganz(e.hi)} liegen nur {e.n} Lawinen: zu wenige für die Anpassung ({herkunft})."
    verworfen = e.p < C.E5_P_VERWORFEN
    urteil = "**verworfen**" if verworfen else "**nicht verworfen**"
    text = (f"Potenzgesetz auf s = {ganz(e.lo)} bis {ganz(e.hi)} {urteil}: a = {de(e.a, 3)}, D = {de(e.D, 4)} (95 %-Punkt nach Neuanpassung {de(e.d95, 4)}), "
            f"Bootstrap-{p_text(e.p, e.B)} bei {e.B} Ziehungen, n = {ganz(e.n)} Lawinen im Fenster ({herkunft}). Annahme: unabhängige Lawinen.")
    if not verworfen:
        text += " „Nicht verworfen“ ist kein Beleg für ein Potenzgesetz und nicht für einen festen Exponenten."
    return ("warning" if verworfen else "info"), text


def zusammenfassung_e5(tab: dict) -> tuple[str, str]:
    """Das eingefrorene Gesamtbild über L = 64, 128, 256 (je drei Zufalls-Seeds), Fenster s = 10 bis 10 000, und der Exponent im festen Fenster 10 bis 1 000."""
    teile = []
    exponenten = []
    for L in (64, 128, 256):
        laeufe = [tab["lawinen"][str(L)][str(k)] for k in (1, 2, 3)]
        verw = sum(1 for r in laeufe if r["fenster"]["10-10000"]["p"] < C.E5_P_VERWORFEN)
        d = [r["fenster"]["10-10000"]["D"] for r in laeufe]
        pp = [r["fenster"]["10-10000"]["p"] for r in laeufe]
        teile.append(f"L = {L}: in {verw} von 3 Läufen verworfen (D {de(min(d), 4)} bis {de(max(d), 4)}; Bootstrap-p {de(min(pp), 3)} bis {de(max(pp), 3)})")
        a = [r["fenster"]["10-1000"]["a"] for r in laeufe]
        exponenten.append(f"{de(sum(a) / 3, 3)} (L = {L}, Spanne {de(min(a), 3)} bis {de(max(a), 3)})")
    text = ("Potenzgesetz auf s = 10 bis 10 000 (parametrischer Bootstrap, p < 0,05 heißt verworfen): " + "; ".join(teile) +
            ". Der Exponent a im festen Fenster s = 10 bis 1 000 (Maximum Likelihood, Mittel über die drei Läufe): " + "; ".join(exponenten) + ". Unabhängige Lawinen sind angenommen.")
    return "info", text


# ============================================================================= Experiment 6: Dichte und Mittelwert
@dataclass(frozen=True)
class E6:
    L: int
    start: str
    spuren: dict                   # Start -> Dichte nach jedem Sammelschritt (Index 0 = Anfang)
    schritt_koerner: float         # Körner je Zelle je Schritt
    endwerte: dict                 # Start -> Dichte nach E6_KOERNER_JE_ZELLE Körnern je Zelle
    bild: np.ndarray               # Zustand des gewählten Starts nach dem Einschwingen
    exakt: float
    gemessen: float
    se: float
    n_koerner: int


def rechne_e6(s: Settings) -> E6:
    L = s.e6_L
    spuren = {}
    endwerte = {}
    bild = None
    gem = None
    for k, start in enumerate(C.E6_START):
        rng = strom(s.seed, 60 + k)
        P, spur = Lf.einschwingen(L, start, rng, C.E6_KOERNER_JE_ZELLE, C.E6_RATE)
        spuren[start] = spur
        endwerte[start] = spur[-1]
        if start == s.e6_start:
            bild = K.innen(P).copy()
            gem = Lf.mittlere_kippzahl_gemessen(P, C.E6_MESS_SCHRITTE, C.E6_RATE, rng)
    return E6(L, s.e6_start, spuren, C.E6_RATE, endwerte, bild, X.mittlere_kippzahl(L), gem.wert, gem.se, gem.n)


def verdict_e6(e: E6, zeitmittel: dict) -> tuple[str, str]:
    """`zeitmittel`: {L: Zeitmittel der Dichte (eingefroren)} für L = 32, 64, 128, 256."""
    d = e.endwerte
    ende = "; ".join(de(d[k], 3) for k in C.E6_START)
    Ls = sorted(zeitmittel)
    werte = [zeitmittel[L] for L in Ls]
    steigt = all(a < b for a, b in zip(werte, werte[1:]))
    zeit = "; ".join(de(w, 3) for w in werte)
    abstand = abs(e.gemessen - e.exakt) / e.se if e.se > 0 else float("inf")
    vereinbar = abstand <= 3
    mittel = (f" Mittlere Kippzahl je Korn (offener Rand, {e.L} × {e.L}, {ganz(e.n_koerner)} Körner nach dem Einschwingen aus Startdichte {C.E6_START[e.start].split(' ')[0]}): "
              f"exakt {de(e.exakt, 2)}, gemessen {de(e.gemessen, 2)} ± {de(e.se, 2)} (Standardfehler aus 10 Blöcken), "
              f"{'vereinbar innerhalb von 3 Standardfehlern' if vereinbar else 'NICHT vereinbar innerhalb von 3 Standardfehlern (zu wenige Körner oder noch nicht stationär)'}.")
    verlauf = ("steigt sie mit L" if steigt else "steigt sie nicht in jedem Schritt mit L")
    return "info", (f"Aus den Startdichten 0; 1,5; 3 liegt die Dichte nach {de(C.E6_KOERNER_JE_ZELLE, 0)} Körnern je Zelle bei {ende} (L = {e.L}, Einzelaufnahmen, nur als Band). "
                    f"Im Zeitmittel (eingefroren, Einzelzugabe) {verlauf}: {zeit} für L = {', '.join(str(x) for x in Ls)}.{mittel}")
