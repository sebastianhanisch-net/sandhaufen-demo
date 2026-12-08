"""Sandhaufen: Lawinen und Gruppe - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Der Abelian Sandpile (Schwelle 4, vierer Nachbarschaft, offener Rand): was an ihm exakt nachrechenbar ist und was nur gemessen werden kann.
Aufbau nach DEMO-PLAYBOOK §2: fester Kopf, Schnellstart in der Seitenleiste, „So funktioniert ...“, sechs Experimente mit Verdikt, „Wo die Annahmen enden“,
zuletzt „Mathematische Formulierung“. Die Rechnung steht in sdh_kern/gruppe/exakt/fit/lauf, die Verdikte in sdh_evaluation.

Lauffähig mit: streamlit run app.py
"""
# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)

import streamlit as st

import modul_frisch

modul_frisch.aktualisieren(__file__)  # nach einem Update neu laden, bevor einzelne Namen importiert werden

import sdh_constants as C
import sdh_evaluation as ev
import sdh_exakt as X  # noqa: F401  (für modul_frisch: geladene Hilfsmodule merken)
import sdh_gruppe as G  # noqa: F401
import sdh_tabellen as T
from sdh_layout import dunkles_design, kopf_css
from sdh_presets import (
    SETTING_SPECS,
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from sdh_visualization import fig_dichte, fig_gitter, fig_lawine_runden, fig_loglog, fig_odometer

modul_frisch.aktualisieren(__file__)  # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Sandhaufen – Sebastian Hanisch", layout="wide")

TAB = T.tabellen()


# ----------------------------------------------------------------------------- Rechnungen mit Cache (Schlüssel: nur die Eingaben des jeweiligen Experiments)
@st.cache_data(show_spinner=False)
def _e1(s):
    return ev.rechne_e1(s)


@st.cache_data(show_spinner="Rechnet die Reihenfolgen (einige Sekunden) …")
def _e2(s):
    return ev.rechne_e2(s)


@st.cache_data(show_spinner="Prüft alle Zustände mit dem Burning-Test (bis etwa 2 s) …")
def _e3(s):
    return ev.rechne_e3(s)


@st.cache_data(show_spinner=False)
def _e4(s):
    return ev.rechne_e4(s)


@st.cache_data(show_spinner="Rechnet Lawinen (live, höchstens etwa 10 s) …")
def _e5(s):
    return ev.rechne_e5(s)


@st.cache_data(show_spinner="Füttert drei Haufen mit Körnern (bis etwa 5 s) …")
def _e6(s):
    return ev.rechne_e6(s)


def zeige(verdikt):
    art, text = verdikt
    getattr(st, art)(text)


# ----------------------------------------------------------------------------- Kopf
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("⏳ Sandhaufen: Lawinen und Gruppe")
st.markdown(
    """
Ein Gitter, auf dem jede Zelle 0 bis 3 Körner hält: sobald eine Zelle **4 Körner** hat, **kippt** sie und gibt je ein Korn an ihre vier Nachbarn ab, am Rand fallen Körner
in eine **Senke**. Ein Korn je Schritt auf eine zufällige Zelle, alles Kippen bis zum Stillstand heißt **Lawine**. Dieses Modell (englisch *Abelian Sandpile*) ist eine
Rechenregel, kein Sand. Die Demo zeigt, was an ihm **exakt nachrechenbar** ist (die Reihenfolge der Kippungen, eine **Gruppe** aus Zuständen, die Zahl dieser
Zustände, das mittlere Kippen je Korn) und was **nur gemessen** werden kann (die **Verteilung der Lawinengrößen**). Alles auf erfundenen Gittern, ein reines Modell, keine Beratung.

Direkt darunter erklärt der Expander **💬 In einfachen Worten** das Thema ohne Formeln; weiter unten: **sechs Experimente** mit Verdikt, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/sandhaufen-lawinen-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Die Demo lässt Körner einzeln auf ein Gitter fallen. Hat eine Zelle vier Körner, **kippt** sie und gibt je ein Korn an ihre vier Nachbarn ab; am Rand fallen Körner heraus. Erreichen dabei Nachbarn ebenfalls vier Körner, läuft eine **Lawine**. Manchmal kippt nur eine Zelle, manchmal erfasst die Lawine das ganze Gitter.

Die Demo trennt zwei Arten von Aussagen. **Exakt nachrechnen** lassen sich, wie viele Zustände wiederkehren und wie oft im Mittel gekippt wird. Dass die Reihenfolge der Kippungen nichts ändert, ist ein Satz der Literatur, den die Demo an kleinen Fällen prüft. **Nur messen** lässt sich, wie häufig kleine und große Lawinen sind; ein Test prüft, ob dazu ein Potenzgesetz passt. Alles gilt für dieses Modell, nicht für echten Sand.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/sandhaufen-lawinen-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert der Sandhaufen", expanded=True):
    st.markdown(
        """
1. **Regel (Schwelle 4, vierer Nachbarschaft):** Eine Zelle mit mindestens 4 Körnern kippt: je ein Korn an die vier Nachbarn. **Offener Rand = Senke:** eine Randzelle verliert dabei
   ein Korn über den Rand, eine Ecke zwei. Ein Zustand heißt **stabil**, wenn jede Zelle höchstens 3 Körner hat.
2. **Lawine:** Ein Korn auf eine gleichverteilt gezogene Zelle, dann alles Kippen bis zum Stillstand. Die **Größe s** ist die Zahl der Kippungen (nicht die Fläche, nicht die Zeit).
3. **Warum vieles exakt wird:** Der Endzustand einer Lawine hängt nicht von der Reihenfolge der Kippungen ab (**abelsche Eigenschaft**, Satz von Dhar; hier nur an kleinen Fällen geprüft).
   Daraus folgt: Die Kippungen lösen eine lineare Gleichung mit der Matrix 4I − A (A: Nachbarschaft), und die **rekurrenten** Zustände bilden mit „addieren, dann stabilisieren“ (⊕) eine endliche **Gruppe**.
4. **Rekurrent** heißt: nach genügend Zugaben immer wieder vorkommend; **transient**: nie wieder erreichbar. Ob ein Zustand rekurrent ist, entscheidet das **Burning** (Dhar): Körner auf die
   Randzellen geben (je eins je Kante zur Senke); der Zustand ist rekurrent genau dann, wenn danach jede Zelle genau einmal kippt.
5. **Stationär** heißt: nach dem Einschwingen. Das Einschwingen verkürzt die **Sammelzugabe** (viele Körner auf einmal; nach der abelschen Eigenschaft dasselbe wie Einzelzugabe).
6. **Was exakt ist und was gemessen:** exakt sind Reihenfolge-Unabhängigkeit (Satz), Gruppe, Zahl der rekurrenten Zustände und das **Mittel** der Kippzahl. Die **Verteilung** (der schwere Tail) ist eine Messung,
   hier mit Anpassungstest. Literaturaussagen sind als solche gekennzeichnet („aus der Literatur, Zusammenfassung gelesen“, nicht am Original geprüft).
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Zufall")
    st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1, help="Bestimmt Anfangszustände, Zugabestellen und Reihenfolgen. Die Regler der Experimente stehen bei den Experimenten.")
    st.button("🎲 Neuen Zufalls-Seed würfeln", width="stretch", on_click=randomize_seed)

ss = st.session_state
sync_query_params({k: ss[k] for k in SETTING_SPECS})


def einstellungen(*keys):
    """Settings mit nur den Reglern eines Experiments (plus Zufalls-Seed); der Rest steht auf dem Standard, damit der Cache nicht bei fremden Reglern neu rechnet."""
    return ev.Settings(seed=int(ss["seed_input"]), **{k: ss[k] for k in keys})


# ============================================================================= Experiment 1
st.markdown("---")
st.subheader("🔬 Experiment 1: Eine Lawine, Runde für Runde")
st.caption("Ein Korn auf eine Zelle, dann kippen in parallelen Runden alle instabilen Zellen zugleich. Abspielen oder die Runde am Regler unter dem Bild wählen. Zahlen in den Zellen: Körner; orange: instabil (ab 4).")
c1, c2, c3, c4 = st.columns(4)
torus = ss["e1_rand"] == "torus"
c1.radio("Rand", list(C.E1_RAND), format_func=C.E1_RAND.get, key="e1_rand", help="Offen: Körner über den Rand gehen in die Senke. Torus: Ränder verbunden, nichts geht verloren (nur 4 × 4).")
c2.slider("Gitter L × L", *bounds("e1_L"), key="e1_L", disabled=torus, help="Kantenlänge; auf dem Torus fest 4." if torus else "Kantenlänge des Gitters.")
c3.selectbox("Anfangszustand", list(C.E1_START), format_func=C.E1_START.get, key="e1_start")
c4.selectbox("Zugabestelle", list(C.E1_STELLE), format_func=C.E1_STELLE.get, key="e1_stelle")
e1 = _e1(einstellungen("e1_L", "e1_start", "e1_stelle", "e1_rand"))
if e1.hinweis:
    st.info(e1.hinweis)
g1, g2 = st.columns(2)
with g1:
    if len(e1.zustaende) > 1:
        st.plotly_chart(fig_lawine_runden(e1.zustaende), width="stretch", key="e1_runden")
    else:
        st.plotly_chart(fig_gitter(e1.zustaende[0], "Nach Zugabe des Korns (keine Lawine)"), width="stretch", key="e1_runden")
with g2:
    if e1.odometer is not None:
        st.plotly_chart(fig_odometer(e1.odometer), width="stretch", key="e1_odo")
        st.caption("Wie oft jede Zelle gekippt ist; die Summe ist die Größe s der Lawine.")
    else:
        st.caption("Auf dem Torus gibt es kein Odometer: ohne Senke endet das Kippen entweder nach endlich vielen Runden oder gar nicht.")
zeige(ev.verdict_e1(e1))
tor = TAB["torus"]
with st.expander("Torus ohne Senke: Messungen (eingefroren, 4 × 4)"):
    zf = tor["zufallszustand_plus_1"]
    st.markdown(
        f"* **Maximalzustand + 1 Korn** ({tor['maximalzustand_plus_1']['koerner']} Körner): endet nie; ein Zustand kehrt nach {tor['maximalzustand_plus_1']['runden_bis_wiederkehr']} Runden wieder (Periode {tor['maximalzustand_plus_1']['periode']}).\n"
        f"* **Zufallszustand + 1 Korn, das eine Zelle instabil macht** ({zf['faelle']} Fälle): unter 32 Körnern (32 = Zahl der Kanten) endeten **{zf['unter_32']['enden']} von {zf['unter_32']['faelle']}**; "
        f"mit mindestens 32 Körnern **{zf['ab_32']['enden']} von {zf['ab_32']['faelle']}**.\n"
        "* **Gestreute Körner** (je 400 Versuche, nur Fälle mit einer Zelle ab 4): " + "; ".join(
            f"Summe {k}: {v['enden_nie']} von {v['mit_instabiler_zelle']} enden nie" for k, v in tor["gestreut"].items()) + ".\n\n"
        "„Endet nie“ ist hier bewiesen, wo ein Zustand wiederkehrt (die Rechnung ist deterministisch) oder wo mehr als 48 Körner (3 je Zelle) im Gitter liegen. Dass unter 32 Körnern das Kippen **immer** endet, ist aus der "
        "Literatur über Chip-Firing erinnert (Stufe G, nicht gelesen, am Original zu prüfen); hier ist es nur an den genannten Fällen gemessen."
    )

# ============================================================================= Experiment 2
st.markdown("---")
st.subheader("🔬 Experiment 2: Ist die Reihenfolge egal?")
st.caption("Ein Zustand mit Werten 2 und 3 und ein Korn: wir kippen **eine Zelle nach der anderen** in sehr verschiedener Reihenfolge und zählen die Endzustände. Die Standardregel ist das Modell; die Gegenregel ist eine Fehlform (ein Korn geht verloren, wenn sein Nachbar schon instabil ist) und zeigt, was der Satz von Dhar braucht.")
c1, c2, c3 = st.columns(3)
c1.slider("Gitter L × L", *bounds("e2_L"), key="e2_L")
c2.radio("Regel", list(C.E2_REGEL), format_func=C.E2_REGEL.get, key="e2_regel")
c3.slider("Zahl der Reihenfolgen", *bounds("e2_n"), key="e2_n", help="Kleinster Index zuerst, größter zuerst, der Rest zufällig.")
e2 = _e2(einstellungen("e2_L", "e2_regel", "e2_n"))
m1, m2, m3, m4 = st.columns(4)
m1.metric("Reihenfolgen", e2.n_reihenfolgen)
m2.metric("weichen von der ersten ab", e2.abweichend)
m3.metric("verschiedene Endzustände", e2.endzustaende)
m4.metric(f"Stichprobe: Fälle mit Abweichung (von {e2.stichprobe_faelle})", e2.stichprobe_abweichend)
zeige(ev.verdict_e2(e2, TAB["reihenfolge"]))

# ============================================================================= Experiment 3
st.markdown("---")
st.subheader("🔬 Experiment 3: Wie viele Zustände überleben?")
st.caption("Von allen stabilen Zuständen kommen nach genügend Zugaben nur die **rekurrenten** immer wieder vor. Ihre Zahl ist eine Determinante, und dieselbe Zahl zählt die Spannbäume eines Gitters.")
st.slider("Gitter L × L", *bounds("e3_L"), key="e3_L")
e3 = _e3(einstellungen("e3_L"))
m1, m2, m3, m4 = st.columns(4)
m1.metric("stabile Zustände 4^(L²)", ev.gross(e3.stabil))
m2.metric("rekurrent: det(4I − A)", ev.gross(e3.rekurrent))
m3.metric(f"Spannbäume des {e3.L + 1} × {e3.L + 1}-Gitters", ev.gross(e3.spannbaeume))
m4.metric("Anteil rekurrent", ev.prozent(e3.rekurrent / e3.stabil, 2))
zeige(ev.verdict_e3(e3))
dfn = TAB["rekurrent"]["definition"]
with st.expander("Aufzählung nach der Definition (eingefroren, L = 2 und 3)"):
    st.markdown(
        "Rekurrent nach Definition heißt: erreichbar vom Maximalzustand aus (abgeschlossene Klasse der Kette „Korn zugeben, stabilisieren“), ohne das Burning zu benutzen.\n\n"
        + "\n".join(f"* **{L} × {L}**: {ev.ganz(v['rekurrent'])} von {ev.ganz(v['zustaende'])} Zuständen; genau eine abgeschlossene Klasse: {'ja' if v['eine_abgeschlossene_klasse'] else 'nein'}; "
                     f"Burning weicht von der Definition in {v['burning_abweichungen']} Zuständen ab." for L, v in dfn.items())
        + f"\n\nSpannbäume des 3 × 3-Gittergraphen (alle Kantenmengen aufgezählt): {ev.ganz(TAB['rekurrent']['spannbaeume_aufgezaehlt']['3'])}; des 4 × 4-Gittergraphen: {ev.ganz(TAB['rekurrent']['spannbaeume_aufgezaehlt']['4'])}."
    )

# ============================================================================= Experiment 4
st.markdown("---")
st.subheader("🔬 Experiment 4: Gruppe und Identität")
st.caption("Die rekurrenten Zustände bilden mit ⊕ (addieren, dann stabilisieren) eine Gruppe. Das **neutrale Element e** ist kein leerer Haufen: auf 3 × 3 sind es die Zeilen 2 1 2, 1 0 1 und 2 1 2; e ⊕ c = c für jeden rekurrenten Zustand c.")
st.slider("Gitter L × L", *bounds("e4_L"), key="e4_L")
e4 = _e4(einstellungen("e4_L"))
g1, g2 = st.columns([2, 3])
with g1:
    st.plotly_chart(fig_gitter(e4.identitaet, f"Neutrales Element e ({e4.L} × {e4.L})"), width="stretch", key="e4_id")
with g2:
    m1, m2 = st.columns(2)
    m1.metric("Elemente der Gruppe", ev.gross(e4.ordnung))
    m2.metric("Probe e ⊕ c = c", f"{e4.proben_ok} von {e4.proben}")
    if e4.struktur is not None:
        st.markdown(f"**Struktur** (Smith-Normalform von 4I − A): {ev.gruppentext(e4.struktur)}.")
    ord3 = TAB["gruppe"]["ordnungen_3"]
    st.markdown("**3 × 3, eingefroren: Zahl der Elemente je Ordnung** (Ordnung k: kleinstes k mit c ⊕ … ⊕ c = e): " + ", ".join(f"{k}: {ev.ganz(v)}" for k, v in sorted(ord3.items(), key=lambda kv: int(kv[0]))) + ".")
zeige(ev.verdict_e4(e4))

# ============================================================================= Experiment 5
st.markdown("---")
st.subheader("🔬 Experiment 5: Benannte Falle: Lawinenverteilung und Exponent")
st.caption("Folgt die Verteilung der Lawinengrößen einem Potenzgesetz, und mit welchem Exponenten? Hier wird **angepasst und getestet**, nicht abgelesen: Maximum Likelihood in einem Fenster, Kolmogorov-Smirnov-Abstand D, **parametrischer Bootstrap** für das p.")
live = ss["e5_quelle"] in C.E5_LIVE_L
c1, c2, c3 = st.columns(3)
c1.selectbox("Quelle", list(C.E5_QUELLE), format_func=C.E5_QUELLE.get, key="e5_quelle")
c2.selectbox("Fenster s von … bis …", list(C.E5_FENSTER), format_func=lambda k: f"{ev.ganz(C.E5_FENSTER[k][0])} bis {ev.ganz(C.E5_FENSTER[k][1])}", key="e5_fenster")
c3.radio("Verfahren", list(C.E5_VERFAHREN), format_func=C.E5_VERFAHREN.get, key="e5_verfahren")
d1, d2 = st.columns(2)
d1.slider("Körner (nur live)", *bounds("e5_koerner"), step=500, key="e5_koerner", disabled=not live,
          help="Live höchstens 10 000 Körner bei L = 32 und 4 000 bei L = 64 (Rechenbudget); bei eingefrorenen Läufen ohne Wirkung." if live else "Bei eingefrorenen Läufen ohne Wirkung.")
d2.slider("Lauf (nur eingefroren, je ein Zufalls-Seed)", *bounds("e5_lauf"), key="e5_lauf", disabled=live, help="Drei unabhängige Läufe je Gittergröße." if not live else "Live gilt der Zufalls-Seed der Seitenleiste.")
if live and ss["e5_koerner"] > C.E5_LIVE_MAX[ss["e5_quelle"]]:
    st.caption(f"Bei {C.E5_QUELLE[ss['e5_quelle']]} werden höchstens {ev.ganz(C.E5_LIVE_MAX[ss['e5_quelle']])} Körner gerechnet.")
e5 = _e5(einstellungen("e5_quelle", "e5_lauf", "e5_fenster", "e5_verfahren", "e5_koerner"))
fit = {"lo": e5.lo, "hi": e5.hi, "n": e5.n, "a": e5.a} if (e5.verfahren == "ml" and e5.ok) else None
st.plotly_chart(fig_loglog(e5.bins_mitten, e5.bins_dichte, e5.bins_zahl, fit, f"Lawinengrößen, {e5.L} × {e5.L}, {e5.quelle_text}"), width="stretch", key="e5_loglog")
st.caption("Gebinnt nach der Regel des Waldbrand-Stücks (5 Bins je Dekade, ganzzahlige Grenzen; hohle Punkte zählen nicht, weniger als 5 Lawinen). Die Anpassung (orange) gilt nur im gewählten Fenster."
           + (f" Das Bild reicht bis s = 100 000; {ev.ganz(e5.lawinen - sum(e5.bins_zahl))} größere Lawinen sind nicht gebinnt." if e5.lawinen > sum(e5.bins_zahl) else ""))
zeige(ev.verdict_e5(e5))
if e5.quelle == "eingefroren":
    r = T.lauf(e5.L, e5.lauf_nr)
    zeilen = []
    for k, (lo, hi) in C.E5_FENSTER.items():
        w = r["fenster"][k]
        zeilen.append({"Fenster s": f"{ev.ganz(lo)} bis {ev.ganz(hi)}", "Lawinen im Fenster": w["n"], "a (ML)": w.get("a"), "D": w.get("D"), "95 %-Punkt von D": w.get("d_95"),
                       "Bootstrap-p": w.get("p"), "gebinnte Steigung": w.get("steigung_gebinnt")})
    st.markdown(f"**Alle Fenster dieses Laufs** (eingefroren, {e5.B} Ziehungen; p mindestens 1/{e5.B + 1}):")
    st.dataframe(zeilen, hide_index=True, width="stretch", column_config={
        "a (ML)": st.column_config.NumberColumn(format="%.3f"), "D": st.column_config.NumberColumn(format="%.4f"),
        "95 %-Punkt von D": st.column_config.NumberColumn(format="%.4f"), "Bootstrap-p": st.column_config.NumberColumn(format="%.3f"),
        "gebinnte Steigung": st.column_config.NumberColumn(format="%.2f")})
zeige(ev.zusammenfassung_e5(TAB))
with st.expander("Warum nicht einfach die feste Schwelle des KS-Tests? (Falle)"):
    r128 = T.lauf(128, 1)["fenster"]["10-10000"]
    st.markdown(
        f"Die Schwelle 1,36/√n des Kolmogorov-Smirnov-Tests gilt nur für **feste** Parameter. Hier wird a aus denselben Daten angepasst; dann ist D im Mittel kleiner, und die feste Schwelle ist zu milde. "
        f"Beispiel L = 128, Lauf 1: feste Schwelle {ev.de(r128['feste_schwelle'], 4)}, 95 %-Punkt nach Neuanpassung (Bootstrap) {ev.de(r128['d_95'], 4)}, beobachtetes D {ev.de(r128['D'], 4)}. "
        "Aufeinanderfolgende Lawinen sind nicht unabhängig; der Test nimmt Unabhängigkeit an, geprüft ist sie nicht. Dasselbe Verfahren (nach Clauset, Shalizi, Newman) an Gradverteilungen von Netzen zeigt die Demo "
        "[`potenzgesetz-test-demo`](https://sebastianhanisch-potenzgesetz-test-demo.streamlit.app/) ; hier ist es eine abgeschnittene diskrete Fassung auf Lawinengrößen, nicht ihre zweite Fassung."
    )

# ============================================================================= Experiment 6
st.markdown("---")
st.subheader("🔬 Experiment 6: Stellt sich die Dichte selbst ein, und stimmt der Mittelwert?")
st.caption("Es gibt keinen Regler für die Dichte: die Körner kommen von außen, und der Haufen findet seine mittlere Körnerzahl je Zelle allein. Drei Haufen starten mit Dichte 0, 1,5 und 3; zu sehen ist die Dichte gegen die zugegebenen Körner (Sammelzugabe).")
c1, c2 = st.columns(2)
c1.radio("Gitter L × L", list(C.E6_L), key="e6_L", horizontal=True)
c2.radio("Startdichte des gezeigten Haufens", list(C.E6_START), format_func=C.E6_START.get, key="e6_start", horizontal=True)
e6 = _e6(einstellungen("e6_L", "e6_start"))
g1, g2 = st.columns([3, 2])
with g1:
    st.plotly_chart(fig_dichte(e6.spuren, e6.schritt_koerner, C.E6_START), width="stretch", key="e6_dichte")
with g2:
    st.plotly_chart(fig_gitter(e6.bild, f"Haufen aus Start {C.E6_START[e6.start].split(' ')[0]} nach {ev.de(C.E6_KOERNER_JE_ZELLE, 0)} Körnern je Zelle"), width="stretch", key="e6_bild")
zm = {L: T.dichte_zeitmittel(L)[0] for L in (32, 64, 128, 256)}
zeige(ev.verdict_e6(e6, zm))
with st.expander("Mittlere Kippzahl je Korn: exakt gegen gemessen (eingefroren)"):
    zeilen = []
    for L in (16, 32, 64):
        z = TAB["dichte"]["zeitmittel"][str(L)]
        zeilen.append({"L": L, "Körner": z["koerner"], "exakt": z["exakt"], "gemessen": z["mittel_kippzahl"], "Standardfehler": z["mittel_se"]})
    for L in (128, 256):
        ls = T.laeufe(L)
        zeilen.append({"L": L, "Körner": ls[0]["koerner"], "exakt": ls[0]["exakt"], "gemessen": sum(x["mittel_kippzahl"] for x in ls) / 3, "Standardfehler": max(x["mittel_se"] for x in ls)})
    st.dataframe(zeilen, hide_index=True, width="stretch", column_config={
        "exakt": st.column_config.NumberColumn(format="%.3f"), "gemessen": st.column_config.NumberColumn(format="%.3f"), "Standardfehler": st.column_config.NumberColumn(format="%.3f")})
    st.caption("Einzelzugabe nach 12 Körnern je Zelle Einschwingen; L = 16 bis 64 ein Lauf, L = 128 und 256 Mittel über drei Läufe (größter Standardfehler). Exakt: (1/L²)·1ᵀ(4I − A)⁻¹1; Näherung c (L+1)⁴/L² mit c = 0,0351 nur als Form.")

st.markdown("---")

# ----------------------------------------------------------------------------- Grenzen
st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wo gemessen |
|---|---|---|
| **Offener Rand (Senke)** | Auf dem Torus ohne Senke endet das Kippen bei mehr als 3 Körnern je Zelle im Mittel nie; es gibt weder stabile Endzustände noch eine Gruppe. | Experiment 1 (4 × 4) |
| **Standardregel** (je ein Korn an alle vier Nachbarn) | Geht ein Korn an einen schon instabilen Nachbarn verloren (Gegenregel), hängt der Endzustand von der Reihenfolge ab. | Experiment 2 (3 × 3: 929 von 4 608 Fällen, für diese Definition der Gegenregel) |
| **Schwelle 4, vierer Nachbarschaft** | Andere Schwellen und Nachbarschaften sind nicht gemessen. | – |
| **Ein Korn je Schritt, gleichverteilte Zelle** | Zugabe während einer Lawine und andere Verteilungen der Zugabestelle sind nicht gemessen. | – |
| **Gitter bis 256 × 256** | Der Bereich, in dem ein Potenzgesetz nicht verworfen wird, wächst in diesen Messungen mit L (drei Gitter, je drei Zufalls-Seeds); ein L = 512 ist nicht gemessen. | Experiment 5 |
| **Unabhängige Lawinen im Anpassungstest** | Aufeinanderfolgende Lawinen sind nicht unabhängig; geprüft ist das nicht. | Experiment 5 |
| **Modell, nicht Sand** | Aussagen über echte Sandhaufen, Lawinen, Waldbrände, Erdbeben oder Staus folgen aus keinem Experiment hier. Bei Reishaufen hängt es von der Kornform ab, ob Potenzgesetze auftreten (Frette u. a. 1996, über eine Zusammenfassung gelesen). | – |
"""
)
st.markdown(
    """
**Aus der Literatur, nicht nachgeprüft (Lesestufen aus der Quellenliste der Reihe: K = Kurzfassung, S = Suchtreffer, G = Gedächtnis; am Original prüfen):** die abelsche Eigenschaft und die Gruppenstruktur (Dhar 1990, K),
der Matrix-Baum-Satz (Lehrbuch), die mittlere Dichte 17/8 = 2,125 für L → ∞ (Priezzhev 1994; Caracciolo, Sportiello; S), die Endlichkeit der Lawinen im 2D-Sandhaufen (Bou-Rabee, Kurzfassung gelesen, K), die Chip-Firing-Schranken
auf Graphen ohne Senke (G) und die Maximum-Likelihood-Anpassung mit Anpassungstest (Clauset, Shalizi, Newman 2009, K). Alles andere ist in dieser Demo selbst nachgerechnet.
"""
)

st.markdown("---")

# ----------------------------------------------------------------------------- Mathematik
with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/sandhaufen-lawinen-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind ein $L \times L$-Gitter, Körnerzahlen $z_v \ge 0$ je Zelle $v$ und die Nachbarschaftsmatrix $A$ (Eintrag 1, wenn zwei Zellen Nachbarn sind). Gesucht sind der stabile Endzustand einer Lawine, ihre Größe und die Eigenschaften der Menge der rekurrenten Zustände.

| Symbol | Bedeutung |
|---|---|
| $z$ | Zustand: Körner je Zelle (Vektor mit $L^2$ Einträgen) |
| $u_v$ | Odometer: Zahl der Kippungen der Zelle $v$ in einer Lawine |
| $s$ | Größe der Lawine: $s = \sum_v u_v$ |
| $A$ | Nachbarschaftsmatrix des Gitters (offener Rand) |
| $\Delta$ | die Matrix $4I - A$ (Laplace-Matrix mit Senke) |
| $\mathcal R$ | Menge der rekurrenten Zustände |
| $\tau(G)$ | Zahl der Spannbäume des Graphen $G$ |
| $\mathbf 1$ | Vektor aus lauter Einsen |
| $\mathbb E[s]$ | mittlere Kippzahl je Korn im stationären Zustand |
| $a$, $D$ | Exponent und Kolmogorov-Smirnov-Abstand der Anpassung |
| $s_{\min}$, $s_{\max}$ | Grenzen des Fensters der angepassten Lawinengrößen |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/sandhaufen-lawinen-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind ein $L \times L$-Gitter, Körnerzahlen $z_v \ge 0$ je Zelle $v$ und die Nachbarschaftsmatrix $A$ (Eintrag 1, wenn zwei Zellen Nachbarn sind). Gesucht sind der stabile
Endzustand einer Lawine, ihre Größe und die Eigenschaften der Menge der rekurrenten Zustände.

| Symbol | Bedeutung |
|---|---|
| $z$ | Zustand: Körner je Zelle (Vektor mit $L^2$ Einträgen) |
| $u_v$ | Odometer: Zahl der Kippungen der Zelle $v$ in einer Lawine |
| $s$ | Größe der Lawine: $s = \sum_v u_v$ |
| $A$ | Nachbarschaftsmatrix des Gitters (offener Rand) |
| $\Delta$ | die Matrix $4I - A$ (Laplace-Matrix mit Senke) |
| $\mathcal R$ | Menge der rekurrenten Zustände |
| $\tau(G)$ | Zahl der Spannbäume des Graphen $G$ |
| $a$, $D$ | Exponent und Kolmogorov-Smirnov-Abstand der Anpassung |

**Kippregel.** Kippt jede Zelle $v$ genau $u_v$-mal, so gilt für den Zustand danach:
$$ z' = z - \Delta\, u . $$
Eine Lawine nach Zugabe von $a$ Körnern ($a_v$ Körner auf Zelle $v$) endet mit dem kleinsten legalen $u \ge 0$, für das $z + a - \Delta u$ stabil ist ($z'_v \le 3$ für alle $v$); nach der abelschen Eigenschaft hängt $u$ nicht von der Reihenfolge der Kippungen ab.

**Zahl der rekurrenten Zustände.** Die rekurrenten Zustände bilden mit ⊕ eine Gruppe, die zu $\mathbb Z^{L^2} / \Delta\,\mathbb Z^{L^2}$ isomorph ist; ihre Ordnung ist
$$ |\mathcal R| = \det \Delta = \prod_{j,k=1}^{L} \Bigl( 4 - 2\cos\tfrac{j\pi}{L+1} - 2\cos\tfrac{k\pi}{L+1} \Bigr) = \tau(G_{L+1}), $$
wobei $G_{L+1}$ der Gittergraph mit $(L+1) \times (L+1)$ Knoten ist (Matrix-Baum-Satz). Die Gruppenstruktur steht in den Invariantenteilern $d_1, d_2, \dots$ der Smith-Normalform von $\Delta$: $\mathcal R \cong \mathbb Z_{d_1} \times \mathbb Z_{d_2} \times \cdots$.

**Burning (Dhar).** Sei $\beta_v$ die Zahl der Kanten der Zelle $v$ zur Senke. Ein stabiler Zustand $c$ ist rekurrent genau dann, wenn beim Stabilisieren von $c + \beta$ jede Zelle genau einmal kippt.

**Mittlere Kippzahl je Korn (stationär).** Im stationären Zustand ändert sich der Zustand im Mittel nicht, $\mathbb E[z' - z] = 0$, und ein Korn auf eine gleichverteilt gezogene Zelle hat $\mathbb E[a] = \mathbf 1 / L^2$. Aus der Kippregel folgt $\Delta\, \mathbb E[u] = \mathbf 1 / L^2$ und damit
$$ \mathbb E[s] = \frac{1}{L^2}\, \mathbf 1^{\top} \Delta^{-1} \mathbf 1 . $$
Für große $L$ wächst das wie $c\,(L+1)^4 / L^2$ mit $c \approx 0{,}0351$ (Näherung, nicht exakt). Das Mittel ist exakt; die Verteilung von $s$ (ein schwerer Tail) ist es nicht.

**Anpassung der Lawinengrößen.** Im Fenster $s = s_{\min}, \dots, s_{\max}$ ist die abgeschnittene diskrete Potenzverteilung
$$ p(s) = \frac{s^{-a}}{\sum_{k=s_{\min}}^{s_{\max}} k^{-a}}, $$
$a$ maximiert die Likelihood, und der Abstand zur empirischen Verteilungsfunktion $F_n$ ist
$$ D = \max_s \bigl| F_n(s) - F_a(s) \bigr| . $$
Das $p$ des parametrischen Bootstraps ist der Anteil der Ziehungen ($n$ Werte aus dem angepassten Modell, $a$ neu angepasst, $D$ neu gemessen) mit $D$ mindestens so groß wie beobachtet, gerechnet als $(1 + \#\{D^{*} \ge D\}) / (B + 1)$.

**Literatur** (nur über Zusammenfassungen gelesen, am Original zu prüfen): Bak, Tang, Wiesenfeld, Phys. Rev. Lett. 1987 (Modell); Dhar, Phys. Rev. Lett. 1990 und Physica A 263, 1999 (Gruppe, Burning);
Clauset, Shalizi, Newman, SIAM Review 51, 2009 (Anpassung von Potenzgesetzen).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
