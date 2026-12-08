"""Konstanten: Regler-Grenzen, Optionen, feste Annahmen, Farben und Presets.

Rechenbudget (DEMO-PLAYBOOK §1c): höchstens 10 s je Klick, Wanduhr, ein Kern. Längeres ist vorgerechnet und eingefroren (`sdh_tabellen.json`,
Erzeuger `tools/sdh_make_tables.py`). Komplexität am Reglermaximum, je Kommentar neben der Grenze."""

# ----------------------------------------------------------------------------- Zufall
SEED_MAX, DEFAULT_SEED = 999999, 2026

# ----------------------------------------------------------------------------- Experiment 1: eine Lawine, Runde für Runde
E1_L_MIN, E1_L_MAX, E1_L_DEFAULT = 3, 12, 3        # Runden: höchstens einige Dutzend, 144 Zellen
TORUS_L = 4                                        # Torus nur 4 x 4: 16 Zellen, 32 Kanten
TORUS_KANTEN = 2 * TORUS_L * TORUS_L
TORUS_MAX_STABIL = 3 * TORUS_L * TORUS_L           # mehr Körner passen nie stabil in das Gitter (Schubfach)
E1_START = {"max": "Maximalzustand (alle Zellen 3)", "zufall": "zufällig stabil (je Zelle 0 bis 3)", "rekurrent": "rekurrenter Zufallszustand"}
E1_STELLE = {"mitte": "Mitte", "ecke": "Ecke oben links", "rand": "Randmitte oben"}
E1_RAND = {"offen": "offen (Senke)", "torus": "Torus 4 × 4 (keine Senke)"}

# ----------------------------------------------------------------------------- Experiment 2: ist die Reihenfolge egal?
E2_L_MIN, E2_L_MAX, E2_L_DEFAULT = 3, 12, 3
E2_N_MIN, E2_N_MAX, E2_N_DEFAULT = 2, 200, 22       # Reihenfolgen: kleinster Index zuerst, größter zuerst, der Rest zufällig; Aufwand O(n * Kippungen)
E2_STICHPROBE = 100                                # Fälle der Stichprobe (live), je 4 Reihenfolgen
E2_REGEL = {"standard": "Standardregel (Modell)", "gegen": "Gegenregel (Korn an instabilen Nachbarn geht verloren)"}

# ----------------------------------------------------------------------------- Experiment 3: Zustände, rekurrent
E3_L_MIN, E3_L_MAX, E3_L_DEFAULT = 2, 6, 3        # alle Zustände nur bis L = 3 (4^9 = 262 144), sonst Stichprobe
E3_ALLE_BIS = 3
E3_STICHPROBE = 200_000

# ----------------------------------------------------------------------------- Experiment 4: Gruppe und Identität
E4_L_MIN, E4_L_MAX, E4_L_DEFAULT = 2, 16, 3
E4_STRUKTUR_BIS = 6                               # Smith-Normalform exakt in ganzen Zahlen: O(n^3) mit n = L^2
E4_PROBEN = 200

# ----------------------------------------------------------------------------- Experiment 5: Lawinenverteilung
E5_QUELLE = {
    "live32": "L = 32, live gerechnet",
    "live64": "L = 64, live gerechnet",
    "fix64": "L = 64, eingefroren (100 000 Körner)",
    "fix128": "L = 128, eingefroren (80 000 Körner)",
    "fix256": "L = 256, eingefroren (40 000 Körner)",
}
E5_LIVE_L = {"live32": 32, "live64": 64}
E5_LIVE_MAX = {"live32": 10_000, "live64": 4_000}  # Körner; Zeit etwa proportional (L = 32: 4,2 s je 20 000 Körner, L = 64: 2,5 s je 5 000 Körner)
E5_KOERNER_MIN, E5_KOERNER_MAX, E5_KOERNER_DEFAULT = 500, 10_000, 4_000
E5_LAUF_MIN, E5_LAUF_MAX = 1, 3
E5_FENSTER = {"10-100": (10, 100), "100-1000": (100, 1000), "1000-10000": (1000, 10000), "10-1000": (10, 1000), "10-10000": (10, 10000)}
E5_VERFAHREN = {"ml": "Maximum Likelihood mit Anpassungstest", "binning": "Steigung im gebinnten Log-Log-Histogramm"}
E5_BOOTSTRAP_LIVE = 200                           # Ziehungen live (eingefroren: 1 000)
E5_BOOTSTRAP_FIX = 1000
E5_P_VERWORFEN = 0.05

# ----------------------------------------------------------------------------- Experiment 6: Dichte und Mittelwert
E6_L = (16, 32, 64)
E6_START = {"null": "0 (leer)", "gleich": "1,5 (je Zelle gleichverteilt 0 bis 3)", "drei": "3 (Maximalzustand)"}
E6_KOERNER_JE_ZELLE = 6.0
E6_MESS_SCHRITTE = 40
E6_RATE = 0.25

# ----------------------------------------------------------------------------- Farben (Zustände 0 bis 3 und instabil)
FARBEN_ZUSTAND = ["#f2f5f4", "#b6d3cf", "#6aa8a0", "#2F6B65", "#e07a2d"]  # 0, 1, 2, 3, >= 4 (instabil)
COLOR_LINE = "#4c78a8"
COLOR_FIT = "#d2691e"
COLOR_GRAU = "rgba(150,150,150,0.55)"

# ----------------------------------------------------------------------------- Presets (jeder Regler, den ein Preset nicht nennt, steht auf dem Standard)
PRESETS = {
    "Standard: 3 × 3-Maximalzustand + 1 Korn": {},
    "Torus: Maximalzustand + 1 Korn": {"e1_rand": "torus"},
    "Reihenfolge egal (Standardregel)": {"e2_regel": "standard", "e2_n": 200, "e2_L": 5},
    "Gegenregel bricht die Reihenfolge": {"e2_regel": "gegen", "e2_n": 200, "e2_L": 5},
    "99,6 % nicht rekurrent (L = 6)": {"e3_L": 6},
    "Identität des 16 × 16-Haufens": {"e4_L": 16},
    "Lawinen bei L = 64: verworfen": {"e5_quelle": "fix64"},
    "Lawinen bei L = 256: nicht verworfen": {"e5_quelle": "fix256"},
    "Dichte aus drei Startdichten (L = 32)": {"e6_L": 32},
}
PRESET_HELP = {
    "Standard: 3 × 3-Maximalzustand + 1 Korn": "Alle Regler auf Standard: ein Korn in die Mitte des 3 × 3-Gitters mit lauter 3en (10 Kippungen in 3 Runden), Reihenfolge-Test mit der Standardregel, Rest der Seite mit den Standardwerten.",
    "Torus: Maximalzustand + 1 Korn": "Experiment 1 auf dem 4 × 4-Torus ohne Senke: mit 49 Körnern in 16 Zellen kann das Kippen nie enden.",
    "Reihenfolge egal (Standardregel)": "Experiment 2, Standardregel: kein Effekt; alle Reihenfolgen enden im selben Zustand (5 × 5, 200 Reihenfolgen).",
    "Gegenregel bricht die Reihenfolge": "Experiment 2 mit der Gegenregel (kein Teil des Modells): hier hängt der Endzustand von der Reihenfolge ab.",
    "99,6 % nicht rekurrent (L = 6)": "Experiment 3 auf dem 6 × 6-Gitter: nur etwa 0,4 % der stabilen Zustände sind rekurrent.",
    "Identität des 16 × 16-Haufens": "Experiment 4 auf dem 16 × 16-Gitter: das neutrale Element der Gruppe und die Probe e ⊕ c = c.",
    "Lawinen bei L = 64: verworfen": "Experiment 5 mit eingefrorenen Läufen auf dem 64 × 64-Gitter: der Anpassungstest verwirft das Potenzgesetz auf s = 10 bis 10 000.",
    "Lawinen bei L = 256: nicht verworfen": "Experiment 5 mit eingefrorenen Läufen auf dem 256 × 256-Gitter: der Test verwirft nicht; das belegt keinen festen Exponenten.",
    "Dichte aus drei Startdichten (L = 32)": "Experiment 6 auf dem 32 × 32-Gitter: aus Startdichte 0, 1,5 und 3 landet die Dichte nach 6 Körnern je Zelle im selben schmalen Band.",
}
DEFAULT_PRESET = next(iter(PRESETS))
