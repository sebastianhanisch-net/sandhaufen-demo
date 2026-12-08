"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben.

Die Hervorhebung ist zustandslos (`aktives_preset` vergleicht jeden Regler aus SETTING_SPECS mit dem Preset). Der Test unten stellt
sicher, dass wirklich JEDER Regler der Seitenleiste dort steht: sonst bliebe das Preset trotz Änderung markiert."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import sdh_constants as C
import sdh_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio", "toggle", "checkbox", "text_input")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    """Button-Typ je Preset-Name (die Preset-Buttons der Seitenleiste)."""
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} steht nicht auf der Seite")


def _anderer_wert(regler, spec):
    """Ein Wert, der vom aktuellen abweicht und in den Grenzen bzw. Optionen liegt."""
    if spec.options is not None:
        return next(o for o in spec.options if o != regler.value)
    return spec.hi if regler.value != spec.hi else spec.lo


def test_presets_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)  # die ersten Buttons der Seitenleiste
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))  # das Stylesheet setzt an der Klasse des Containers an
    assert at.title[0].value


def test_beim_start_ist_genau_das_standard_preset_hervorgehoben():
    typen = _typen(_app())
    assert [name for name, typ in typen.items() if typ == "primary"] == [next(iter(C.PRESETS))]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_bleibt_es_im_naechsten_lauf(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    at.run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]


def test_jeder_regler_der_seite_steht_in_setting_specs_und_umgekehrt():
    at = _app()
    schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at, art) if w.key}
    assert schluessel == set(P.SETTING_SPECS), (sorted(schluessel - set(P.SETTING_SPECS)), sorted(set(P.SETTING_SPECS) - schluessel))
    assert {w.key for art in REGLER_ARTEN for w in getattr(at.sidebar, art) if w.key} == {"seed_input"}  # Seitenleiste: nur der Zufalls-Seed, dazu die Presets


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf(state_key):
    at = _app()
    spec = P.SETTING_SPECS[state_key]
    regler = _regler(at, state_key)
    if getattr(regler.proto, "disabled", False):  # ein ausgegrauter Regler (z. B. Körner bei eingefrorenen Läufen) ist für Menschen nicht zu bedienen: den Zustand setzen
        at.session_state[state_key] = _anderer_wert(regler, spec)
        at.run()
    else:
        regler.set_value(_anderer_wert(regler, spec)).run()
    assert not at.exception, [str(e) for e in at.exception]
    name = next(iter(C.PRESETS))
    assert _typen(at)[name] != "primary"  # das Standard-Preset ist nicht mehr hervorgehoben
    erwartet = [n for n, preset in C.PRESETS.items()  # hervorgehoben ist höchstens ein Preset, dessen Werte jetzt genau den Reglern entsprechen
                if all(at.session_state[k] == preset.get(k, s.default) for k, s in P.SETTING_SPECS.items())]
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == erwartet
    assert len(erwartet) <= 1
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert _typen(at)[name] == "primary"


def test_reihenfolge_der_abschnitte_und_mathematik_steht_zuletzt():
    at = _app()
    unter = [s.value for s in at.subheader]
    assert [u.split(":")[0] for u in unter[:6]] == [f"🔬 Experiment {k}" for k in range(1, 7)]
    assert unter[6] == "🚧 Wo die Annahmen enden"
    assert [e.label for e in at.expander][-1] == "📐 Mathematische Formulierung"
    labels = [e.label for e in at.expander]
    assert labels[0] == "💬 In einfachen Worten"
    assert next(l for l in labels if l.startswith("So funktioniert")) == "So funktioniert der Sandhaufen"
    assert labels.index("💬 In einfachen Worten") < labels.index("So funktioniert der Sandhaufen")


def test_jede_anzeigegleichung_hat_einen_eigenen_dollar_block():
    """Je Display-Gleichung ein $$-Block (sonst KaTeX-Fehler, nur im Browser sichtbar); Prozentzeichen in Formeln geschützt."""
    at = _app()
    text = "\n".join(m.value for m in at.expander[-1].markdown)
    assert text.count("$$") == 10  # fünf Anzeigegleichungen: Kippregel, Zahl der rekurrenten Zustände, mittlere Kippzahl, Verteilung, Abstand D
    for block in text.split("$$")[1::2]:
        assert "\n\n" not in block and "%" not in block.replace("\\%", "")  # keine Leerzeile im Block, kein ungeschütztes Prozentzeichen


def test_seite_nennt_modell_und_keine_beratung():
    at = _app()
    alles = " ".join(m.value for m in at.markdown)
    assert "reines Modell, keine Beratung" in alles and "erfundenen Gittern" in alles
