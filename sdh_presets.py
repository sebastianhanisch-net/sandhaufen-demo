"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Alle Regler der Seite stehen in SETTING_SPECS (Schlüssel = Schlüssel im Session State, Adressparameter = kurzer Name in der Adresszeile). Die Regler der
Experimente stehen im Hauptbereich bei ihrem Experiment, der Schnellstart und der Zufalls-Seed in der Seitenleiste."""

import random
from dataclasses import dataclass

import streamlit as st

import sdh_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None


SETTING_SPECS = {
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "e1_L": SettingSpec("e1l", int, C.E1_L_DEFAULT, C.E1_L_MIN, C.E1_L_MAX),
    "e1_start": SettingSpec("e1s", str, "max", options=tuple(C.E1_START)),
    "e1_stelle": SettingSpec("e1z", str, "mitte", options=tuple(C.E1_STELLE)),
    "e1_rand": SettingSpec("e1r", str, "offen", options=tuple(C.E1_RAND)),
    "e2_L": SettingSpec("e2l", int, C.E2_L_DEFAULT, C.E2_L_MIN, C.E2_L_MAX),
    "e2_regel": SettingSpec("e2r", str, "standard", options=tuple(C.E2_REGEL)),
    "e2_n": SettingSpec("e2n", int, C.E2_N_DEFAULT, C.E2_N_MIN, C.E2_N_MAX),
    "e3_L": SettingSpec("e3l", int, C.E3_L_DEFAULT, C.E3_L_MIN, C.E3_L_MAX),
    "e4_L": SettingSpec("e4l", int, C.E4_L_DEFAULT, C.E4_L_MIN, C.E4_L_MAX),
    "e5_quelle": SettingSpec("e5q", str, "fix128", options=tuple(C.E5_QUELLE)),
    "e5_lauf": SettingSpec("e5n", int, 1, C.E5_LAUF_MIN, C.E5_LAUF_MAX),
    "e5_fenster": SettingSpec("e5f", str, "10-10000", options=tuple(C.E5_FENSTER)),
    "e5_verfahren": SettingSpec("e5v", str, "ml", options=tuple(C.E5_VERFAHREN)),
    "e5_koerner": SettingSpec("e5k", int, C.E5_KOERNER_DEFAULT, C.E5_KOERNER_MIN, C.E5_KOERNER_MAX),
    "e6_L": SettingSpec("e6l", int, 64, options=C.E6_L),
    "e6_start": SettingSpec("e6s", str, "gleich", options=tuple(C.E6_START)),
}
PRESET_KEYS = {key: key for key in SETTING_SPECS}  # Schlüssel im Preset = Schlüssel im Session State


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def zulaessig(spec: SettingSpec, value) -> bool:
    """Liegt der Wert in den Grenzen bzw. unter den Optionen des Reglers?"""
    if spec.options is not None:
        return value in spec.options
    return (spec.lo is None or value >= spec.lo) and (spec.hi is None or value <= spec.hi)


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen; Zahlen auf die Reglergrenzen begrenzt, unbekannte Optionen ignoriert."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if spec.options is None:
                if spec.lo is not None:
                    value = max(spec.lo, value)
                if spec.hi is not None:
                    value = min(spec.hi, value)
            if zulaessig(spec, value):
                st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt nur die Regler, die vom Standard abweichen."""
    try:
        for state_key, value in values.items():
            spec = SETTING_SPECS[state_key]
            if value == spec.default:
                if spec.url_param in st.query_params:
                    del st.query_params[spec.url_param]
            else:
                st.query_params[spec.url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt jeden Regler: den Wert aus dem Preset oder, wenn das Preset nichts sagt, den Standard."""
    for state_key, spec in SETTING_SPECS.items():
        st.session_state[state_key] = C.PRESETS[name].get(state_key, spec.default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen Standardwert) mit dem Session State."""
    for name, preset in C.PRESETS.items():
        if all(st.session_state.get(state_key, spec.default) == preset.get(state_key, spec.default) for state_key, spec in SETTING_SPECS.items()):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden (setzt die Regler der Experimente):")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
