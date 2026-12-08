"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: lädt app.py mit den Standardeinstellungen, klickt jeden Preset-Button, fährt jeden Regler an
seine Grenzen und jede Option und prüft, dass kein Python-Fehler auftritt (auch kein `StreamlitDuplicateElementId`: jedes `st.plotly_chart` hat einen eigenen key).

Die Laufzeit steht nicht in den Prüfungen (plattformabhängig): gemessen wird getrennt und in der README als Band genannt."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import sdh_constants as C
import sdh_presets as P

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
REGLER_ARTEN = ("slider", "number_input", "selectbox", "radio")


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(key)


def test_app_loads_without_exception_and_shows_every_verdict():
    at = _fresh_app()
    arten = [e.value for art in ("success", "info", "warning", "error") for e in getattr(at, art)]
    assert not at.error, [e.value for e in at.error]
    texte = " ".join(arten)
    for stichwort in ("Kippungen in", "Standardregel", "von 262 144", "e ⊕ c = c in", "Potenzgesetz auf s", "Aus den Startdichten"):
        assert stichwort in texte, stichwort


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_every_preset_click_does_not_raise_and_changes_something_visible(name):
    at = _fresh_app()
    vorher = [m.value for m in at.metric]
    at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
    assert not at.exception, (name, [str(e) for e in at.exception])
    assert not at.error, (name, [e.value for e in at.error])
    if name != C.DEFAULT_PRESET:
        assert [m.value for m in at.metric] != vorher or any(c.value for c in at.caption)  # Metriken ändern sich, oder das Preset betrifft nur Bild und Verdikt


def test_dice_button_sets_a_seed_inside_the_bounds_and_does_not_raise():
    at = _fresh_app()
    at.sidebar.button[-1].click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert 0 <= at.number_input(key="seed_input").value <= C.SEED_MAX


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [(s.key, s.min, s.max) for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for key, lo, hi in labels:
        for wert in (lo, hi):
            at = _fresh_app()
            regler = at.slider(key=key)
            if getattr(regler.proto, "disabled", False):  # ausgegraut (z. B. Körner bei eingefrorenen Läufen): den Zustand setzen, wie es das Preset auch tut
                at.session_state[key] = int(wert)
                at.run(timeout=TIMEOUT)
            else:
                regler.set_value(int(wert)).run(timeout=TIMEOUT)
            assert not at.exception, (key, wert, [str(e) for e in at.exception])
            assert not at.error, (key, wert, [e.value for e in at.error])


@pytest.mark.parametrize("key", [k for k, s in P.SETTING_SPECS.items() if s.options is not None])
def test_every_option_of_every_choice_does_not_raise(key):
    spec = P.SETTING_SPECS[key]
    for option in spec.options:
        if option in ("live64",):
            continue  # eigener Test unten (rechnet einige Sekunden)
        at = _fresh_app()
        _regler(at, key).set_value(option).run(timeout=TIMEOUT)
        assert not at.exception, (key, option, [str(e) for e in at.exception])
        assert not at.error, (key, option, [e.value for e in at.error])


def test_live_sources_at_the_grain_maximum_do_not_raise_and_report_their_sizes():
    for quelle in ("live32", "live64"):
        at = _fresh_app()
        _regler(at, "e5_quelle").set_value(quelle).run(timeout=TIMEOUT)
        assert not at.exception, (quelle, [str(e) for e in at.exception])
        _regler(at, "e5_koerner").set_value(C.E5_KOERNER_MAX).run(timeout=TIMEOUT)
        assert not at.exception, (quelle, [str(e) for e in at.exception])
        assert "(live)" in " ".join(e.value for art in ("info", "warning") for e in getattr(at, art))


def test_torus_hides_the_odometer_and_open_edge_shows_it():
    at = _fresh_app()
    assert "Wie oft jede Zelle gekippt ist" in " ".join(c.value for c in at.caption)
    _regler(at, "e1_rand").set_value("torus").run(timeout=TIMEOUT)
    assert not at.exception
    assert "Auf dem Torus gibt es kein Odometer" in " ".join(c.value for c in at.caption)
