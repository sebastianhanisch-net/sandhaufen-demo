"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen; jedes Preset zeigt, was sein Name sagt (mit mindestens einem Fall ohne Effekt)."""

import pytest

import sdh_constants as C
import sdh_evaluation as ev
import sdh_presets as P
import sdh_tabellen as T


def test_every_preset_has_help_and_only_known_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.SETTING_SPECS), name  # ein Preset nennt nur die Abweichungen vom Standard
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_regler_bounds_or_options():
    for name, preset in C.PRESETS.items():
        for key, value in preset.items():
            assert P.zulaessig(P.SETTING_SPECS[key], value), (name, key, value)


def test_default_preset_equals_the_default_settings():
    assert C.PRESETS[C.DEFAULT_PRESET] == {} and C.DEFAULT_PRESET.startswith("Standard")
    spec_defaults = {k: s.default for k, s in P.SETTING_SPECS.items()}
    s = ev.Settings()
    assert s.seed == spec_defaults["seed_input"]
    for key, value in spec_defaults.items():
        if key != "seed_input":
            assert getattr(s, key) == value, key


def test_setting_specs_cover_every_preset_key_and_settings_field():
    assert set(P.PRESET_KEYS) == set(P.SETTING_SPECS)
    felder = set(ev.Settings.__dataclass_fields__) - {"seed"}
    assert felder == set(P.SETTING_SPECS) - {"seed_input"}


def test_url_parameter_sind_eindeutig():
    namen = [s.url_param for s in P.SETTING_SPECS.values()]
    assert len(namen) == len(set(namen))


def test_jedes_preset_unterscheidet_sich_von_jedem_anderen():
    werte = [tuple(sorted(p.items())) for p in C.PRESETS.values()]
    assert len(werte) == len(set(werte))


# ----------------------------------------------------------------------------- Jedes Preset zeigt, was sein Name sagt
def test_preset_standard_zeigt_zehn_kippungen_in_drei_runden():
    e = ev.rechne_e1(ev.Settings())
    assert (e.kippungen, e.runden, e.verlust) == (10, 3, 12)
    assert ev.verdict_e1(e)[0] == "success"


def test_preset_torus_endet_nie_wegen_49_koernern():
    e = ev.rechne_e1(ev.Settings(**{k: v for k, v in C.PRESETS["Torus: Maximalzustand + 1 Korn"].items()}))
    assert e.rand == "torus" and not e.endet and e.koerner_gesamt == 49 > C.TORUS_MAX_STABIL
    assert ev.verdict_e1(e)[0] == "warning"


def test_preset_reihenfolge_und_gegenregel_unterscheiden_sich_am_selben_zustand():
    st = C.PRESETS["Reihenfolge egal (Standardregel)"]
    ge = C.PRESETS["Gegenregel bricht die Reihenfolge"]
    assert {k: v for k, v in st.items() if k != "e2_regel"} == {k: v for k, v in ge.items() if k != "e2_regel"}
    e_st = ev.rechne_e2(ev.Settings(**st))
    e_ge = ev.rechne_e2(ev.Settings(**ge))
    assert e_st.abweichend == 0 and e_st.stichprobe_abweichend == 0
    assert e_ge.abweichend + e_ge.stichprobe_abweichend > 0


def test_preset_l6_nicht_rekurrent_anteil_stimmt_mit_dem_namen():
    e = ev.rechne_e3(ev.Settings(**C.PRESETS["99,6 % nicht rekurrent (L = 6)"]))
    assert e.L == 6 and 1 - e.rekurrent / e.stabil == pytest.approx(0.996, abs=0.0005)


def test_preset_identitaet_16_hat_alle_proben_bestanden():
    e = ev.rechne_e4(ev.Settings(**C.PRESETS["Identität des 16 × 16-Haufens"]))
    assert e.L == 16 and e.proben_ok == e.proben == C.E4_PROBEN


def test_presets_zu_lawinen_zeigen_verworfen_und_nicht_verworfen_wie_ihr_name():
    e64 = ev.rechne_e5(ev.Settings(**C.PRESETS["Lawinen bei L = 64: verworfen"]))
    e256 = ev.rechne_e5(ev.Settings(**C.PRESETS["Lawinen bei L = 256: nicht verworfen"]))
    assert (e64.L, e256.L) == (64, 256)
    assert ev.verdict_e5(e64)[0] == "warning" and e64.p < C.E5_P_VERWORFEN
    assert ev.verdict_e5(e256)[0] == "info" and e256.p >= C.E5_P_VERWORFEN and "nicht verworfen" in ev.verdict_e5(e256)[1]


def test_preset_dichte_l32_landet_im_band():
    e = ev.rechne_e6(ev.Settings(**C.PRESETS["Dichte aus drei Startdichten (L = 32)"]))
    assert e.L == 32
    d = list(e.endwerte.values())
    assert max(d) - min(d) < 0.15 and all(2.0 < x < 2.2 for x in d)  # Band, nie als Laufzeit- oder Seed-genaue Zahl
    assert T.dichte_zeitmittel(32)[0] == pytest.approx(2.0848, abs=1e-3)


def test_preset_namen_nennen_nur_belegte_zahlen():
    """Zahlen im Preset-Namen und in der Hilfe stehen auch in den Tabellen oder folgen aus der Rechnung."""
    assert "10 Kippungen in 3 Runden" in C.PRESET_HELP[C.DEFAULT_PRESET]
    assert "49 Körnern in 16 Zellen" in C.PRESET_HELP["Torus: Maximalzustand + 1 Korn"]
