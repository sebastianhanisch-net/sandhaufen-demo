"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben.

Gitter sind Heatmaps mit diskreter Farbskala und Farbleiste, die die Werte nennt (0, 1, 2, 3, ab 4 = instabil); bei kleinen Gittern steht die Zahl zusätzlich in
jeder Zelle, damit nichts nur an der Farbe hängt."""

import numpy as np
import plotly.graph_objects as go

import sdh_constants as C

TEXT_BIS = 16  # bis zu dieser Kantenlänge steht die Zahl in jeder Zelle


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.2), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _skala():
    """Diskrete Farbskala: fünf gleich breite Stufen für 0, 1, 2, 3 und ab 4."""
    stufen = []
    for k, farbe in enumerate(C.FARBEN_ZUSTAND):
        stufen += [[k / 5, farbe], [(k + 1) / 5, farbe]]
    return stufen


def _farbleiste(titel="Körner"):
    return dict(title=dict(text=titel, side="top"), tickmode="array", tickvals=[0.4, 1.2, 2.0, 2.8, 3.6], ticktext=["0", "1", "2", "3", "ab 4: kippt"], len=0.9)


def heatmap_gitter(z, text: bool | None = None, name="Zustand"):
    """Eine Heatmap-Spur für ein Zustandsgitter (Werte 0 bis 3, instabile ab 4 orange)."""
    z = np.asarray(z)
    L = z.shape[0]
    zeigen = (L <= TEXT_BIS) if text is None else text
    farbwert = np.minimum(z, 4) * 0.8 + 0.4
    kw = dict(z=farbwert, zmin=0, zmax=4, colorscale=_skala(), showscale=True, colorbar=_farbleiste(), xgap=1 if L <= TEXT_BIS else 0, ygap=1 if L <= TEXT_BIS else 0,
              hovertemplate="Zeile %{y}, Spalte %{x}: %{customdata} Körner<extra></extra>", customdata=z, name=name)
    if zeigen:
        kw.update(text=z.astype(int).astype(str), texttemplate="%{text}", textfont=dict(size=14 if L <= 8 else 11))
    return go.Heatmap(**kw)


def fig_gitter(z, titel="", height=None):
    z = np.asarray(z)
    L = z.shape[0]
    fig = go.Figure(heatmap_gitter(z))
    fig.update_yaxes(autorange="reversed", scaleanchor="x", showticklabels=L <= TEXT_BIS, title_text="Zeile")
    fig.update_xaxes(showticklabels=L <= TEXT_BIS, title_text="Spalte", constrain="domain")
    fig.update_layout(title=dict(text=titel, font=dict(size=14)))
    return _base(fig, height or (420 if L <= TEXT_BIS else 460))


def fig_lawine_runden(zustaende, titel="Zustand nach jeder Runde"):
    """Abspielbare Runden (Plotly-Frames im Browser): Index 0 = nach Zugabe des Korns, dann nach jeder Runde."""
    zs = [np.asarray(z) for z in zustaende]
    fig = go.Figure(heatmap_gitter(zs[0]))
    L = zs[0].shape[0]
    frames = []
    for r, z in enumerate(zs):
        fb = np.minimum(z, 4) * 0.8 + 0.4
        frames.append(go.Frame(name=str(r), data=[go.Heatmap(z=fb, text=z.astype(int).astype(str), customdata=z)], layout=go.Layout(title=dict(text=f"Nach Runde {r}" if r else "Nach Zugabe des Korns (Runde 0)"))))
    fig.frames = frames
    schritte = [dict(method="animate", label=str(r), args=[[str(r)], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))]) for r in range(len(zs))]
    fig.update_layout(
        sliders=[dict(active=0, steps=schritte, currentvalue=dict(prefix="Runde: "), pad=dict(t=40))],
        updatemenus=[dict(type="buttons", showactive=False, x=0.0, y=-0.02, xanchor="left", yanchor="top",
                          buttons=[dict(label="▶ Abspielen", method="animate", args=[None, dict(frame=dict(duration=700, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
                                   dict(label="⏸ Pause", method="animate", args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False), transition=dict(duration=0))])])],
        title=dict(text="Nach Zugabe des Korns (Runde 0)", font=dict(size=14)),
    )
    fig.update_yaxes(autorange="reversed", scaleanchor="x", showticklabels=L <= TEXT_BIS, title_text="Zeile")
    fig.update_xaxes(showticklabels=L <= TEXT_BIS, title_text="Spalte", constrain="domain")
    return _base(fig, 520)


def fig_odometer(odo, titel="Kippungen je Zelle"):
    odo = np.asarray(odo)
    L = odo.shape[0]
    kw = dict(z=odo, colorscale="Blues", colorbar=dict(title=dict(text="Kippungen", side="top"), len=0.9), xgap=1, ygap=1, hovertemplate="Zeile %{y}, Spalte %{x}: %{z} Kippungen<extra></extra>")
    if L <= TEXT_BIS:
        kw.update(text=odo.astype(int).astype(str), texttemplate="%{text}", textfont=dict(size=14 if L <= 8 else 11))
    fig = go.Figure(go.Heatmap(**kw))
    fig.update_yaxes(autorange="reversed", scaleanchor="x", showticklabels=L <= TEXT_BIS, title_text="Zeile")
    fig.update_xaxes(showticklabels=L <= TEXT_BIS, title_text="Spalte", constrain="domain")
    fig.update_layout(title=dict(text=titel, font=dict(size=14)))
    return _base(fig, 420)


def fig_loglog(mitten, dichte, zahl, fit=None, titel=""):
    """Log-Log-Histogramm der Lawinengrößen (Regel des Waldbrand-Stücks: Bin zählt ab 5 Lawinen, die anderen sind hohl) mit optionaler Anpassung.
    fit: dict(lo, hi, n, a) für die Gerade p(s) ~ s^-a im Fenster, skaliert auf die Zahl der Lawinen im Fenster."""
    mitten = np.asarray(mitten, dtype=float)
    dichte = np.asarray(dichte, dtype=float)
    zahl = np.asarray(zahl)
    gut = (zahl >= 5) & (dichte > 0)
    schwach = (zahl > 0) & (zahl < 5)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=mitten[gut], y=dichte[gut], mode="markers", marker=dict(color=C.COLOR_LINE, size=8), name="Bins ab 5 Lawinen",
                             hovertemplate="s ≈ %{x:.0f}: %{y:.3g} je Größe<extra></extra>"))
    if schwach.any():
        fig.add_trace(go.Scatter(x=mitten[schwach], y=dichte[schwach], mode="markers", marker=dict(color="rgba(0,0,0,0)", line=dict(color=C.COLOR_GRAU, width=1.5), size=8),
                                 name="Bins mit weniger als 5 Lawinen (zählen nicht)", hovertemplate="s ≈ %{x:.0f}: %{y:.3g} je Größe<extra></extra>"))
    if fit is not None and fit.get("a") is not None:
        ks = np.arange(fit["lo"], fit["hi"] + 1, dtype=float)
        w = ks ** (-fit["a"])
        kurve = fit["n"] * w / w.sum()
        fig.add_trace(go.Scatter(x=ks, y=kurve, mode="lines", line=dict(color=C.COLOR_FIT, width=3), name=f"Anpassung s^−{fit['a']:.3f} im Fenster".replace(".", ","),
                                 hovertemplate="s = %{x:.0f}: %{y:.3g}<extra></extra>"))
    fig.update_xaxes(type="log", title_text="Größe s einer Lawine (Kippungen)")
    fig.update_yaxes(type="log", title_text="Lawinen je Größe (Dichte)")
    fig.update_layout(title=dict(text=titel, font=dict(size=14)))
    return _base(fig, 420)


def fig_dichte(spuren: dict, schritt: float, namen: dict):
    """Dichte (mittlere Körner je Zelle) gegen die zugegebenen Körner je Zelle, je Startdichte eine Linie."""
    fig = go.Figure()
    farben = ["#6aa8a0", C.COLOR_LINE, C.COLOR_FIT]
    for k, (start, spur) in enumerate(spuren.items()):
        xs = [i * schritt for i in range(len(spur))]
        fig.add_trace(go.Scatter(x=xs, y=spur, mode="lines", line=dict(width=3, color=farben[k % 3]), name=f"Start {namen[start].split(' ')[0]}",
                                 hovertemplate="%{x:.2f} Körner je Zelle: Dichte %{y:.3f}<extra></extra>"))
    fig.update_xaxes(title_text="zugegebene Körner je Zelle")
    fig.update_yaxes(title_text="mittlere Körner je Zelle (Dichte)", range=[0, 3.2])
    return _base(fig, 360)
