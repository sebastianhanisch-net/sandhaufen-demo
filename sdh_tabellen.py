"""Zugriff auf die eingefrorenen Tabellen `sdh_tabellen.json` (Erzeuger: `tools/sdh_make_tables.py`, Kriterien vorab im Skriptkopf).

Eingefroren ist, was länger als wenige Sekunden rechnen würde: Läufe mit Lawinen auf 64 x 64 bis 256 x 256, Aufzählungen aller Zustände und Reihenfolgen,
Torus-Serien. `tests/test_claims.py` rechnet jeden Teil, der unter etwa 10 s bleibt, neu nach."""

import json
from functools import lru_cache
from pathlib import Path

DATEI = Path(__file__).resolve().parent / "sdh_tabellen.json"


@lru_cache(maxsize=1)
def tabellen() -> dict:
    return json.loads(DATEI.read_text(encoding="utf-8"))


def lauf(L: int, nr: int) -> dict:
    """Ein eingefrorener Lawinenlauf (L = 64, 128, 256; nr = 1 bis 3)."""
    return tabellen()["lawinen"][str(L)][str(nr)]


def laeufe(L: int) -> list[dict]:
    return [tabellen()["lawinen"][str(L)][str(k)] for k in (1, 2, 3)]


def dichte_zeitmittel(L: int) -> tuple[float, float, int]:
    """Zeitmittel der Dichte (10 Blöcke): Mittel, Spanne der Standardfehler (größter), Zahl der Läufe. L = 16, 32, 64 aus den Dichteläufen, 128 und 256 aus den
    Lawinenläufen (Mittel über die drei Läufe)."""
    t = tabellen()
    if str(L) in t["dichte"]["zeitmittel"]:
        z = t["dichte"]["zeitmittel"][str(L)]
        return z["dichte"], z["dichte_se"], 1
    ls = laeufe(L)
    return sum(x["dichte"] for x in ls) / len(ls), max(x["dichte_se"] for x in ls), len(ls)
