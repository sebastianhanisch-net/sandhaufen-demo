# Sandhaufen: Lawinen und Gruppe – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-sandhaufen-demo.streamlit.app/)** (Repo: `github.com/sebastianhanisch-net/sandhaufen-demo`)

Stück 6 von 8 der Linie **Zellularautomaten** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“ (Feld `dynamik`). Vorgänger ist der Waldbrand (Stück 5): dort stellt man
einen Parameter ein (die Kante 5 → 6 heißt `fix`), im Sandhaufen gibt es für die Dichte keinen Regler, die Körner kommen von außen und der Haufen findet seine mittlere Körnerzahl je Zelle selbst; Experiment 6 misst, wie weit.
Vehikel ist der **Abelian Sandpile** (Schwelle 4, vierer Nachbarschaft, offener Rand als Senke). Alles auf erfundenen Gittern, ein reines Modell, keine Beratung.

## Warum dieses Problem

Ein Haufen aus Körnern auf einem Gitter, ein Korn nach dem anderen: manchmal passiert nichts, manchmal kippt eine Lawine durch das ganze Gitter. Dieses Modell wird oft als Beispiel für „selbstorganisierte Kritikalität“ und für Potenzgesetze genannt.
**Kernfrage der Demo:** Was an ihm ist exakt nachrechenbar, und was lässt sich nur messen? Die Antwort teilt die Seite in zwei Hälften. **Exakt** (und hier nachgerechnet) sind die Unabhängigkeit des Endzustands von der Kippreihenfolge
(Satz von Dhar; hier an kleinen Fällen geprüft, nicht bewiesen), die Zahl der rekurrenten Zustände (eine Determinante, gleich einer Spannbaumzahl), die Gruppenstruktur und das **Mittel** der Lawinengröße. **Nur gemessen** ist die **Verteilung**
der Lawinengrößen: Ein Anpassungstest (parametrischer Bootstrap) verwirft das Potenzgesetz auf s = 10 bis 10 000 bei L = 64 und L = 128 und verwirft es bei L = 256 nicht (Schwelle p < 0,05; mit der bei Clauset, Shalizi und Newman vorgeschlagenen Schwelle 0,1 wären auch bei L = 256 zwei der drei Läufe verworfen); das belegt keinen festen Exponenten.

## Befunde und Korrekturen gegenüber dem Plan

Der Plan (`PLAN-06-sandhaufen.md`) nennt seine Zahlen ausdrücklich als Erwartung aus Vormessungen mit numpy-Zufallsgeneratoren. Hier ist alles mit SplitMix64 neu gemessen; die Abweichungen:

* **L = 256, Anpassungstest (Kernaussage, ändert den Wortlaut):** Der Plan nennt p = 0,40 (ein Zufalls-Seed). Gemessen mit drei Zufalls-Seeds: p = 0,055; 0,095; 0,86. **Nicht verworfen in allen drei Läufen, aber bei zweien knapp** (95 %-Punkt von D 0,0089 gegen D 0,0089 und 0,0083). Die Aussage lautet deshalb „bei L = 256 nicht verworfen“, nicht „passt“ und nicht „kein Potenzgesetz“. Die Seite nennt das p je Lauf.
* **L = 64 und 128:** im Fenster s = 10 bis 10 000 wie im Plan verworfen, in allen sechs Läufen mit Bootstrap-p ≤ 0,001 (kleinster Wert bei 1 000 Ziehungen); in anderen Fenstern nicht überall (bei L = 128 in 1 von 3 Läufen im Fenster 10 bis 100, in 2 von 3 bei 10 bis 1 000, in 0 von 3 bei 100 bis 1 000, siehe „Alle Fenster“). D bei L = 64: 0,058 bis 0,062 (Plan 0,0604 und 0,0595); bei L = 128: 0,0096 bis 0,0114 (Plan 0,0106).
* **Anzahl der Lawinen im Fenster:** Plan 28 163 (L = 64), 22 472 (L = 128), 10 233 (L = 256); gemessen 27 851 bis 28 132, 22 035 bis 22 595 und 10 301 bis 10 322. Das folgt aus dem anderen Zufallsgenerator, nicht aus einer geänderten Rechnung.
* **Exponent im festen Fenster s = 10 bis 1 000:** Plan 1,062 und 1,066 (L = 64), 1,074 (L = 128), 1,094 (L = 256); gemessen 1,064 bis 1,066, 1,074 bis 1,078 und 1,086 bis 1,088. Er steigt mit L; die Spannen der Läufe sind klein gegen den Unterschied zwischen L = 64 und 256.
* **Gebinnte Steigung, Regel von Stück 5:** Die vier Werte des Plans für [10, 100] (−1,03; −1,04; −1,05; −1,05) wurden an den Rohdaten der Vormessung mit dem hier gebauten Code einmal nachgerechnet und kommen exakt heraus (Rohdateien liegen außerhalb des Repos, deshalb nicht in der Suite). Mit den neuen Läufen: −1,01 bis −1,09 in [10, 100].
* **Reihenfolge:** 0 von 4 608 (Standardregel) und 929 von 4 608 (Gegenregel) wie im Plan; die 929 gelten für diese Definition der Gegenregel (ein Korn geht verloren, wenn sein Nachbar schon instabil ist). Die Zufallszustände sind anders zugeschnitten als im Plan (hier nur Zugaben, die eine Zelle auf 4 bringen: 3 × 3, 1 000 Zustände, 2 270 Zugaben, 0 und 134; 5 × 5, 300 Zustände, 1 863 Zugaben, 0 und 125; Plan: 6 779 und 1 221 Zugaben, 0 und 306 beziehungsweise 62): nicht vergleichbar, in beiden gilt Standardregel 0.
* **Torus:** Maximalzustand + 1 Korn (49 Körner) kehrt nach 5 Runden zu einem Zustand zurück (Periode 2), wie im Plan. Zufallszustände + 1 Korn, die eine Zelle instabil macht: unter 32 Körnern endete es in 349 von 349 Fällen (Plan 200 von 200), ab 32 Körnern in 36 von 51.
* **Dichte (Zeitmittel):** Plan 2,083; 2,105; 2,114; 2,120 für L = 32, 64, 128, 256; gemessen 2,085; 2,103; 2,114; 2,119. Sie steigt mit L.
* **Anteil rekurrenter Zustände in der Stichprobe:** Bei L = 4 und L = 6 liegt die eingefrorene Stichprobe (200 000 Zustände) um 2,5 und 2,7 Standardabweichungen über dem exakten Anteil (26 333 gegen 25 964 erwartet; 920 gegen 842). Eine Gegenprobe mit acht anderen Zufalls-Seeds (je 200 000 Zustände) zeigt keine Verschiebung (höchstens 2,0 Standardabweichungen, mal darüber, mal darunter); ein Zufall des festen Zufalls-Seeds, kein Fehler. Die Zahl steht so in der Tabelle und wird nirgends als Bestätigung des exakten Werts genannt; die exakte Zahl ist die Determinante.
* **Sonst keine Abweichung** von den Kernzahlen des Plans: Determinanten und Spannbaumzahlen, 100 352 und Z4 × Z112 × Z224, 59/72 und die exakten Mittel stimmen mit dem Plan überein.

## Modell

* **Regel:** L × L-Gitter, jede Zelle hält 0 bis 3 Körner (stabil). Eine Zelle mit mindestens 4 Körnern **kippt**: je ein Korn an die vier Nachbarn. **Offener Rand = Senke:** eine Randzelle verliert dabei ein Korn über den Rand, eine Ecke zwei.
* **Lawine:** Ein Korn auf eine gleichverteilt gezogene Zelle, dann alles Kippen bis zum Stillstand. Die **Größe s** ist die Zahl der Kippungen (nicht die Fläche, nicht die Zeit).
* **Rekurrent** heißt: nach genügend Zugaben immer wieder vorkommend (abgeschlossene Klasse der Markov-Kette „Korn zugeben, stabilisieren“); **transient** heißt: nie wieder erreichbar. Die rekurrenten Zustände bilden mit ⊕ (addieren, dann stabilisieren) eine
  endliche abelsche Gruppe. **Burning** (Dhar): Ein Zustand ist rekurrent genau dann, wenn nach Zugabe von je einem Korn je Kante zur Senke jede Zelle genau einmal kippt.
* **Stationär** heißt nach dem Einschwingen, verkürzt durch **Sammelzugabe** (Poisson-verteilt viele Körner je Zelle auf einmal; nach der abelschen Eigenschaft dasselbe wie Einzelzugabe).
* **Torus ohne Senke** (nur 4 × 4): Ränder verbunden, kein Korn geht verloren. Mehr als 3 Körner je Zelle (mehr als 48) sind nie stabil, das Kippen endet dann nie (Schubfach). Es gibt weder Burning noch eine Gruppe.
* Jede Aussage der Seite gilt für **offenen Rand, Schwelle 4, vierer Nachbarschaft**, soweit nichts anderes dabeisteht. Der 📐-Expander der App enthält die Formeln (Kippregel z′ = z − Δu mit Δ = 4I − A, |𝓡| = det Δ = τ(G_{L+1}), mittlere Kippzahl 1ᵀΔ⁻¹1/L², abgeschnittene Potenzverteilung, D, Bootstrap-p).

## Methodik

* **Kern** (`sdh_kern.py`): parallele Runden auf gestapelten Gittern (NumPy), eine zweite, naive Fassung in reinem Python und eine Fassung mit einzelnem Kippen in beliebiger Reihenfolge (für Experiment 2), dazu eine Fassung mit Polster für einzelne Körner auf großen Gittern und der Torus (Wiederkehr eines Zustands beweist „endet nie“ im Einzelfall).
* **Gruppe** (`sdh_gruppe.py`): ganzzahlige Determinante (Bareiss), Smith-Normalform, Burning, Identität e = stab(2c − stab(2c)) mit c dem Maximalzustand, Aufzählung der abgeschlossenen Klasse für L = 2 und 3.
* **Exakter Mittelwert** (`sdh_exakt.py`): (1/L²)·1ᵀ(4I − A)⁻¹1 über die Eigenzerlegung im Sinus-Basissystem (L ≤ 256 in Millisekunden), dazu exakte Brüche (L = 2: 1/2, L = 3: 59/72) und die Näherungsform c·(L+1)⁴/L² mit c ≈ 0,0351.
* **Anpassung** (`sdh_fit.py`): abgeschnittene diskrete Potenzverteilung, a per Maximum Likelihood auf einem Gitter (0,2 bis 3,0 in Schritten von 0,002), Kolmogorov-Smirnov-Abstand D, **parametrischer Bootstrap** (n Werte aus dem angepassten Modell, a neu anpassen, D neu messen; p = (1 + Zahl der Ziehungen mit D* ≥ D)/(B + 1), kleinster Wert 1/(B + 1)). Die feste Schwelle 1,36/√n des KS-Tests gilt nur für feste Parameter und ist hier zu milde; die Seite zeigt beide. „Verworfen“ heißt p < 0,05. Unabhängige Lawinen sind angenommen, nicht geprüft.
  Dazu die Steigung im gebinnten Log-Log-Histogramm mit der Regel des Waldbrand-Stücks (ganzzahlige Grenzen, 5 Bins je Dekade, Bin ab 5 Lawinen, mindestens 3 Bins); sie ist eine Angabe, kein Test.
* **Zufall:** SplitMix64 (`sdh_rng.py`, Kopie von `tools/templates/rng_splitmix64_exact.py`, Kopier-Test in `tests/test_zufall.py`), nie `hash()` oder numpy-Zufallsgeneratoren. Die Poisson-Schranken der Sammelzugabe sind mit `decimal` gerechnet (plattformunabhängig).
* **Eingefroren** (`sdh_tabellen.json`, Erzeuger `tools/sdh_make_tables.py`, Entscheidungskriterien K1 bis K6 stehen vor den Läufen im Kopf der Datei): alles, was länger als etwa 10 s rechnet (Läufe auf 64 × 64 bis 256 × 256, Aufzählungen, Torus-Serien). Neu rechnen: `python tools/sdh_make_tables.py --check` (schnelle Teile) beziehungsweise `--check --voll` (alles, einige Zehn Minuten).
* **Zufalls-Seeds:** die Läufe der Tabelle haben feste Zufalls-Seeds (L = 64: 7064, 7164, 7264; L = 128: 7128, 7228, 7328; L = 256: 7256, 7356, 7456), getrennt vom Zufalls-Seed der Seite (Standard 2026). Zählgröße der Lawine: Kippungen je Korn mit Lawine (s > 0). Einschwingen: 12 Körner je Zelle durch Sammelzugabe.

## Befunde (gemessen, keine Behauptungen)

Alle Tabellen werden in `tests/test_claims.py` aus `sdh_tabellen.json` gebildet und zeilenweise in dieser README gesucht; die schnellen Teile der Datei rechnet derselbe Test neu, die langen prüft `--check --voll`.

**Rekurrente Zustände nach Definition** (abgeschlossene Klasse der Markov-Kette, ohne Burning gezählt; genau eine abgeschlossene Klasse; Burning weicht in 0 Zuständen ab; gleich der Determinante und der Spannbaumzahl des (L+1) × (L+1)-Gittergraphen, `tests/test_oracle_sandhaufen.py`):

| Gitter | stabile Zustände | rekurrent | Anteil |
|---|---|---|---|
| 2 × 2 | 256 | 192 | 75,00 % |
| 3 × 3 | 262 144 | 100 352 | 38,28 % |

Weiter: 4 × 4: 557 568 000 von 4 294 967 296; 5 × 5: 32 565 539 635 200; 6 × 6: 19 872 369 301 840 986 112 von 4 722 366 482 869 645 213 696, also 99,6 % der stabilen Zustände **nicht** rekurrent (Anteil rekurrent 0,42 %). Die Spannbäume des 3 × 3-Gittergraphen (192) und des 4 × 4-Gittergraphen (100 352) sind durch Aufzählung aller Kantenmengen bestätigt.

**Gruppe, 3 × 3:** 100 352 Elemente, isomorph zu Z4 × Z112 × Z224 (Smith-Normalform von 4I − A); neutrales Element [[2, 1, 2], [1, 0, 1], [2, 1, 2]], e ⊕ c = c für alle 100 352 rekurrenten c; Zahl der Elemente mit „Ordnung teilt k“ für 15 Werte von k gleich der Formel aus der Gruppenstruktur. 2 × 2: Z8 × Z24.

**Reihenfolge** (erster, letzter und 20 zufällige Reihenfolgen; Fälle mit mehr als einem Endzustand; Satz von Dhar, hier nur geprüft):

| Zustände | Fälle (Zugaben) | Standardregel | Gegenregel |
|---|---|---|---|
| 3 × 3, Werte 2 und 3 | 4 608 | 0 | 929 |
| 3 × 3, Zufallszustände (je 1 000) | 2 270 | 0 | 134 |
| 5 × 5, Zufallszustände (je 300) | 1 863 | 0 | 125 |

(„Werte 2 und 3“: 512 Zustände × 9 Zugabestellen = 4 608 Fälle; die **929 von 4 608** der Gegenregel zeigen, dass die Prüfung kein zahnloser Test ist.)

**Torus 4 × 4 ohne Senke:** Maximalzustand + 1 Korn (49 Körner): endet nie, ein Zustand kehrt nach 5 Runden wieder (Periode 2). Zufallszustand + 1 Korn mit einer instabilen Zelle (400 Fälle): unter 32 Körnern endeten **349 von 349**, ab 32 Körnern 36 von 51. Gestreute Körner (je 400 Versuche, nur Fälle mit einer Zelle ab 4): 24 Körner 0 von 291 enden nie, 32 Körner 25 von 389, 40 Körner 395 von 400, 48 Körner 400 von 400. „Endet nie“ ist nur bewiesen, wo ein Zustand wiederkehrt oder mehr als 48 Körner im Gitter liegen. Dass unter 32 Körnern (weniger als die 32 Kanten) das Kippen immer endet und über 48 Körnern (2 · 32 − 16) nie, ist ein Satz von Björner, Lovász und Shor (1991; zitiert nach Agrawal u. a., arXiv:2501.06675); dazwischen hängt es von der Verteilung der Körner ab.

**Mittlere Kippzahl je Korn, stationär** (exakt gegen gemessen, Standardfehler aus 10 Blöcken; Einzelzugabe nach 12 Körnern je Zelle Einschwingen; jede Messung liegt innerhalb von 3 Standardfehlern des exakten Werts; 2 × 2: 1/2, 3 × 3: 59/72, aufgezählt über alle rekurrenten Zustände):

| Gitter | Körner | exakt | gemessen ± Standardfehler |
|---|---|---|---|
| 16 × 16 | 200 000 | 11,338 | 11,353 ± 0,011 |
| 32 × 32 | 150 000 | 40,580 | 40,616 ± 0,049 |
| 64 × 64 | 60 000 | 153,043 | 152,636 ± 0,538 |
| 128 × 128, Lauf 1 (Zufalls-Seed 7128) | 80 000 | 593,893 | 595,941 ± 1,456 |
| 128 × 128, Lauf 2 (Zufalls-Seed 7228) | 80 000 | 593,893 | 597,038 ± 1,615 |
| 128 × 128, Lauf 3 (Zufalls-Seed 7328) | 80 000 | 593,893 | 595,105 ± 2,540 |
| 256 × 256, Lauf 1 (Zufalls-Seed 7256) | 40 000 | 2339,298 | 2330,431 ± 29,051 |
| 256 × 256, Lauf 2 (Zufalls-Seed 7356) | 40 000 | 2339,298 | 2346,982 ± 42,072 |
| 256 × 256, Lauf 3 (Zufalls-Seed 7456) | 40 000 | 2339,298 | 2325,640 ± 36,003 |

Die Näherungsform c·(L+1)⁴/L² mit c = 0,0351 gibt nur die Form wieder (Näherung, nicht exakt). Das Mittel ist exakt; die Verteilung ist es nicht.

**Dichte** (Zeitmittel, 10 Blöcke): 2,046 (L = 16), 2,085 (32), 2,103 (64), 2,114 (128, Mittel der drei Läufe), 2,119 (256, Mittel der drei Läufe); sie **steigt mit L** (Standardfehler aus 10 Blöcken: 0,0015 bei L = 16, höchstens 0,0005 je Lauf bei L = 128 und 256; die drei Läufe liegen bei L = 128 zwischen 2,113 und 2,114, bei L = 256 zwischen 2,119 und 2,120). Für das unendliche Quadratgitter ist die mittlere Höhe bewiesen 25/8 bei Höhen 1 bis 4, also 17/8 = 2,125 bei 0 bis 3 Körnern (Poghosyan, Priezzhev, Ruelle, arXiv:1106.5453); die Demo bestimmt diesen Grenzwert nicht. Einzelaufnahmen nach 6 Körnern je Zelle aus den Startdichten 0, 1,5 und 3 liegen bei L = 64 zwischen 2,096 und 2,112, bei L = 32 zwischen 2,077 und 2,122, bei L = 16 zwischen 2,0 und 2,098: nur als Band.

**Lawinenverteilung** (Fenster s = 10 bis 10 000, abgeschnittene diskrete Potenzverteilung, parametrischer Bootstrap mit 1 000 Ziehungen, p < 0,05 heißt verworfen; „Lawinen“ = Körner mit s > 0; Unabhängigkeit der Lawinen angenommen, nicht geprüft):

| Gitter, Lauf | Lawinen | im Fenster | a | D | 95 %-Punkt von D | Bootstrap-p | Urteil |
|---|---|---|---|---|---|---|---|
| 64 × 64, Lauf 1 (Zufalls-Seed 7064) | 43 543 | 27 874 | 1,192 | 0,0615 | 0,0054 | p ≤ 0,001 | verworfen |
| 64 × 64, Lauf 2 (Zufalls-Seed 7164) | 43 844 | 28 132 | 1,198 | 0,0578 | 0,0055 | p ≤ 0,001 | verworfen |
| 64 × 64, Lauf 3 (Zufalls-Seed 7264) | 43 684 | 27 851 | 1,194 | 0,0590 | 0,0055 | p ≤ 0,001 | verworfen |
| 128 × 128, Lauf 1 (Zufalls-Seed 7128) | 35 379 | 22 595 | 1,094 | 0,0110 | 0,0061 | p ≤ 0,001 | verworfen |
| 128 × 128, Lauf 2 (Zufalls-Seed 7228) | 34 940 | 22 035 | 1,094 | 0,0114 | 0,0059 | p ≤ 0,001 | verworfen |
| 128 × 128, Lauf 3 (Zufalls-Seed 7328) | 35 351 | 22 412 | 1,096 | 0,0096 | 0,0060 | p ≤ 0,001 | verworfen |
| 256 × 256, Lauf 1 (Zufalls-Seed 7256) | 17 682 | 10 301 | 1,098 | 0,0089 | 0,0089 | p = 0,055 | nicht verworfen |
| 256 × 256, Lauf 2 (Zufalls-Seed 7356) | 17 803 | 10 319 | 1,098 | 0,0083 | 0,0089 | p = 0,095 | nicht verworfen |
| 256 × 256, Lauf 3 (Zufalls-Seed 7456) | 17 753 | 10 322 | 1,094 | 0,0047 | 0,0088 | p = 0,86 | nicht verworfen |

Die feste Schwelle 1,36/√n des KS-Tests liegt bei L = 64 bei 0,0081, bei L = 128 bei 0,0090 bis 0,0092 und bei L = 256 bei 0,0134; der 95 %-Punkt von D nach Neuanpassung liegt jeweils darunter (0,0054 bis 0,0055; 0,0059 bis 0,0061; 0,0088 bis 0,0089).
Die feste Schwelle ist also zu milde, weil a aus denselben Daten stammt; bei L = 128 liegt D in Lauf 3 (0,0096) nur knapp über ihr. Grundlage der Aussagen ist der Anpassungstest nach Neuanpassung.

**Alle Fenster** (je drei Läufe; „verworfen“ heißt Bootstrap-p < 0,05; kleinstes mögliches p bei 1 000 Ziehungen 0,001; a = Exponent der Maximum-Likelihood-Anpassung im Fenster):

| Gitter | Fenster s | verworfen | Bootstrap-p | a |
|---|---|---|---|---|
| 64 × 64 | 10 bis 100 | 0 von 3 | 0,294 bis 0,372 | 1,024 bis 1,040 |
| 64 × 64 | 100 bis 1 000 | 0 von 3 | 0,213 bis 0,958 | 1,090 bis 1,102 |
| 64 × 64 | 1 000 bis 10 000 | 3 von 3 | 0,001 bis 0,001 | 2,092 bis 2,162 |
| 64 × 64 | 10 bis 1 000 | 3 von 3 | 0,001 bis 0,029 | 1,064 bis 1,066 |
| 64 × 64 | 10 bis 10 000 | 3 von 3 | 0,001 bis 0,001 | 1,192 bis 1,198 |
| 128 × 128 | 10 bis 100 | 1 von 3 | 0,009 bis 0,777 | 1,038 bis 1,066 |
| 128 × 128 | 100 bis 1 000 | 0 von 3 | 0,099 bis 0,712 | 1,080 bis 1,120 |
| 128 × 128 | 1 000 bis 10 000 | 3 von 3 | 0,001 bis 0,010 | 1,192 bis 1,212 |
| 128 × 128 | 10 bis 1 000 | 2 von 3 | 0,011 bis 0,189 | 1,074 bis 1,078 |
| 128 × 128 | 10 bis 10 000 | 3 von 3 | 0,001 bis 0,001 | 1,094 bis 1,096 |
| 256 × 256 | 10 bis 100 | 0 von 3 | 0,202 bis 0,887 | 1,054 bis 1,092 |
| 256 × 256 | 100 bis 1 000 | 0 von 3 | 0,235 bis 0,725 | 1,096 bis 1,158 |
| 256 × 256 | 1 000 bis 10 000 | 1 von 3 | 0,021 bis 0,515 | 1,098 bis 1,112 |
| 256 × 256 | 10 bis 1 000 | 0 von 3 | 0,051 bis 0,916 | 1,086 bis 1,088 |
| 256 × 256 | 10 bis 10 000 | 0 von 3 | 0,055 bis 0,857 | 1,094 bis 1,098 |

Der Exponent hängt vom Fenster und von L ab; ein einzelner Exponent wird nirgends genannt. Bei L = 64 wird das Potenzgesetz in den Fenstern 10 bis 1 000, 1 000 bis 10 000 und 10 bis 10 000 in allen Läufen verworfen, in 10 bis 100 und 100 bis 1 000 in keinem;
bei L = 256 in einem von fünf Fenstern in einem Lauf (1 000 bis 10 000, p = 0,021). Das heißt nicht, dass bei L = 256 ein Potenzgesetz gilt, nur dass der Test es hier nicht verwirft. Jedes p stammt aus 1 000 Ziehungen und ist bei fünf Fenstern und drei Läufen je Gitter nicht für mehrfaches Testen korrigiert.

**Abweichungen von Clauset, Shalizi und Newman** (arXiv:0706.1062): Dort wird die untere Grenze aus den Daten geschätzt, die Verteilung hat keine obere Grenze, und das Potenzgesetz gilt schon bei p ≤ 0,1 als verworfen. Hier stehen feste Fenster mit oberer Grenze und die Schwelle p < 0,05. Mit p ≤ 0,1 wäre bei L = 256 auf s = 10 bis 10 000 in 2 von 3 Läufen verworfen (p = 0,055 und 0,095) und auf 10 bis 1 000 in 1 von 3, bei L = 128 auf 100 bis 1 000 in 1 von 3 (statt 0).

## Ehrliche Grenzen

* **Offener Rand, Schwelle 4, vierer Nachbarschaft, ein Korn je Schritt an eine gleichverteilte Zelle.** Andere Schwellen und Nachbarschaften, Zugabe während einer Lawine und andere Verteilungen der Zugabestelle sind nicht gemessen.
* **Gitter bis 256 × 256.** Auf dem größten Fenster (s = 10 bis 10 000) wird das Potenzgesetz bei L = 64 und 128 in allen drei Läufen verworfen, bei L = 256 in keinem (die Zahl der Lawinen im Fenster sinkt dabei von rund 27 900 auf rund 10 300). Über alle Fenster wächst der nicht verworfene Bereich nicht gleichmäßig mit L: In keinem Lauf verworfen sind bei L = 64 zwei, bei L = 128 eines und bei L = 256 vier der fünf Fenster. L = 512 und größer ist nicht gemessen. „Nicht verworfen“ bei L = 256 ist kein Beleg für ein Potenzgesetz und nicht für einen festen Exponenten (zwei der drei p liegen unter 0,1).
* **Unabhängigkeit der Lawinen** im Anpassungstest ist angenommen; aufeinanderfolgende Lawinen sind nicht unabhängig, geprüft ist das nicht.
* **Satz von Dhar** (Reihenfolge-Unabhängigkeit; Beweis bei Holroyd u. a., Lemma 2.2) ist hier an kleinen Fällen **geprüft, nicht bewiesen**; ebenso die Gruppenstruktur (elementweise nur für 2 × 2 und 3 × 3, sonst über die Smith-Normalform).
* **Rekurrenz-Anteil** nur bis L = 6 gerechnet; die Demo bestimmt die Dichte für L → ∞ nicht (bewiesen ist 17/8, siehe Befunde zur Dichte); Torus nur 4 × 4.
* **Modell, nicht Sand:** Aussagen über echte Sandhaufen, Lawinen, Waldbrände, Erdbeben oder Staus folgen aus keinem Experiment hier. Ob echte körnige Stoffe selbstorganisierte Kritikalität zeigen, scheint von der Kornform abzuhängen; Haufen aus langkörnigem Reis zeigen sie (Frette u. a. 1996, zitiert nach Dhar, arXiv:cond-mat/9909009).
* **Literatur.** Gelesen: Dhar, „Studying Self-Organized Criticality with Exactly Solved Models“ (arXiv:cond-mat/9909009); Holroyd u. a., „Chip-Firing and Rotor-Routing on Directed Graphs“ (arXiv:0801.3306: abelsche Eigenschaft, Burning, Matrix-Baum-Satz); Poghosyan, Priezzhev, Ruelle (arXiv:1106.5453); Clauset, Shalizi, Newman (arXiv:0706.1062); die Sätze zum Chip-Firing in Agrawal u. a. (arXiv:2501.06675). Bak, Tang, Wiesenfeld 1987, Dhar 1990, Frette u. a. 1996 und Björner, Lovász, Shor 1991 sind nur nach diesen Arbeiten zitiert.
* Idee, Modell, Code und Erklärtexte sind KI-gestützt entstanden; die Prüfung ist automatisiert, dazu Stichproben.

## Verifikation

**270 Tests** (`python -m pytest tests -q`), Kern gegen Handrechnung, naive Zweitfassung und Aufzählung:

- **Kern** (`tests/test_kern.py`): Handbeispiel (3 × 3 mit lauter 3en, ein Korn in die Mitte: 10 Kippungen in 3 Runden, 12 Körner verloren, Endzustand [[1,3,1],[3,0,3],[1,3,1]]), parallele Runden gegen einzelnes Kippen und gegen eine naive Zweitfassung, alle Kippfolgen eines Falls, alle 256 Zustände von 2 × 2 mit zwei Körnern in beiden Reihenfolgen, Δ·Odometer-Gleichung, Fassung mit Polster gegen gestapelte Fassung, Sammelzugabe gegen Einzelzugabe, Torus; Zweig-Test: die Gegenregel ändert mindestens einmal das Ergebnis.
- **Orakel** (`tests/test_oracle_sandhaufen.py`): rekurrent durch Aufzählung der abgeschlossenen Klasse (L = 2, 3) gegen Burning, Determinante (Bareiss, Eigenwertprodukt, exakte Brüche) und Spannbaumzahl (Kirchhoff und Aufzählung aller Kantenmengen); mittlere Kippzahl als exakter Bruch gegen Aufzählung aller rekurrenten Zustände und gegen scipy; Ordnung jedes Elements gegen die Smith-Normalform; Burning-Anteil an Zufallsstichproben.
- **Anpassung** (`tests/test_fit.py`): Mini-Fälle von Hand, ein gezogenes Potenzgesetz wird nicht verworfen und a kommt zurück, ein Abschnitt im Gesetz wird verworfen, die feste Schwelle ist zu milde, weniger als 30 Lawinen im Fenster: keine Aussage.
- **Verdikte** (`tests/test_verdicts.py`): jeder Zweig und jede genannte Zahl an von Hand gesetzten Werten, dazu jede Reglerstellung der Experimente 1, 3 und 4.
- **Zufall** (`tests/test_zufall.py`): SplitMix64 bitgleich zur Vorlage, Blockziehung gleich Einzelziehung, Poisson-Schranken mit exakten Brüchen.
- **Randfälle** (`tests/test_edge_cases.py`): 1 × 1 (Z4), 2 × 2, stabiler Zustand, hoher Haufen auf einer Zelle, null Körner, Grenzen inklusive.
- **Presets** (`tests/test_presets.py`): vollständig, Werte innerhalb der Reglergrenzen, Standard-Preset gleich Standardeinstellung, jedes Preset zeigt, was sein Name sagt (mit Fällen ohne Effekt: Standardregel, Lawine ohne Kippen).
- **Oberfläche:** AppTest-Rauchtest (`tests/test_app.py`: jedes Preset, jeder Regler am Minimum und Maximum, jede Option, Live-Quellen am Körner-Maximum), Layout (`tests/test_layout.py`: Schnellstart oben in der Seitenleiste, fester Kopf, aktives Preset hervorgehoben; jede Reglerstellung hebt die Markierung auf), Footer (`tests/test_footer.py`), Laufzeit-Importe, `modul_frisch`.
- **Zahlen** (`tests/test_claims.py`): jede Zahl der README aus der Datei, die schnellen Teile der Datei neu gerechnet, Kontrolle der ganzen Rechenkette an kurzen Läufen.
- **Nicht in der Suite:** `python tools/sdh_make_tables.py --check --voll` (Neurechnung der langen Läufe und Vergleich mit der Datei).

Laufzeiten (lokal, ein Kern, je drei Wiederholungen am 2026-12-08 gemessen, nur als Band, nie als Schwelle): Experiment 5 live L = 32 mit 10 000 Körnern 2,3 bis 2,5 s, L = 64 mit 4 000 Körnern 2,5 bis 3,0 s; Experiment 6, L = 64: 3,1 bis 3,3 s; die Experimente 1 bis 4 mit ihren Standardeinstellungen unter 0,5 s (größere Einstellungen von 1 bis 4 nicht gemessen); die Grenze von 10 s auf Streamlit Cloud ist mit einem Cloud-Faktor 2 bis 3 (Annahme) nicht gemessen.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: sechs Experimente mit Verdikt, „Wo die Annahmen enden“, Mathematik |
| `modul_frisch.py` | lädt nach einem Update veraltete Hilfsmodule neu (Streamlit Cloud) |
| `requirements-dev.txt` | Laufzeit plus pytest und scipy (nur für Gegenproben) |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt): streamlit, numpy, plotly |
| `sdh_constants.py` | Regler-Grenzen, Optionen, Farben, Presets |
| `sdh_evaluation.py` | Rechnung und Verdikte der sechs Experimente (reine Funktionen) |
| `sdh_exakt.py` | exaktes mittleres Kippen (Eigenzerlegung, Brüche, Näherungsform) |
| `sdh_fit.py` | Anpassung: Binning, Maximum Likelihood, Kolmogorov-Smirnov, Bootstrap |
| `sdh_gruppe.py` | Determinante, Smith-Normalform, Burning, Identität, Aufzählung der Klasse |
| `sdh_kern.py` | Kippen: Runden, einzelne Reihenfolge, Polster, Torus |
| `sdh_lauf.py` | Sammelzugabe, Einschwingen, stationäre Läufe, Zufallszustände |
| `sdh_layout.py` | Fester Kopf (Stylesheet) |
| `sdh_presets.py` | Permalink, Presets (Schnellstart in der Seitenleiste, aktives Preset hervorgehoben), Zufalls-Seed-Button |
| `sdh_rng.py` | SplitMix64 (Kopie der Vorlage) |
| `sdh_tabellen.json` | eingefrorene Tabellen (Erzeuger: `tools/sdh_make_tables.py`) |
| `sdh_tabellen.py` | Zugriff auf die Tabellen |
| `sdh_visualization.py` | Plotly-Abbildungen (Gitter mit Zahlen, Runden-Abspielen, Odometer, Log-Log, Dichte) |
| `sdh_zufall.py` | Blockziehungen aus SplitMix64 (gleichverteilt, ganze Zahlen, Poisson) |
| `tools/sdh_make_tables.py` | Erzeuger und Prüfer der Tabellen (Entscheidungskriterien im Kopf) |
| `tests/` | Tests (siehe Verifikation) |

## Bewusst nicht umgesetzt

* Zugabe während einer Lawine, andere Schwellen und Nachbarschaften, L = 512 und größer, Torus über 4 × 4: nicht gemessen, nicht gezeigt.
* Ein Vergleich der Exponenten mit der Literatur und eine Aussage über „den“ Exponenten: der Test ist das Ergebnis, nicht ein Wert.
* Ein Regler für die Dichte: die Körner kommen von außen, die Dichte stellt sich selbst ein (Experiment 6).
* Scipy im Laufzeitcode: die Rechnung braucht nur NumPy; scipy steht nur in den Tests.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
