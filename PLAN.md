# growlm: ein Autocomplete-Modell, das sich selbst baut

Ein kleines Python-Autocomplete-Sprachmodell startet als winziger Keim und wächst während des Trainings. Es wächst
genau dort, wo es nicht weiterkommt. Jede neue Neuronengruppe bekommt eine **Geburtsurkunde**: wann, wo und an welchen
Beispielen sie entstanden ist. Beim Pruning bekommt sie eine **Sterbeurkunde**. Am Ende kann man nachlesen, welche Teile
des Netzes zum Beispiel für Schleifen entstanden sind.

Zeitaufteilung: 70 % Architektur, Training und Dokumentation, 30 % Verifikation.

## Abgrenzung (Recherche vom 22.12.2026)

- Wachsende LMs gibt es (Staged Training, Stacking, MSG, LiGO, HyperCloning, DAMG 12/2026). Dort wächst das Modell
  nach festem Zeitplan, in ganzen Layern oder Breiten, und das Ziel ist gesparte Rechenzeit.
- Wachstum auf Neuronenebene gibt es (Cascade-Correlation, GradMax, SENN, NORACL), aber nur an Bildern oder kleinen
  Netzen getestet.
- Neu hier: ein Sprachmodell, das an eigenen Plateaus wächst. Es hat Geburtsurkunden pro Neuronengruppe, die als
  Werkzeug zum Verstehen dienen, und lernt über ein Code-Curriculum.

## Architektur

- Decoder-only Transformer: Pre-Norm (RMSNorm), RoPE, SwiGLU-MLP, gebundene Embeddings.
- **Feste Breite** `d_model`. Neuronen, Heads und Layer wachsen. Das Embedding wächst nicht mit.
- **Reservieren und ausschneiden:** Die Gewichte sind für die Maximalgröße angelegt. Gerechnet wird nur auf dem aktiven
  Ausschnitt `W[:k]`, dadurch bleibt das Training am Anfang billig. Neue Einheiten hängen hinten an. Beim Pruning wird neu
  sortiert, die IDs bleiben erhalten.
- **Funktionserhaltendes Wachsen:** Neue Einheiten haben Ausgangsgewichte = 0. Im Moment der Geburt ändert sich die
  Ausgabe nicht.
  - MLP-Neuronen: in Gruppen zu 8.
  - Attention-Heads: einzeln.
  - Layer: werden leer eingefügt (0 Heads, 0 Neuronen), das ist exakt die Identität. Danach füllt sie das Breitenwachstum.
- Obergrenze ca. 150M Parameter. Das ist die Grenze, nicht das Ziel.
- Tokenizer: StarCoder (49k), damit wir direkt gegen `tiny_starcoder_py` vergleichen können.

## Entscheider

- **Wann:** Der Loss sinkt über `patience` (500) Schritte um weniger als `min_rel_improve` (1 %). Davor gibt es eine
  Aufwärmphase, nach jedem Wachstum 300 Schritte Pause.
- **Wo:** Pro Layer wird der „Druck“ gemessen: der größte Singulärwert von Gradient × Aktivierung (GradMax-Score).
  - Der Layer mit dem höchsten Druck bekommt Neuronen oder einen Head.
  - Bringt Breitenwachstum zweimal nichts, wird ein Layer eingefügt.
- **Wie:** Ausgangsgewichte 0, Eingangsgewichte klein und zufällig. Die GradMax-Initialisierung kommt optional später.

## Geburts- und Sterbeurkunden

- **Geburt:** ID, Schritt, Layer, Typ, Curriculum-Stufe, Loss, Druckwerte und die 5 Beispiele mit dem höchsten Loss
  zum Zeitpunkt der Geburt.
- **Lebenslauf:** Bei jedem Checkpoint wird gespeichert, wie stark jede Gruppe pro Aufgabentyp feuert.
- **Tod:** Am Ende jeder Stufe fliegen Gruppen mit kleinem Beitrag raus. Dabei werden Schritt, Grund und letzter
  Lebenslauf festgehalten.

## Curriculum

1. Zeichenketten kopieren und umdrehen (generiert)
2. Rechnen: Addition, Multiplikation, verschachtelte Ausdrücke (generiert)
3. Mini-Python ausführen, also die Ausgabe vorhersagen: Variablen → `if` → Schleifen → Funktionen (generiert,
   automatisch prüfbar)
4. Echtes Python (zum Beispiel `codeparrot-clean`) und TinyGSM (Textaufgaben mit Python-Lösungen)

Die nächste Stufe beginnt bei Genauigkeit ≥ X oder nach maximal N Schritten. Alte Stufen bleiben mit ca. 20 % im Mix.

## Verifikation

- **Statische Baseline:** gleiche Endgröße, gleiche Daten, gleiche FLOPs (nur aktive Teile gezählt).
- **Abschalttest:** Die Gruppen einer Stufe werden abgeschaltet. Bricht dann gezielt nur diese Fähigkeit ein?
- **Extern:** Vergleich gegen `tiny_starcoder_py` mit
  - Perplexity auf ungesehenem Python (gleicher Tokenizer),
  - CodeXGLUE Line Completion (Exact Match),
  - HumanEval pass@1,
  - unseren Mini-Python-Aufgaben.

## Showcase

- Wachstums-Viewer: ein Zeitregler, das Netz wächst und schrumpft, ein Klick auf eine Gruppe zeigt ihre Urkunden.
- Stammbaum-Plot: welche Stufe welche Teile hervorgebracht hat.
- Autocomplete-GIF im Editor, HF-Repo mit Model Card, Post.

## Meilensteine

| | was | GPU |
|---|---|---|
| M0 | Repo, wachsender Transformer, Test: Wachsen ändert die Ausgabe nicht | keine |
| M1 | Curriculum-Generatoren, Training ohne Wachstum | Minuten |
| M2 | Entscheider, Wachstum, Geburtsurkunden | Minuten |
| M3 | voller Lauf mit Pruning | Stunden |
| M4 | Viewer und Stammbaum | keine |
| M5 | Baseline, Abschalttest, externer Vergleich | Stunden |

## Regeln

- Die 3090 wird geteilt: Jeder GPU-Lauf startet nur nach Go, nur tagsüber, keine Nachtläufe.
- Große Dateien (Daten, Checkpoints, venv mit CUDA-Torch) liegen unter `/mnt/mimo/growlm`. Die Root-Partition ist fast voll.
- Ein 150M-Modell braucht grob 2–3 Mrd. Tokens, das sind auf der 3090 geschätzt 15–25 h. Vor M3 wird durchgerechnet:
  mehrere Tage tagsüber oder Cloud.
- Offen und noch nicht geprüft: die genauen Werte von `tiny_starcoder_py`, die Lizenzen von `codeparrot-clean` und
  TinyGSM, der Durchsatz der 3090.
