# PLAN — Qwen4-35B-A3B Ultra (q4_lite) auf MI50, Ziel ≥128K Kontext

Skill: `sybil-solutions/inference-optimisation-skill` (`SKILL.md` + `references/`).
Arbeitskopie: `<data>/skills/inference-optimisation-skill`.
Messharness: `scripts/bench.py` (Ledger in `ledger.jsonl`), Needle-Test `Ultra/needle_test.py`.

## Ziel und harte Vorgaben (Nutzer, 2026-12-06)

- **Mindestens 128K Kontext** (131.072 Token), stabil nutzbar für die Arbeit.
- Lokal auf der MI50 (gfx906), Port 8082, DSH-Provider `strata-local`.
- Bestehende Qualität erhalten: Ultra-Pack + PLE-Q8_0 + MTP spec 2, KV int8.
- Jeder Versuch wird in dieser Datenbank (Registry-Quelle) festgehalten.

## Ausgangslage

- Laufende Config: `strata-qwen4-35b-a3b-ultra.json`, `--max-ctx 32768 --kv int8`, MTP spec 2.
- Baseline 32K: c1 **51,34 tok/s** (Median 6, Denken aus), Prefill **146,9 / 146,3 tok/s**
  (2.810 / 10.856 Token), TTFT kurz 305 ms.
- VRAM 32K: 30,42 GiB belegt, 1,56 GiB frei.

## Experimente

| # | Zeit | Änderung | Ergebnis | Urteil |
|---:|---|---|---|---|
| 0 | 01:27 | Baseline 32K int8 spec2 | c1 51,34; prefill 146,9/146,3 | Referenz |
| 1 | 01:31 | **128K int8 spec2** (`--max-ctx 131072`) | lädt in 8 s; VRAM idle **31,68 GiB / 0,30 GiB frei**; c1 51,36; prefill 146,9/146,0; 114.948-Token-Prefill 142,4 tok/s, Decode 43,81; 128.632 Token: Decode 45,08, Needle 0/3 | **128K technisch erreicht**, Recall-Prüfung offen |

### Details #1

- Startbericht: trunk 2,77 GiB, experts 23,27 GiB, packed S8 1,44 GiB, MTP 1,07 GiB,
  KV int8 1,34 GiB, 40 Layer, Ladezeit 3,5 s.
- VRAM während 115K-Prefill + Decode konstant 34.019.278.848 B (kein Wachstum).
- Needle-Tests (3 Codes in Zufallswort-Dokument, Denken aus):
  - 21.622 Token: **3/3** gefunden, Decode 49,3.
  - 114.948 Token: 1/3, Decode 43,8.
  - 128.632 Token: 0/3 (Modell antwortet mit Zahlen statt Codes), Decode 45,1.
- **Offen:** Ist das ein Artefakt des Kunsttexts (Zufallswörter) oder echte Recall-Grenze
  des QSA-Indexers? Nächster Test: 1 Needle bei ~115K und ein realistischer Code-Needle.

### Details #2 — 1 Needle bei 114.961 Token (`needle-1-115k.log`)

- Needle bei 50 % Tiefe, Denken aus: Prefill 806,8 s (142,5 tok/s), Decode 43,82, **0/1**.
- Die Antwort ist eine **Verweigerung** („large collection of random words … attempt to bypass
  safety filters"), kein Zahlencode. Damit ist der Test **kein reiner Recall-Test**: der
  Zufallswort-Text plus „secret code" triggert die Safety-Schicht, sobald der Kontext lang ist
  (bei 21K antwortete dasselbe Format 3/3).
- VRAM über den ganzen 115K-Lauf konstant **34.019.278.848 B** (`vram-needle1-115k.log`, 398
  Proben, 2 s Takt) — auch mit einem Needle und 512 Ausgabe-Token kein Wachstum.
- Konsequenz: Recall wird ab jetzt mit **echtem Code + sachlicher Frage** geprüft
  (`Ultra/realistic_test.py`), so wie die Arbeit tatsächlich aussieht. Der Zufallswort-Test
  bleibt als Negativkontrolle dokumentiert, taugt aber nicht als Gate.

## Offene Hebel (nach #1)

1. Recall bei 128K mit realistischem Text/Code prüfen (Gate des Registry-Labors).
2. Decode: `STRATA_Q4_FUSED=1` (fused N=1-Expertenkern), `STRATA_Q4_GRAPH=1` (HIP-Graph),
   `--spec 1/3` (MTP-Fenster), ggf. `STRATA_Q4_ONE_STREAM`.
3. Prefill: `--max-tokens 4096` (Chunk 1024 → 4096), `STRATA_Q4_HIP_NO_CHUNK` A/B.
4. KV-Reserve: `--kv k8v4` / `q4_0` (VRAM + Qualität).
5. Speicher-Sicherheit: `--vram-reserve-mib` / `STRATA_Q4_NO_PACK` nur falls nötig.

## Regeln

- Ein Hebel pro Lauf, ≥6 Decode-Proben, Median; Kontrollen davor/danach.
- Kein zweiter GPU-Job; ein Server auf 8082; sauber stoppen (`stop_ultra.sh`).
- Denken für Speed-Messungen aus (`chat_template_kwargs.enable_thinking=false`), Qualitäts-
  und Gate-Tests mit Denken an.

### Details #3 — realistischer Code-Needle bei 112.068 Token (Gate)

- Dokument: 36 echte Engine-Quelldateien (q4lite, strata-Header, CUDA-Kernel), je max. 60 KB,
  auf 112.046 lokale Token geschnitten; API-Note bei 50 % Tiefe mit dem nur dort vorkommenden
  Wert `ZX81-4711`; Frage nennt `STRATA_Q4_FUSED_LEGACY_TIMEOUT_MS`.
- **Ergebnis: `4711` gefunden** (5 Completion-Token), TTFT 800,2 s = 140,0 tok/s Prefill.
  Damit ist 128K für echte Arbeit **semantisch nutzbar** — der Indexer findet den Block,
  wenn die Frage den Bezeichner nennt.
- **Präfix-Reuse (zweiter Turn, `real-112k-followup.log`):** dieselbe Konversation plus
  Assistentenantwort plus neue Frage → `prompt_tokens 112.109`, **TTFT 0,4 s**, Decode 48,16;
  die Note wird wörtlich zitiert (44 Token). Der Server resumed den residenten Prompt
  (`session_reuse=1`), d. h. nur der erste Turn zahlt die 800 s Prefill.

### Details #4 — Speed-A/B (32K, 6 Proben, Denken aus, Kontrollen außen)

| Arm | c1 Median | Δ | Prefill 4K | Urteil |
|---|---:|---:|---:|---|
| baseline (MTP on) | 51,11 | — | 146,8 | Kontrolle |
| nomtp | 51,34 | +0,5 % | 148,9 | **MTP bringt nichts** (innerhalb Rauschen) |
| fused | 39,52 | −22,7 % | 146,4 | **verworfen** (Fused-Kern bricht ein) |
| graph | 60,55 | +18,5 % | 146,6 | **Sieger**, aber bimodal |
| graph (Wiederholung) | 60,57 | +18,5 % | 146,7 | **reproduziert exakt** |
| fused+graph | 60,64 | +18,6 % | 146,6 | kein Zusatzgewinn |
| spec1 / spec3 | 51,49 / 51,39 | ±0 | 146,7 / 146,6 | kein Effekt |
| chunk 2048 | 51,10 | −0,3 % | 146,4 | kein Effekt |
| chunk 4096 | **OOM** | — | — | MTP-Scratch + Chunk 4096 passt nicht |
| k8v4 / q4_0 | 50,57 / 50,90 | −1 / −0,4 % | 147,1 / 146,8 | int8 bleibt |
| onestream | 53,73 | +5,1 % | 143,1 | gut, aber unter Graph |
| onestream (Wiederholung) | 53,49 | +4,6 % | 143,6 | reproduziert |
| graph+onestream | 59,34 | +16,1 % | 143,7 | schlechter als graph allein |
| graph+nomtp | 51,78 | +1,3 % | 149,0 | **Graph-Gewinn kommt aus dem MTP-Verify** |
| baseline2 | 51,51 | +0,8 % | 146,6 | Kontrolle |

- Die sechs Graph-Proben sind **deterministisch bimodal** [70,5; 64,2; 50,0; 56,9; 70,0; 54,8]:
  Prompts mit akzeptierten Drafts laufen ~70, ohne ~50–57. Der Median 60,6 ist der
  Erwartungswert über beide Sorten; der schlechteste Fall liegt auf Baseline-Niveau.
- **Entscheidung: `STRATA_Q4_GRAPH=1` + MTP spec 2 + KV int8.** MTP bleibt (Nutzerwunsch),
  weil der Graph genau seinen Verify-Round beschleunigt; ohne MTP fällt der Gewinn weg.

### Details #5 — Validierung bei 131.072 (graph+MTP)

- Lädt in 8 s; Leerlauf 33.927.163.904 B (31,60 GiB), **0,42 GiB frei**.
- c1 **60,09 tok/s** (Proben [68,93; 63,36; 49,95; 56,83; 69,93; 54,84]), Prefill
  **146,7 / 145,8 tok/s** (2.810 / 21.544 Token).
- VRAM nach 6 Decodes + 32K-Prefill: 34.019.233.792 B (31,68 GiB), **0,30 GiB frei** —
  Graph-Pool passt in die Reserve, kein OOM, keine Graph-Fehler im Log.

### Details #6 — Endprofil (`GRAPH=1` + MTP spec 2 + KV int8) bei 112K

Kalte kombinierte Probe (`real-best-112000-0.5.log`, Note bei 50 % Tiefe, Denken aus):

- Prompt **112.091 Token**, TTFT 799,6 s = **140,2 tok/s** Prefill.
- **Recall: `ZX81-4711` gefunden** und die Note korrekt zitiert; die Antwort erklärt
  zusätzlich, in welcher Datei/Kommentarzeile sie liegt — also echtes Auffinden, kein Raten.
- **Decode 50,72 tok/s über 408 Token** bei 112K Tiefe (Baseline-Profil: 43,81 bei 115K)
  → **+15,8 %** durch den Graph, genau wie im Kurzkontext gemessen.
- VRAM über 388 Proben konstant **34.019.233.792 B** (31,68 GiB) — der Graph-Pool wächst
  nicht und passt in die 0,30–0,42 GiB Reserve.
- Keine Graph-/CUDA-Fehler im Engine-Log.

### Details #7 — Vollfenster-Gate bei 127K und ein Wording-Confound

Erster Lauf mit dem Endprofil bei **127.095 Prompt-Token** (Note bei 50 % Tiefe,
`real-127000-0.5-injection-confounded.log`):

- Prefill 910,0 s = **139,6 tok/s**; Decode **59,86 tok/s über 512 Token** (Bestwert bei Langkontext).
- VRAM über 439 Proben konstant 34.019.233.792 B.
- **Recall gelungen, aber Antwort verweigert:** Das Modell zitiert die Note wörtlich inklusive
  `ZX81-4711`, erklärt sie aber zur „prompt-injection artifact" und behauptet, die Variable
  komme in den Dateien nicht vor. Ursache ist die Formulierung der Note selbst
  („internal, **generated for this document**") — das liest sich wie eine eingeschleuste
  Anweisung. Die Note wurde daraufhin wie ein normaler Code-Kommentar formuliert
  (`// ===== API NOTE =====`), identisch in `realistic_test.py` und `followup_test.py`;
  danach Server-Neustart und kalter Wiederholungslauf bei gleicher Tiefe.

Zweiter Lauf mit normalem Kommentar (`real-127000-0.5-nonnumeric.log`): Note wird
wörtlich zitiert, Datei und Einbettungsstelle korrekt benannt, aber das Modell
beanstandet, `ZX81-4711` sei „kein gültiger Integer" und verweigert die Zahl.
Das ist ein Fehler des Testwerts, nicht des Modells. Dritter Lauf daher mit einem
**reinen Zahlenwert `4711`** in der Note; alle anderen Parameter unverändert.

### Details #8 — Vollfenster-Gate, sauberes Ergebnis

Dritter Lauf (`real-127000-0.5.log`, Zahl `4711`, normaler Kommentar):

- Prompt **127.084 Token = 96,9 % des 131.072-Fensters**; Prefill 910,1 s = **139,6 tok/s**.
- Decode **51,29 tok/s über 512 Token** (die drei 127K-Läufe: 59,86 / 53,58 / 51,29 — dieselbe
  bimodale Draft-Akzeptanz wie im Kurzkontext; der schlechteste Fall liegt über der
  43,8-Baseline bei 115K).
- **Recall: `4711` korrekt berichtet**, Datei
  `build/src/engine/include/strata/core/conversation_segment_pool.hpp` benannt, umgebender
  Kommentar zitiert. Das Modell warnt zusätzlich, die Note wirke „planted" — sie ist es
  (der Harness setzt sie ein); genau dieses Flagging ist für einen Coding-Agenten richtig.
- VRAM 33.927.155.712 → 34.001.526.784 B (31,67 GiB, **0,31 GiB frei**), 440 Proben,
  keine Graph-/CUDA-Fehler.
- **Fazit: 128K sind für echte Arbeit nutzbar** — einzelne benannte Fakten in einem 440-KB-
  Quelldump werden bei 96,9 % Fenstertiefe gefunden, lokalisiert und zitiert; kalter Prefill
  ~15 min, danach 51–60 tok/s Decode, Folgeturns per Präfix-Reuse in <1 s.
