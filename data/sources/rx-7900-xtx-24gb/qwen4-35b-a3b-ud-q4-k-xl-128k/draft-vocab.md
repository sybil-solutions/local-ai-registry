# Draft head vocabulary variants measured on this card

The MTP draft layer ships its own 248,320-row output head at Q8_0 (540 MB). The engine reads it
four times per verify window, which made it the largest single decode item on this card.

`--mtp-draft-vocab FILE` restricts the draft head to a token subset (`tools/draft_vocab.py` builds
and checks one; the shipped subsets live in `terminal/data/`). Measured with interleaved controls,
median of per-prompt ratios:

| Draft vocabulary | rows | draft-head bytes | decode vs. full head | note |
|---|---:|---:|---:|---|
| full head (baseline) | 248,320 | 540 MB | 1.00 | 74.7 % draft acceptance |
| `draft_vocab_corpus.bin` (built from 8 MB of English/code) | 14,779 | 32 MB | 0.48 / 0.48 (rejected) | acceptance loss beats the bytes |
| `draft_vocab_en.bin` (shipped) | 40,525 | 65 MB | 1.06-1.08 (5 pairs) | 70 % acceptance, +6-8 % net |
| `draft_vocab_latin_de.bin` (shipped latin + 261 German corpus tokens) | 62,363 | 100 MB | 1.02 vs latin | the variant this author ran on the German-heavy machine |
| **`draft_vocab_latin.bin` (shipped, used by this launch)** | **62,102** | **99.5 MB** | **equal to latin_de within noise** | 62-70 % acceptance, +6-8 % net vs. full head |

The recipe pins the shipped `latin.bin` so the launch is reproducible from the Strata release tree;
the author's `latin_de.bin` add-on (261 German tokens from a local corpus, +249,452 bytes) changed
nothing measurable for English and slightly helps German output. `en.bin` is the alternative for
English/code-only use.
