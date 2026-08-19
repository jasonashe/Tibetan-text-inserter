# Tibetan Text Inserter

Turn scanned Tibetan pecha PDFs into **searchable** PDFs.

The scan stays exactly as it looks. What gets added is an invisible text layer,
positioned so that each Tibetan stack sits over the ink it transcribes — so
searching, copying and text selection all work, and selecting a word highlights
the right part of the image.

```
scanned PDF ──▶ detect lines ──▶ crop line images ──▶ align transcription ──▶ searchable PDF
                                        │                      │
                                        └── transcriber ───────┘
```

---

## Install

```bash
git clone https://github.com/jasonashe/tibetan-text-inserter
cd tibetan-text-inserter
pip install -e .
```

For development (tests and linting):

```bash
pip install -e ".[dev]"
pytest
```

Requires Python 3.9+. Dependencies: PyMuPDF, NumPy, OpenCV.

---

## Quick start

```bash
# 1. Cut the scan into one image per line, for transcription.
tibetan-text-inserter extract --pdf to_scan_short.pdf

# 2. Turn raw transcription dumps into a keyed mapping.
tibetan-text-inserter convert gemini_output -o transcriptions.txt

# 3. Confirm the transcription lines up with the scan (see below — do not skip).
tibetan-text-inserter check --pdf to_scan_short.pdf --transcriptions transcriptions.txt

# 4. Build the searchable PDF.
tibetan-text-inserter run \
    --pdf to_scan_short.pdf \
    --transcriptions transcriptions.txt \
    --font TibetanFont.ttf \
    --output output_searchable.pdf
```

Output:

```
Pages processed       : 7
Lines detected        : 128
Lines transcribed     : 125
  precise placement   : 89 (71.2%)
  stretched fallback  : 36
Outliers flagged      : 6
Search layer          : 7446 characters
Output                : output_searchable.pdf
```

---

## Always run `check` first

The most damaging mistake in this pipeline is a transcription that is offset by
a page or by a line. **Nothing errors out.** The text is simply written over the
wrong ink, and the only symptom is a quiet drop in the share of lines that could
be placed precisely.

`check` compares the number of lines *detected* on each page against the number
of lines *transcribed* for it:

```
  page  detected  transcribed   delta
     1        18           18      ok
     2        17           17      ok
     3        15           15      ok
     4        20           19      -1
```

* **A constant delta on every page** → wrong `--page-offset` during `convert`.
* **A delta on isolated pages** → two printed lines were merged into one crop
  (or one was split in two). `run --interactive` lets you split or discard those.

---

## How it works

### Pass 1 — line detection

Each page is rasterised at 2× and reduced to a boolean ink mask. Rows
containing ink group into horizontal bands (one per line of text); within each
band, columns containing ink group into runs, near-touching runs are merged, and
the widest merged run becomes the line's horizontal extent.

A wide, unbroken horizontal rule is treated as the printed frame around the
text block: anything detected above it on that page is discarded as a running
head.

### Pass 2 — line crops

Every detected line is written to `extracted_lines/page_N_line_M.png`. This is
the unit a transcriber works with, and the unit alignment is measured against.

### Pass 3 — alignment and injection

Tibetan is written as *stacks*: a base consonant carrying subjoined letters and
vowel signs that do not advance the writing position. Every stack hangs from a
horizontal **headline**, so sampling a thin strip along the densest row of a
line image cuts through every stack in it, and the runs of ink correspond to
the visual units a reader counts.

The transcription is walked stack by stack, each consuming as many ink segments
as it is predicted to occupy (most take one; `པ ཕ ཝ ལ མ ས` take two; `ཡ ཨ` take
three).

* **Counts agree → strategy A.** Every stack is placed over its own ink.
* **Counts disagree → strategy B.** The whole line is stretched across its
  bounding box. Search still works; selection is only approximate.

Both write with PDF text render mode 3 — present in the text index, invisible
on the page.

### The search layer

A phrase broken across a line ending is stored by viewers as two separate
tokens, so searching for it fails even though both halves are present. (Soft
hyphens do not help: viewers strip them before building the index.)

So an extra invisible run is added per page, holding that page's text joined
back together with no line boundaries inside it. On the sample scan:

| | whole-line matches | cross-line matches |
|---|---|---|
| without search layer | 51 / 126 | 0 / 119 |
| with search layer | **116 / 126** | **109 / 119** |

`--search-layer-scope document` instead puts the entire book in one run on
page 1. That also matches phrases spanning a *page* break, but every hit is then
reported on page 1 rather than the page the text is printed on. Page scope is
the default for that reason.

---

## Commands

### `run` — the full pipeline

| Option | Meaning |
|---|---|
| `--pdf PATH` | Input scanned PDF |
| `--transcriptions PATH` | Transcription mapping |
| `--output PATH` | Output PDF |
| `--font PATH` | Tibetan TTF to embed (**see below**) |
| `--interactive` | Ask about anomalies and mismatches instead of taking defaults |
| `--reuse-lines` | Reuse existing crops instead of re-cropping |
| `--debug-images` | Write an annotated crop for every aligned line |
| `--no-search-layer` | Skip the cross-line search layer |
| `--search-layer-scope` | `page` (default) or `document` |
| `--edge-margin N` | Pixels ignored around the page border (default 100) |
| `--black-threshold N` | Pixels darker than this count as ink (default 220) |
| `--render-scale N` | Rasterisation scale (default 2.0) |
| `--deskew-coarse-step N` | Faster two-stage deskew search (see *Tuning*) |

### `extract` — crops only

Detects lines and writes the PNGs, nothing else. Use this to prepare work for a
transcriber.

### `convert` — transcription dumps → mapping

```bash
tibetan-text-inserter convert gemini_output -o transcriptions.txt --page-offset -1
```

Reads `<start>-<end>.txt` batch files, drops the running title printed at the
top of each page, and emits `page_N_line_M|text`. `--page-offset` is added to
the printed folio number to get the PDF page it lives on; the default `-1`
matches the sample data, where folio 2 is the first page of the scan.

### `check` — verify alignment before a full run

Described above. Exit code 0 when every page agrees, 2 when any page differs.

---

## The font matters

Tibetan needs a Tibetan font embedded in the output. Without one the tool falls
back to Helvetica and warns loudly — the pipeline still runs, but the text layer
extracts as replacement dots (`···`) instead of Tibetan, so nothing is
searchable. Always pass `--font`.

---

## Interactive review

`run --interactive` stops on two kinds of problem.

**Geometric anomalies** — a crop much taller than its neighbours (two printed
lines merged into one), or one with almost no ink:

```
Action -> [k]eep, [d]iscard, [s]plit N, [q]uit:
```

`s 2` cuts the crop into two lines at its emptiest row, so the cut lands in the
gap between lines rather than through a glyph.

**Alignment mismatches** — the transcription and the ink disagree:

```
Action -> [a]ccept fallback, [e]dit text, [q]uit:
```

Every answer is written to `review_progress.json` **immediately**, so a later
run never asks the same question twice, and interrupting with `q` loses
nothing. Non-interactive runs keep every flagged line and use the stretched
fallback for every mismatch — the conservative choices.

---

## Tuning

| Setting | Raise it when | Lower it when |
|---|---|---|
| `--black-threshold` | Faint scans lose ink | Dirty scans detect speckle as text |
| `--edge-margin` | Page borders or frames are detected as text | Text near the edge is being cut off |
| `--render-scale` | Fine marks are missed (slower, more memory) | Speed matters more than precision |

`--deskew-coarse-step 1.0` makes the deskew search roughly 1.6× faster by
scanning coarsely and refining around the winner. It assumes the projection
curve is single-peaked; when it is not, it can settle on a slightly different
angle than the exhaustive default. On the sample scan it produced identical
alignment results.

---

## Project layout

```
src/tibetan_text_inserter/
├── config.py           Settings dataclass — every tunable in one place
├── tibetan.py          Stack grouping and headline-peak prediction
├── detect.py           Pass 1: line detection
├── segment.py          Deskew, ink segmentation, alignment
├── insert.py           Pass 3: text layer and search layer
├── outliers.py         Anomaly metrics and split/discard actions
├── review.py           Persisted decisions and operator prompts
├── gemini.py           Transcription dump parsing
├── pipeline.py         Orchestration
└── cli.py              Command line interface
tests/                  168 tests
```

`text_inserter.py`, `pdf_text_inserter.py` and
`gemini_output_to_transcriptions.py` at the repository root are deprecated
shims that forward to the CLI.

---

## Troubleshooting

**Low precise-placement rate.** Run `check`. An offset transcription is by far
the most common cause. Failing that, `--debug-images` writes annotated crops
showing the detected headline and segment boundaries.

**Nothing is searchable in the output.** Almost always a missing `--font`.

**No lines detected.** The page is probably lighter than `--black-threshold`, or
`--edge-margin` is eating the text block.

**Two lines merged into one crop.** `run --interactive`, then `s 2`.
