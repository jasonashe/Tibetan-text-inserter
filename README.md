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
Lines detected        : 126
Lines transcribed     : 126
Stacks placed         : 5679
  exactly on their ink: 5675 (99.9%)
Lines fully exact     : 124 (98.4%)
Transcript lines merged: 1
Outliers reviewed     : 4
Search layer          : 7510 characters
Output                : output_searchable.pdf
```

No prompts: the four flagged crops were resolved from the images, and the one
page whose transcription had a spurious line break was repaired automatically.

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
  Fix this before running; nothing downstream can repair it.
* **A delta on isolated pages** → usually repaired during `run` itself: a crop
  holding two headlines gets split, and a transcription line broken in two gets
  merged back. Page 6 of the sample scan shows the latter.

---

## How it works

### Pass 1 — line detection

Tibetan hangs from a **headline** (dbu): a heavy horizontal bar across the top
of every stack. Summing ink along each image row therefore produces one strong
peak per line of text, and those peaks are the most reliable feature on the
page. Detection anchors to them.

The obvious alternative — banding rows by "does this row contain any ink at
all" — is far too fragile. One speck of dust starts a band; one descender
touching the next line's vowel sign merges two lines. On the sample scan it
produced **26–49 bands on pages that hold 19 lines**. Counting headline peaks
gives 19–20 on the same pages.

Print is also *regular*: the sample scan has a line pitch of 121 px on every
page. That pitch is estimated by autocorrelating the row profile and then used
as a prior — peaks closer than 0.6 × pitch are the same headline seen twice,
and a gap near 2 × pitch means one was missed. A missed peak is only inserted
where there is genuinely ink to support it, because a page may hold a real
blank band (page 1 of the sample has one between its prose and its verse) and
inventing a line there would place text over nothing.

Consecutive lines are cut at the profile **minimum** between their headlines,
which puts the boundary at the thinnest point. That is what lets two lines
whose descenders touch separate on their own.

Above the body, a printed rule separates the running head. Distinguishing it
from a dense text headline is done by *fill* — inked columns as a fraction of
the row's span. A headline tops out near 0.78; the rule sits at 0.93–1.00.

### Pass 2 — line crops

Every detected line is written to `extracted_lines/page_N_line_M.png`. This is
the unit a transcriber works with, and the unit alignment is measured against.

### Pass 3 — alignment and injection

Tibetan is written as *stacks*: a base consonant carrying subjoined letters and
vowel signs that do not advance the writing position. Sampling a thin strip
along a line's headline cuts through every stack in it, and the runs of ink
correspond — mostly — to the visual units the transcription describes. Most
stacks produce one run; `པ ཕ ཝ ལ མ ས` produce two and `ཡ ཨ` produce three.

Matching the two sequences is a **dynamic program**. Each stack may consume one
fewer or one more segment than predicted, at a cost, and may take no segment at
all when the image merged it into a neighbour. The lowest-cost path wins.

This matters because the previous design walked the sequences greedily and
required the totals to match *exactly*. One extra speck of ink anywhere in a
line made them disagree, and the entire line was then abandoned in favour of
stretching the whole transcription across its bounding box. Measured against
tsheg anchors, that fallback placed only **21%** of stacks within half a
stack-width of where they belong, against **100%** for lines that aligned
exactly — so one bad segment cost a whole line its accuracy.

With the dynamic program a local problem stays local: the stacks around it keep
their exact placement. When segmentation is clean the zero-cost path is exactly
the old greedy match, so well-behaved lines are placed identically to before.
There is no longer a separate fallback strategy, and every line reports a
**confidence**: the share of its stacks placed on exactly the ink they predict.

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
| `--interactive` | Ask about flagged crops the automatic rules cannot resolve |
| `--no-auto-resolve` | Do not resolve flagged crops from the image |
| `--no-reconcile` | Do not merge transcription lines that look like one printed line split in two |
| `--review-threshold N` | With `--interactive`, only ask about lines at or below this confidence (default 0.75) |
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

## Handling anomalies

Two printed lines can still land in one crop, and a speck of dirt can produce a
crop with almost no ink. Both show up as outliers against the rest of the page.

Earlier versions stopped and asked about every one of them, which does not scale
to a 300-page book. Most of those questions have an answer that can be read
straight off the image, so they are now answered automatically:

| Evidence | Action |
|---|---|
| **Two headline peaks** in one crop | Split at the profile minimum between them |
| Almost no ink | Discard as dirt |
| Tall, but only **one** headline | Keep — a line with tall vowel signs is legitimately tall |
| Flagged with no clear evidence | Keep (and ask, if `--interactive`) |

Counting headlines is what makes this safe to automate: in Tibetan every line
hangs from exactly one, so a second headline *is* a second line. Height alone is
not evidence, which is why the old height-based prompt produced so many false
alarms.

Pass `--no-auto-resolve` to switch the rules off, and `--interactive` to be
asked about whatever is left unresolved. Every answer is written to
`review_progress.json` immediately, so a later run never asks twice and
interrupting with `q` loses nothing.

Alignment problems are gated the same way. Because every line now reports a
confidence — the share of its stacks placed on exactly the ink they predict — a
line where all but one stack landed perfectly is not worth anyone's time. Only
lines at or below `--review-threshold` (0.75 by default) are raised.

### Line-count reconciliation

When a page's detected and transcribed line counts disagree, **neither side is
trusted by default** — because the transcription can be wrong too. On the sample
scan, page 6 holds 19 printed lines while the transcription lists 20: the
transcriber broke one printed line in two. Splitting a correctly detected line
to force agreement would have made the output worse.

Each explanation leaves a different fingerprint. A spurious transcription break
leaves an unusually short line next to its other half, and merging the two
restores a normal length — that is repaired automatically. A genuinely merged
pair of printed lines leaves a crop with two headlines, which the table above
handles. Where neither fingerprint is present, the disagreement is reported and
nothing is changed, because guessing would silently misplace text.

Pass `--no-reconcile` to leave transcriptions untouched.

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
├── detect.py           Pass 1: headline-anchored line detection
├── segment.py          Deskew and ink segmentation
├── align.py            Dynamic-programming stack/segment matching
├── insert.py           Pass 3: text layer and search layer
├── outliers.py         Anomaly metrics and automatic resolution
├── reconcile.py        Detected vs transcribed line-count repair
├── review.py           Persisted decisions and operator prompts
├── gemini.py           Transcription dump parsing
├── pipeline.py         Orchestration
└── cli.py              Command line interface
tests/                  201 tests
```

`text_inserter.py`, `pdf_text_inserter.py` and
`gemini_output_to_transcriptions.py` at the repository root are deprecated
shims that forward to the CLI.

---

## Troubleshooting

**Low stack accuracy.** Run `check`. A transcription offset by a page is by far
the most common cause, and it produces no error anywhere else — the text simply
lands on the wrong ink. `--debug-images` writes annotated crops showing the
detected headline and segment boundaries.

**Nothing is searchable in the output.** Almost always a missing `--font`.

**No lines detected.** The page is probably lighter than `--black-threshold`, or
`--edge-margin` is eating the text block.

**A running head is being treated as body text.** The rule under it was not
found — it may be faint or broken. Lower `--black-threshold` so more of the rule
registers as ink.

**Two printed lines in one crop.** This normally resolves itself, since the crop
contains two headlines. If it does not, the headlines are probably faint; run
with `--interactive` and split it manually.

---

## Measured on the sample scan

All figures from `to_scan_short.pdf` (7 pages, 126 lines), comparing the
redesign against the previous implementation.

| | Before | After |
|---|---|---|
| Pages whose line count matches the printed page | 4 / 7 | **7 / 7** |
| Lines placed stack-by-stack | 69.8% | **98.4%** |
| Stacks on exactly their own ink | — | **99.9%** |
| Placement error vs tsheg anchors (within ½ stack) | 94.0% | **100%** |
| Prompts required for a clean run | up to 6 | **0** |

Placement error is measured against tsheg (`་`) positions found in the image:
the transcription says which stack is a tsheg, so where the two agree gives
authentic ground truth that no part of the alignment uses.
