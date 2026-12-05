---
slug: aaai_style_checklist
papers: []
---

## AAAI Paper Style Checklist (mechanical)

Dumb, concrete alignment points for turning the Selector draft into a paper that *looks* like an AAAI paper. No judgment calls here — just the conventions reviewers unconsciously expect and notice when missing. Companion to the framing critique in [paper_intro_revision.md](./paper_intro_revision.md). Cross-checked against the current `main.tex`.

### Structure & sections

- [ ] **Contributions list at the end of the Introduction.** A short itemised block — "Our contributions are: (1)… (2)… (3)…" — restating the three rungs. AAAI papers don't *all* do this, but it is standard, costs three lines, and is the single best defence against a skimming reviewer. The draft currently has none.
- [ ] **Related Work after the Introduction** (or after Method) — present. Fine as is.
- [ ] **Standard section order**: Intro → Related Work → Model/Method → Experimental Setup → Experiments/Results → Conclusion. The draft follows this; keep it.
- [ ] **Rename "Conclusions and Take Home Messages"** (line 316) to just **"Conclusion"**. "Take Home Messages" is informal for AAAI.
- [ ] **Rename "Experimental settings"** (line 164) → **"Experimental Setup"** (conventional) and use **Title Case** for all section headings consistently (the draft mixes "Experimental settings" with "Named-Entity Recognition").
- [ ] **Limitations**: currently inside the appendix (line 336). AAAI has no mandated Limitations section; if kept, a short one in the main body reads as good practice, but it consumes content-page budget (7 pp). Decide deliberately.

### Abstract

- [ ] **Single paragraph.** The draft has four; AAAI abstracts are conventionally one block of ~150–200 words.
- [ ] **State at least one number** (the ρ≈0.4 sufficiency result, or the grounding correlation).
- [ ] **Findings-first**, not activity-first ("We show that X" beats "We study X").

### Figures & tables

- [ ] **No color-dependent meaning without a fallback.** Figures 3–4 encode over/under-selection as blue/red — ensure the caption states the encoding and that saturation/sign is legible in grayscale (AAAI proceedings are often printed/read B&W).
- [ ] **Every figure referenced in text before it appears** — check float placement after reflow to 2-column.
- [ ] **Table rules**: use `booktabs` (`\toprule/\midrule/\bottomrule`), no vertical rules. The commented-out table at line 186 uses `|c|c|c|` — if reinstated, convert to booktabs.
- [ ] **Caption punctuation and Title Case** consistent; captions end with a period.
- [ ] **Fix "Figure Figure~\ref"** double word (lines 300) — appears twice.

### Notation & math

- [ ] **Define every symbol at first use** — $\rho$, $k$, $N$, $e$, $\tilde e$, $\mathbf g$, $\mathbf z$ are mostly defined; audit once more.
- [ ] **Consistent operator naming**: the mask-application $\odot$ is reused for token-level and pooling-level masking; the text says so (line 155) — good, keep it explicit.
- [ ] **Equation punctuation**: display equations are part of the sentence; end them with commas/periods as grammar requires.

### Citations (natbib)

- [ ] **`\citet` vs `\citep`** used correctly: `\citet` when the authors are the sentence subject ("Lei et al. handle this via…"), `\citep` for parenthetical support. The draft mostly does this; audit.
- [ ] **Cite at first mention** of each dataset/model, once.
- [ ] **No bare numeric citations mid-sentence** where an author-year textual cite is meant.

### Language register & consistency

- [ ] **Remove all Italian draft notes** before submission: "Questa sta occupando molto spazio…" (line 184), "che ne dite di cambiare…" (line 289), "PREAMBLE + JUSTIFICATION" (line 289). These are inside `\begin{comment}`/inline TODOs but verify none survive to PDF.
- [ ] **Remove the `xcolor` TODO markers and the package** (lines 16, 22–24) before submission — the comment already says so; AAAI wants no color in text.
- [ ] **Consistent dataset spelling**: "WikiANN" vs "Wikiann" vs "wikiann"; "CoNLL-2003" vs "CoNLL2003"; "STS-B" throughout. Pick one form each and global-replace.
- [ ] **Consistent model casing**: "SBERT", "E5", "Pythia-410M" — fixed forms.
- [ ] **US spelling** throughout for AAAI ("behavior" not "behaviour", "normalization" not "normalisation") — the draft mixes both.
- [ ] **Expand acronyms at first use**: NLU, NER, STS-B, MLP, CMH.

### Typos flagged in the current draft (abstract + intro + body)

- [ ] "an entire sentence or sentence" (line 40) → duplicated word.
- [ ] "helping researcher in architectural design" (line 40) → "researchers".
- [ ] "Producing preference values that correlated to downstream task's perfromances." (line 42) → fragment; "correlate", "performances".
- [ ] "a number of experiment" (line 64) → "experiments".
- [ ] "validating it's training" (line 64) → "its".
- [ ] "suggest a true retention" (line 64) → "suggesting".
- [ ] "?Focusing" (line 64) → missing space.
- [ ] "massive gapth" (line 245) → "gap".
- [ ] "correctedness" (line 245) → "correctness".
- [ ] "extremly" (line 245), "perfromances"/"perfrom" (lines 64, 269), "indipendent"/"indipendence" (line 90), "yeilds" (line 92), "impostantly" (line 269), "garantees" (line 233), "adresses" (line 233), "expection" (line 314), "Philadephia" (line 350) → spell-check pass.
- [ ] "resuses" (line 300), "reveal behaviors about the first module?Focusing" — run a full spell/grammar pass on the whole file; the density is high enough that a reviewer will comment.

### Reproducibility & submission mechanics (AAAI-27)

- [ ] **7 content pages max, 9 total** (pages 8–9 references only). Measure after reflow.
- [ ] **Unmodified `aaai2027.sty`** — no `\vspace`/margin/font hacks to fit. (Draft header already warns "DO NOT CHANGE".)
- [ ] **Double-blind**: author block is "Anonymous Submission" (line 33) — good; ensure no identifying URLs, acknowledgements, or self-cites in first person.
- [ ] **No code/data URLs in the PDF** — put code in the supplementary archive, not a link.
- [ ] **Reproducibility checklist** completed and uploaded separately (scored by reviewers).
- [ ] **Type 1/TrueType fonts only**, no Type 3 (set matplotlib `pdf.fonttype: 42` when regenerating figures).
- [ ] **Appendix is not obligatory reading** — anything decision-critical (e.g. the CMH test definition, encoder details) must be self-contained in the 7 pages, not only in the appendix.
