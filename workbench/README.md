# Workbench — temporary holding pen

**This folder is not part of the literature library.** It is a staging area for
work-in-progress notes that were previously mis-filed under `topics/`.

`topics/` is a project-agnostic index of the literature: what the bank holds on a
subject, described for its own sake. The files here are the opposite — they are framed
around specific papers being written ("our setting", "direct competitors", venue
strategy, revision plans, style checklists). Useful, but not library content.

Intended destination: Obsidian, alongside the rest of the in-progress writing. Until
then they live here so `topics/` can be a clean index.

## What was moved here (2026-12-05)

Process / writing notes (no `papers:` list):

| File | What it is |
|---|---|
| `aaai27_styleguide.md` | AAAI style guide; body was already marked "Superseded" |
| `aaai_style_checklist.md` | Mechanical AAAI submission checklist |
| `paper_intro_revision.md` | "Marrying Three Visions: How to Architect the Introduction" |

Venue strategy / revision planning:

| File | What it is |
|---|---|
| `iclr_vibe.md` | "How Representation-Interpretation Papers Are Built There" — 10 papers |
| `selector_iclr_revision_plan.md` | "Revision Plan v2: Splitting 'No Checked Baggage' into Two Papers" — same 10 papers as above |

Related-work workbenches framed around a specific submission:

| File | What it is |
|---|---|
| `model_free_item_scoring_competitors.md` | "the direct competitor set" — 16 papers |
| `token_interaction_direct_competitors.md` | "measuring it label-free from a frozen encoder" — 13 papers |
| `scorer_performance_by_dependency.md` | Published scorer results, grouped by method dependency — 8 papers |
| `downstream_effectiveness_labelled_methods.md` | "everything outside **our exact setting**" — 38 papers |

## Second batch (2026-12-05, during the topics makeover)

| File | What it is | Why it moved |
|---|---|---|
| `active_learning_entity_linking.md` | Active learning for entity linking — 12 papers, argued | Written for a specific submission (the fronteers EL section); workbench-type by the user's own classification |
| `seeded_crystallization_architectures.md` | Seeded / crystallization architectures — 7 papers, spans NER and vision | Pet project, not core library subject matter |
| `change_point_detection.md` | Change point detection in time series — 4 papers | Pet project; `time_series/` was dissolved as a domain (6 papers total) |

These three were **not deleted** — their prose is intact here. Their papers remain in the
bank and stay reachable through the generated topic index, they simply have no
hand-written topic file. If any of them grows, it can move back into `topics/` under the
matching domain.

## Third batch (2026-12-05, during the merge/split pass)

Both were slated as *splits* in the makeover proposal, but reading them showed they are
organised around the user's own research proposals rather than around the literature.

| File | What it is | Why it moved |
|---|---|---|
| `metric_property_compliance.md` | Amigó et al.'s axioms for sequence-labeling metrics, then §VI "**Our metric** — property compliance" | Half the file analyses the user's own metric against those axioms, with an unresolved multi-token caveat. `topics/information_extraction/evaluation_and_metrics.md` already covers Amigó's axiomatic contribution, so the library loses nothing. |
| `token_hardness_contextual_label_confusion.md` | Token-level hardness as contextual-vs-label confusion — 29 papers, 361 lines | "**The proposal is that** the hardness of learning $w$ is a property of the interaction…", with papers grouped by Role A/B/C *relative to that proposal*. A research-proposal document, not a subject map. |

Both are substantial and worth keeping — `token_hardness` in particular is a careful piece
of work with an explicit analytical/empirical distinction and a Bayes-error target.

## Fourth batch (2026-12-05) — the former `Claude outputs/` folder

That folder sat in the bank root and predated the topics rework (files dated Nov 15–19). It
held three deep-research literature maps and a slide deck. All four are project documents,
not library content, so the folder was removed and its contents moved here.

| File | What it is |
|---|---|
| `pruning_theory_literature_map.md` | Four strands for structure-aware second-order pruning, framed as what the project "cannot claim novelty for" — 249 lines |
| `semantic_partitioning_literature_map.md` | Five literatures that surround semantic partitioning "without touching it"; argues the combination is unexplored — 102 lines |
| `theory_for_invariant_kept_sets.md` | 22 papers ranked by leverage on the smallest-sufficient-invariant-K problem, organised by the project's Q1–Q7 — 58 lines |
| `research_overview_slides_liris.pdf` | "Entities, distant supervision and text encoders", 16 slides, LIRIS Lyon visit |

All three maps were written **from abstracts**, with per-claim evidence markers (`[full]`,
`[abs]`, `[rec]`, `[inf]`) and explicit caveats that almost nothing was read in full. Treat
their result sentences as leads, not as established facts — several say so in their own text.

`READING_LIST.md` extracts the **141 arXiv ids they cite that are not in the bank**, with a
suggested acquisition order. That file is the actionable residue of this batch.

Library-facing material harvested from them so far:
`topics/causality/invariance_and_distribution_generalization.md`, written from the 21
in-bank papers the invariant-kept-sets map cites. The pruning map's 27 in-bank papers remain
unwritten and would open the currently empty `efficiency` domain.

## Notes

- The `papers:` frontmatter lists were left intact, so these stay traceable to bank
  entries and can be re-synthesised if any of them turns out to be a real subject topic.
- `iclr_vibe.md` and `selector_iclr_revision_plan.md` carry an identical 10-paper list —
  likely one superseded the other; worth reconciling before they move to Obsidian.
- `resolve_links.py` and the `topics/**/_index.md` files do not cover this folder, so
  relative links inside these files may be stale.
