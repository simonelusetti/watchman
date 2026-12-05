#!/usr/bin/env python3
"""
ingest.py — reconcile tmp/ PDFs with the acquire report.

Reads reports/acquire_report.json to understand what acquire did, then
classifies every paper into one of four states:

  ok           — acquire found it and the file is in tmp/
  resolved     — acquire couldn't get it (paywalled/not_found) but a
                 manually placed file now covers it
  unrecognized — a file in tmp/ that has no matching acquire report entry
  missing      — acquire couldn't get it and no manual file has appeared

Before classifying, non-canonical filenames are renamed to their slug
(matched by content against the missing entries) and duplicate files
(same slug) are deduplicated, keeping the largest.

Files whose name is already slug-shaped (lowercase words joined by
underscores, as acquire/ingest write them) are left over from earlier runs
or deliberately named; they are matched by filename only, never by PDF
content, so a leftover paper cannot be renamed onto an unrelated missing
entry through a weak page-1 word overlap.

Usage:
    python scripts/ingest.py
"""

import importlib.util
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from utils import print_table

# ---------------------------------------------------------------------------
# Borrow helpers from acquire.py
# ---------------------------------------------------------------------------

_spec = importlib.util.spec_from_file_location("acquire", Path(__file__).parent / "acquire.py")
assert _spec and _spec.loader
_acq  = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_acq)  # type: ignore[union-attr]

slugify            = _acq.slugify
verify_pdf_content = _acq.verify_pdf_content
title_similarity   = _acq.title_similarity
DOWNLOAD_THRESHOLD = _acq.PDF_CONTENT_THRESHOLD   # 0.75 — guards against wrong downloads
MANUAL_THRESHOLD   = 0.50  # user placed it intentionally; just need to identify which paper it is

ROOT       = Path(__file__).parent.parent
TMP        = ROOT / "tmp"
REPORTS    = ROOT / "reports"
ACQ_REPORT = REPORTS / "acquire_report.json"
ING_REPORT = REPORTS / "ingest_report.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

CANONICAL_STEM = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*$")


def _best_content_match(
    pdf: Path, candidates: list[dict], allow_content: bool = True
) -> tuple[dict | None, float]:
    """Match a manually placed PDF against missing entries.

    Tries filename word overlap first (fast, works for full-title stems like
    'Attention Is All You Need.pdf'). Falls back to PDF content only when the
    filename score is insufficient and allow_content is True.
    """
    stem_words = pdf.stem.replace("_", " ").replace("-", " ")
    best, best_score = None, 0.0
    for entry in candidates:
        score = title_similarity(entry["query"], stem_words)
        if score < MANUAL_THRESHOLD and allow_content:
            _, score = verify_pdf_content(pdf, entry["query"], lenient=True)
        if score > best_score:
            best, best_score = entry, score
    return (best, best_score) if best_score >= MANUAL_THRESHOLD else (None, best_score)



# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    acq_results = json.loads(ACQ_REPORT.read_text())["results"]

    # Split report into found vs missing (skip already_in_bank — not our concern)
    found_slugs:    dict[str, dict] = {}
    missing_entries: list[dict]      = []
    for r in acq_results:
        if r["status"] == "already_in_bank":
            continue
        slug = slugify(r["query"])
        if r["status"] == "found":
            found_slugs[slug] = r
        else:
            missing_entries.append(r)

    TMP.mkdir(exist_ok=True)

    # Step 1: rename non-canonical files by content-matching against missing entries
    for pdf in sorted(TMP.glob("*.pdf")):
        if pdf.stem in found_slugs:
            continue  # acquire placed this, already canonical
        # Slug-shaped names come from earlier runs: filename match only.
        allow_content = not CANONICAL_STEM.match(pdf.stem)
        entry, _ = _best_content_match(pdf, missing_entries, allow_content)
        if entry:
            canonical = slugify(entry["query"]) + ".pdf"
            if pdf.name != canonical:
                pdf.rename(TMP / canonical)

    # Step 2: dedup — keep largest file per slug
    by_stem: dict[str, list[Path]] = {}
    for pdf in sorted(TMP.glob("*.pdf")):
        by_stem.setdefault(pdf.stem, []).append(pdf)
    for files in by_stem.values():
        if len(files) > 1:
            files.sort(key=lambda p: p.stat().st_size, reverse=True)
            for dup in files[1:]:
                dup.unlink()

    present = {p.stem for p in TMP.glob("*.pdf")}
    all_report_slugs = set(found_slugs) | {slugify(r["query"]) for r in missing_entries}

    # Step 3: classify
    cat_ok           = [r for r in found_slugs.values()   if slugify(r["query"]) in present]
    cat_resolved     = [r for r in missing_entries        if slugify(r["query"]) in present]
    cat_missing      = [r for r in missing_entries        if slugify(r["query"]) not in present]
    cat_unrecognized = [s for s in present                if s not in all_report_slugs]

    def _t(s: str, n: int = 55) -> str:
        return s if len(s) <= n else s[:n - 1] + "…"

    # Step 4: report (skip if nothing to say)
    rows = []
    for r in cat_ok:
        rows.append((_t(r["query"]), "ok", ""))
    for r in cat_resolved:
        rows.append((_t(r["query"]), "resolved", "manually provided"))
    for s in cat_unrecognized:
        rows.append((_t(s.replace("_", " ")), "unrecognized", "not in queue — fine if intentional"))
    for r in cat_missing:
        rows.append((_t(r["query"]), "missing", "drop PDF in tmp/ and rerun ingest.py"))

    if rows:
        print()
        print(f"Ingest summary:")
        print_table(["Paper", "Status", "Description"], rows)

    REPORTS.mkdir(exist_ok=True)
    ING_REPORT.write_text(json.dumps({
        "ok":           [r["query"] for r in cat_ok],
        "resolved":     [r["query"] for r in cat_resolved],
        "unrecognized": cat_unrecognized,
        "missing":      [{"title": r["query"], "status": r["status"]} for r in cat_missing],
    }, indent=2))


if __name__ == "__main__":
    main()
