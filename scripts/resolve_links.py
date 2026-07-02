#!/usr/bin/env python3
"""
resolve_links.py — resolve placeholder links in topic files.

Usage:
    python scripts/resolve_links.py [--dry-run]

What it does:
    Walks every .md file under topics/ (recursively, skipping _index.md files)
    and replaces placeholder links with correct relative paths based on the
    file's actual depth in the topic tree.

Placeholder formats:
    {{pdf:slug}}            → relative path to pdfs/slug.pdf
    {{topic:path/to/slug}}  → relative path to topics/path/to/slug.md

Examples — from topics/nlp/attention.md (depth 2 from topics/):
    {{pdf:attention_all_you_need}}   → ../../pdfs/attention_all_you_need.pdf
    {{topic:nlp/transformers}}       → ./transformers.md        (same dir)
    {{topic:geometry/equivariance}}  → ../geometry/equivariance.md

Examples — from topics/rationalization.md (depth 1, flat):
    {{pdf:rationalizing_neural_predictions}}  → ../pdfs/rationalizing_neural_predictions.pdf
    {{topic:interpretability/saliency}}       → ./interpretability/saliency.md

run after any operation that writes or moves topic files.
"""

import os
import re
import sys
from pathlib import Path

ROOT   = Path(__file__).parent.parent
TOPICS = ROOT / "topics"
PDFS   = ROOT / "pdfs"

PDF_RE   = re.compile(r'\{\{pdf:([^}]+)\}\}')
TOPIC_RE = re.compile(r'\{\{topic:([^}]+)\}\}')


def resolve_file(path: Path, dry_run: bool = False) -> list[str]:
    """
    Resolve all placeholders in one topic file.
    Returns a list of unresolvable placeholder strings (empty = all clean).
    """
    rel   = path.relative_to(TOPICS)
    depth = len(rel.parts)   # 1 for flat topics/, 2 for topics/category/file.md

    text       = path.read_text(encoding="utf-8")
    unresolved = []

    def replace_pdf(m: re.Match) -> str:
        slug     = m.group(1).strip()
        pdf_path = PDFS / f"{slug}.pdf"
        if not pdf_path.exists():
            unresolved.append(m.group(0))
            return m.group(0)                # leave placeholder, will be flagged
        prefix = "../" * depth
        return f"{prefix}pdfs/{slug}.pdf"

    def replace_topic(m: re.Match) -> str:
        target      = m.group(1).strip()    # e.g. "nlp/attention" or "transformers"
        target_path = TOPICS / f"{target}.md"
        if not target_path.exists():
            unresolved.append(m.group(0))
            return m.group(0)
        rel_path = os.path.relpath(str(target_path), str(path.parent))
        # Normalise: same-directory links get explicit ./
        if not rel_path.startswith(".."):
            rel_path = "./" + rel_path
        return rel_path

    new_text = PDF_RE.sub(replace_pdf, text)
    new_text = TOPIC_RE.sub(replace_topic, new_text)

    if new_text != text and not dry_run:
        path.write_text(new_text, encoding="utf-8")

    return unresolved


def main() -> None:
    dry_run = "--dry-run" in sys.argv

    if not TOPICS.exists():
        print(f"topics/ directory not found at {TOPICS}")
        sys.exit(1)

    # Walk all topic files, skip auto-generated index files
    files = sorted(
        f for f in TOPICS.rglob("*.md")
        if not f.name.startswith("_")
    )

    if not files:
        print("No topic files found.")
        return

    all_unresolved: list[tuple[Path, str]] = []
    changed = 0

    for f in files:
        before = f.read_text(encoding="utf-8")
        unresolved = resolve_file(f, dry_run=dry_run)
        after = f.read_text(encoding="utf-8") if not dry_run else before
        if before != after:
            changed += 1
        if unresolved:
            all_unresolved.extend((f.relative_to(ROOT), p) for p in unresolved)

    action = "Would update" if dry_run else "Updated"
    print(f"{action} {changed}/{len(files)} topic file(s).")

    if all_unresolved:
        print(f"\n⚠  Unresolved placeholders ({len(all_unresolved)}):")
        for filepath, placeholder in all_unresolved:
            print(f"  {filepath}: {placeholder}")
        print("\nCheck that the paper slug exists in pdfs/ or the target topic file exists.")
        sys.exit(1)
    else:
        print("✓ All placeholders resolved.")


if __name__ == "__main__":
    main()
