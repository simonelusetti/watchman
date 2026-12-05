#!/usr/bin/env python3
"""
build_topic_index.py — regenerate topics/_index.md and topics/<domain>/_index.md.

The topic tree is a hand-curated *cover* of the bank, not a partition and not
complete. This script makes that explicit: every index states how many papers the
domain's topics actually cover, so a reader always knows the map's limits.

Reads:  topics/**/*.md frontmatter (slug, papers), papers/*_summary.md (tags)
Writes: topics/_index.md, topics/<domain>/_index.md

Safe to re-run. Does not touch topic prose.
"""

import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent.parent
TOPICS = ROOT / "topics"
PAPERS = ROOT / "papers"
SUFFIX = "_summary.md"


def paper_ids_of(path: Path) -> list:
    """Paper ids from a topic file's `papers:` frontmatter (inline or block list)."""
    text = path.read_text(encoding="utf-8")
    m = re.search(
        r"^papers:\s*(\[[^\]]*\]|(?:[ \t]*\n(?:[ \t]*-[ \t]*\S+\n)+))", text, re.M
    )
    if not m:
        return []
    body = m.group(1)
    if body.strip().startswith("["):
        return [x.strip() for x in body.strip()[1:-1].split(",") if x.strip()]
    return re.findall(r"-\s*(\S+)", body)


def describe(path: Path) -> tuple:
    """(title, one-line description) for a topic file."""
    text = path.read_text(encoding="utf-8")
    title = ""
    for m in re.finditer(r"^#{1,2}\s+(.+)$", text, re.M):
        cand = m.group(1).strip()
        if cand.lower() not in ("summary", "setup", "design axes"):
            title = cand
            break
    desc = ""
    m = re.search(r"\*\*Topic:\*\*\s*(.+?)(?:\n\n|\Z)", text, re.S)
    if m:
        desc = m.group(1)
    else:  # first prose paragraph after the title
        m = re.search(r"^#{1,2}\s+.+?\n+(?!\||#|---)(.+?)(?:\n\n|\Z)", text, re.S | re.M)
        if m:
            desc = m.group(1)
    desc = re.sub(r"\s+", " ", desc)
    desc = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", desc)  # unwrap links
    desc = re.sub(r"[*`$]", "", desc)
    cut = desc.find(". ")
    if cut > 60:
        desc = desc[: cut + 1]
    return title, desc[:260].strip()


def main() -> int:
    bank = {p.name[: -len(SUFFIX)] for p in PAPERS.glob("*" + SUFFIX)}
    tags = {}
    for p in PAPERS.glob("*" + SUFFIX):
        m = re.search(r"^tags:\s*\[(.*?)\]", p.read_text(encoding="utf-8"), re.M | re.S)
        tags[p.name[: -len(SUFFIX)]] = (
            {x.strip() for x in m.group(1).split(",") if x.strip()} if m else set()
        )

    domains = {}
    for f in sorted(TOPICS.glob("*/*.md")):
        if f.name == "_index.md":
            continue
        ids = [i for i in paper_ids_of(f) if i in bank]
        title, desc = describe(f)
        domains.setdefault(f.parent.name, []).append((f, ids, title, desc))

    covered_all = set()
    for entries in domains.values():
        for _, ids, _, _ in entries:
            covered_all |= set(ids)

    # per-domain indexes
    for dom, entries in sorted(domains.items()):
        dom_papers = set()
        for _, ids, _, _ in entries:
            dom_papers |= set(ids)
        tc = Counter()
        for i in dom_papers:
            tc.update(tags.get(i, set()))
        lines = [
            f"# {dom.replace('_', ' ').title()}",
            "",
            f"{len(entries)} topics, covering {len(dom_papers)} distinct papers.",
            "",
            "| Topic | Papers | Covers |",
            "|---|---|---|",
        ]
        for f, ids, title, desc in sorted(entries, key=lambda e: -len(e[1])):
            slug = f"{dom}/{f.stem}"
            lines.append(
                f"| [{title or f.stem}]({{{{topic:{slug}}}}}) | {len(ids)} | {desc} |"
            )
        if tc:
            top = ", ".join(f"`{t}`" for t, _ in tc.most_common(12))
            lines += ["", f"**Most common tags here:** {top}", ""]
        (TOPICS / dom / "_index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # master index
    n_topics = sum(len(v) for v in domains.values())
    pct = 100 * len(covered_all) // len(bank) if bank else 0
    out = [
        "# Topics index",
        "",
        f"**{n_topics} topics** in **{len(domains)} domains**, covering "
        f"**{len(covered_all)} of {len(bank)} papers ({pct}%)**.",
        "",
        "Topics are a hand-curated *cover*, not a partition and not complete: a paper may",
        "appear in several topics, and many papers appear in none. For exhaustive lookup",
        "use `bank_index.md` (every paper, with tags) rather than this tree.",
        "",
        "Structure rule: every topic lives at `topics/<domain>/<subtopic>.md`, exactly one",
        "level deep, with a non-empty `papers:` list.",
        "",
    ]
    for dom, entries in sorted(domains.items()):
        dom_papers = set()
        for _, ids, _, _ in entries:
            dom_papers |= set(ids)
        out.append(
            f"## [{dom.replace('_', ' ').title()}]({{{{topic:{dom}/_index}}}}) "
            f"— {len(entries)} topics, {len(dom_papers)} papers"
        )
        out.append("")
        for f, ids, title, desc in sorted(entries, key=lambda e: -len(e[1])):
            out.append(f"- [{title or f.stem}]({{{{topic:{dom}/{f.stem}}}}}) — {len(ids)} papers")
        out.append("")
    uncovered = len(bank) - len(covered_all)
    out += [
        "---",
        "",
        f"## Not covered by any topic — {uncovered} papers",
        "",
        "These are reachable through `bank_index.md` and tag search. They are the long",
        "tail: areas too small or too isolated for a synthesis file to be worth writing.",
        "",
    ]
    tc = Counter()
    for i in bank - covered_all:
        tc.update(tags.get(i, set()))
    for t, c in tc.most_common(20):
        out.append(f"- `{t}` — {c} papers")
    out.append("")
    (TOPICS / "_index.md").write_text("\n".join(out) + "\n", encoding="utf-8")

    print(f"wrote topics/_index.md and {len(domains)} domain indexes")
    print(f"  {n_topics} topics, {len(covered_all)}/{len(bank)} papers covered ({pct}%)")
    print("  run scripts/resolve_links.py next to resolve {{topic:...}} placeholders")
    return 0


if __name__ == "__main__":
    sys.exit(main())
