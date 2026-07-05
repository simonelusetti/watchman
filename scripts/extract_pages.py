#!/usr/bin/env python3
"""
extract_pages.py — render specific PDF pages to PNG images.

Usage:
    python scripts/extract_pages.py <id> <page> [<page> ...] [--dpi N]
    python scripts/extract_pages.py <id> <page> --crop x0,y0,x1,y1 --name LABEL [--dpi N]

Examples:
    python scripts/extract_pages.py attention_all_you_need 3 5 7
    python scripts/extract_pages.py attention_all_you_need 3 --dpi 300
    python scripts/extract_pages.py attention_all_you_need 3 \
        --crop 0.25,0.08,0.75,0.55 --name fig1_architecture

What it does:
    Renders the given 1-indexed page numbers from pdfs/{id}.pdf to PNG images
    under presentations/{id}/figures/page_{n}.png. Purely mechanical — it does
    not detect, crop, or identify figures on its own. Deciding *which* page
    holds the figure you want is the skill's job (read the PDF text, find the
    caption, get the page number), not this script's.

    Optional --crop takes a bounding box as four floats in [0,1], fractions of
    page width/height (x0,y0,x1,y1 = left,top,right,bottom), and renders only
    that region instead of the whole page. Meant to be used after a first,
    uncropped render has been visually inspected (e.g. via the Read tool) to
    find the box — --crop only accepts a single page at a time and requires
    --name to disambiguate the output filename from the full-page render.

Output:
    presentations/{id}/figures/page_{n}.png             full-page render
    presentations/{id}/figures/page_{n}_{name}.png      cropped render
    reports/extract_pages_report.json                   machine-readable result log

Requires: PyMuPDF (pip install pymupdf --break-system-packages)
No network access needed — safe to run in the sandbox.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    import fitz  # PyMuPDF
except ImportError:
    print("Missing dependency: PyMuPDF")
    print("Install with: pip install pymupdf --break-system-packages")
    sys.exit(1)

sys.path.insert(0, str(Path(__file__).parent))
from utils import print_table

ROOT          = Path(__file__).parent.parent
PDFS          = ROOT / "pdfs"
PRESENTATIONS = ROOT / "presentations"
REPORTS       = ROOT / "reports"
REPORT        = REPORTS / "extract_pages_report.json"

DEFAULT_DPI = 200


def parse_args(argv: list[str]) -> tuple[str, list[int], int, tuple[float, float, float, float] | None, str | None]:
    if not argv:
        print(__doc__)
        sys.exit(1)

    argv = list(argv)
    dpi = DEFAULT_DPI
    if "--dpi" in argv:
        i = argv.index("--dpi")
        try:
            dpi = int(argv[i + 1])
        except (IndexError, ValueError):
            print("--dpi requires an integer value")
            sys.exit(1)
        del argv[i:i + 2]

    crop = None
    if "--crop" in argv:
        i = argv.index("--crop")
        try:
            parts = [float(x) for x in argv[i + 1].split(",")]
            if len(parts) != 4:
                raise ValueError
            crop = tuple(parts)
        except (IndexError, ValueError):
            print("--crop requires four comma-separated floats: x0,y0,x1,y1")
            sys.exit(1)
        del argv[i:i + 2]
        if not all(0.0 <= v <= 1.0 for v in crop) or crop[0] >= crop[2] or crop[1] >= crop[3]:
            print("--crop values must be in [0,1] with x0<x1 and y0<y1")
            sys.exit(1)

    name = None
    if "--name" in argv:
        i = argv.index("--name")
        try:
            name = argv[i + 1]
        except IndexError:
            print("--name requires a value")
            sys.exit(1)
        del argv[i:i + 2]

    paper_id  = argv[0]
    pages_raw = argv[1:]
    if not pages_raw:
        print("At least one page number is required.")
        sys.exit(1)

    try:
        pages = sorted({int(p) for p in pages_raw})
    except ValueError:
        print(f"Page numbers must be integers, got: {pages_raw}")
        sys.exit(1)

    if any(p < 1 for p in pages):
        print("Page numbers are 1-indexed and must be >= 1.")
        sys.exit(1)

    if crop is not None and len(pages) != 1:
        print("--crop only accepts a single page at a time.")
        sys.exit(1)

    if crop is not None and not name:
        print("--crop requires --name to disambiguate the output filename.")
        sys.exit(1)

    return paper_id, pages, dpi, crop, name


def render_pages(paper_id: str, pages: list[int], dpi: int,
                  crop: tuple[float, float, float, float] | None = None,
                  name: str | None = None) -> dict:
    pdf_path = PDFS / f"{paper_id}.pdf"
    if not pdf_path.exists():
        print(f"No PDF found at pdfs/{paper_id}.pdf")
        sys.exit(1)

    doc = fitz.open(pdf_path)
    total_pages = doc.page_count

    out_dir = PRESENTATIONS / paper_id / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    rendered     = []
    out_of_range = []
    mat = fitz.Matrix(dpi / 72, dpi / 72)

    for p in pages:
        if p > total_pages:
            out_of_range.append(p)
            continue
        page = doc[p - 1]  # convert to 0-indexed
        clip = None
        if crop is not None:
            pw, ph = page.rect.width, page.rect.height
            x0, y0, x1, y1 = crop
            clip = fitz.Rect(x0 * pw, y0 * ph, x1 * pw, y1 * ph)
        pix = page.get_pixmap(matrix=mat, clip=clip)
        suffix = f"_{name}" if name else ""
        out_path = out_dir / f"page_{p}{suffix}.png"
        # pix.save() unlinks the destination before writing, which the bank's
        # storage rejects for files that already exist (no delete/overwrite-
        # by-replace). Truncate-in-place via a plain file handle instead.
        with open(out_path, "wb") as f:
            f.write(pix.tobytes("png"))
        rendered.append({
            "page": p,
            "path": str(out_path.relative_to(ROOT)),
            "width": pix.width,
            "height": pix.height,
            "crop": crop,
        })

    doc.close()

    return {
        "id": paper_id,
        "rendered_at": datetime.now(timezone.utc).isoformat(),
        "dpi": dpi,
        "pdf_total_pages": total_pages,
        "requested_pages": pages,
        "rendered": rendered,
        "out_of_range": out_of_range,
    }


def main():
    paper_id, pages, dpi, crop, name = parse_args(sys.argv[1:])
    result = render_pages(paper_id, pages, dpi, crop, name)

    REPORTS.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2))

    rows = [(r["page"], r["path"], f'{r["width"]}x{r["height"]}') for r in result["rendered"]]
    print(f"Rendered {len(result['rendered'])}/{len(pages)} page(s) from "
          f"{paper_id}.pdf ({result['pdf_total_pages']} pages total).")
    if rows:
        print_table(["Page", "Output", "Size"], rows, ["<", "<", "<"])

    if result["out_of_range"]:
        print(f"\nOut of range (PDF has {result['pdf_total_pages']} pages): "
              f"{result['out_of_range']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
