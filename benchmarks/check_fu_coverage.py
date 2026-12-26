"""Check the Fu crosswalk against numbered captions in local copies of the PDFs.

Page numbers are the ones printed on the pages, not the positions in the file.

Usage: python -m benchmarks.check_fu_coverage article.pdf supplement.pdf dissertation.pdf
"""

import re
import subprocess
import sys
from pathlib import Path

AUDIT = Path(__file__).parents[1] / "docs/FU_COVERAGE.md"
THESIS_CAPTION = re.compile(r"(Figure|Table) ([0-9A-Z]+\.\d+):")
PAPER_CAPTION = re.compile(r"(FIG\.|TABLE) (\d+|[IVX]+)[.:]")

PRINTED_PAGE = re.compile(r"(?:014303-)?(\d+)")


def printed_page(text):
    """Number at the foot of a page, such as 58 or 014303-5, or else at its head as in the supplement."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in (lines[-1], lines[0]):
        if m := PRINTED_PAGE.fullmatch(line):
            return int(m[1])
    raise ValueError(f"no printed page number between {lines[0]!r} and {lines[-1]!r}")


def captions(pdf, thesis):
    pages = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"]).decode().split("\f")
    found = {}
    for text in pages:
        for kind, num in (THESIS_CAPTION if thesis else PAPER_CAPTION).findall(text):
            page = printed_page(text)
            kind = "Fig." if kind in ("Figure", "FIG.") else "Table"
            key = kind, num
            if key in found:
                # The Chapter 3 explanation on p. 28 repeats the caption number.
                if thesis and key == ("Fig.", "3.1") and found[key] == 28 and page == 30:
                    found[key] = page
                    continue
                raise ValueError(f"duplicate {key} in {pdf}, pages {found[key]} and {page}")
            found[key] = page
    return found


def inventory(lines):
    covered = {}
    for row in lines.splitlines():
        if not row.startswith(("| Fig.", "| Table ")):
            continue
        _, label, page, status, description, _end = row.split("|")
        if (
            status.strip() not in {"DFT", "Partial", "Model", "Count", "Reference", "Open"}
            or not description.strip()
        ):
            raise ValueError(row)
        for what, num in re.findall(r"(Fig\.|Table) ([\d.IVXAB]+)", label):
            key = what, num
            if key in covered and key == ("Fig.", "6") and "6(b)" in label and covered[key] == int(page):
                continue
            if key in covered:
                raise ValueError(f"duplicate row {key}")
            covered[key] = int(page)
    return covered


def main():
    text = AUDIT.read_text()
    links = re.findall(r"\]\(([^)]+)\)", text)
    for link in links:
        if "://" not in link and not (AUDIT.parent / link).is_file():
            raise ValueError(f"missing file {link}")
    sources = sys.argv[1:]
    if len(sources) != 3:
        raise SystemExit(__doc__)
    sections = [
        text.split("## Main text")[1].split("## Supplemental")[0],
        text.split("## Supplemental")[1].split("## Dissertation")[0],
        text.split("### Chapters 2–5")[1],
    ]
    for i, (pdf, section, total) in enumerate(zip(sources, sections, [13, 9, 51], strict=True)):
        actual = captions(pdf, i == 2)
        mapped = inventory(section)
        if len(actual) != total or actual != mapped:
            raise ValueError(
                f"{pdf}: differences in captions or pages {actual.items() ^ mapped.items()}"
            )
        print(pdf, len(actual), "captions")
    print("73 numbered targets, all pages matched,", len(set(links)), "distinct linked files")


if __name__ == "__main__":
    main()
