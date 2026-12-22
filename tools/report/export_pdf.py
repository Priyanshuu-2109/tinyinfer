"""Export a Markdown document to PDF: Markdown -> HTML -> headless Chrome.

    python tools/report/export_pdf.py docs/REPORT.md        # writes docs/REPORT.pdf

Chrome is started with its own temporary profile, so it never touches a running browser.
"""

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

from markdown_it import MarkdownIt

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

REPOSITORY = "https://github.com/Priyanshuu-2109/tinyinfer/blob/main/"
ROOT = Path(__file__).resolve().parents[2]

STYLE = """
@page { size: A4; margin: 18mm 17mm; }
body { font: 10.5pt/1.5 -apple-system, "Helvetica Neue", sans-serif; color: #1a1a1a; }
h1 { font-size: 21pt; line-height: 1.2; margin: 0 0 8pt; }
h2 { font-size: 15pt; margin: 22pt 0 6pt; padding-bottom: 3pt; border-bottom: 1px solid #d8d8d8; }
h3 { font-size: 12pt; margin: 14pt 0 4pt; }
h1, h2, h3, h4 { break-after: avoid; }
table { border-collapse: collapse; margin: 8pt 0; font-size: 9pt; width: 100%; }
th, td { border-bottom: 1px solid #dcdcdc; padding: 3pt 6pt; text-align: left; vertical-align: top; }
th { border-bottom: 1.5px solid #888; }
tr, img, pre { break-inside: avoid; }
code { font: 9pt Menlo, monospace; background: #f3f3f3; padding: 0 2pt; border-radius: 2pt; }
pre { background: #f6f6f6; padding: 7pt 9pt; border-radius: 4pt; white-space: pre-wrap; }
pre code { background: none; padding: 0; font-size: 8pt; line-height: 1.4; }
img { max-width: 100%; display: block; margin: 8pt auto; }
a { color: #1b57b8; text-decoration: none; }
blockquote { margin: 8pt 0; padding-left: 10pt; border-left: 3px solid #ccc; color: #444; }
"""


def slug(title):
    """GitHub's rule for heading anchors, so that links within the document keep working."""
    return re.sub(r"[^\w\- ]", "", title.lower()).strip().replace(" ", "-")


def to_html(source):
    parser = MarkdownIt("commonmark", {"html": True}).enable("table")
    tokens = parser.parse(source.read_text())
    for heading, content in zip(tokens, tokens[1:]):
        if heading.type == "heading_open":
            heading.attrSet("id", slug(content.content))
    for token in (child for t in tokens for child in t.children or []):
        link = token.attrGet("href") if token.type == "link_open" else None
        if link and not re.match(r"https?:|#", link):  # a local path would only work on this computer
            path, _, anchor = link.partition("#")
            target = (source.parent / path).resolve().relative_to(ROOT)
            token.attrSet("href", f"{REPOSITORY}{target}" + (f"#{anchor}" if anchor else ""))
    body = parser.renderer.render(tokens, parser.options, {})
    return f'<!doctype html><meta charset="utf-8"><title>{source.stem}</title><style>{STYLE}</style>{body}'


def main():
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("markdown", type=Path)
    source = arguments.parse_args().markdown.resolve()
    target = source.with_suffix(".pdf")

    # The page is written next to the document so that its relative image paths resolve.
    with tempfile.TemporaryDirectory() as profile, tempfile.NamedTemporaryFile(
        "w", suffix=".html", dir=source.parent
    ) as page:
        page.write(to_html(source))
        page.flush()
        subprocess.run(
            [CHROME, "--headless", "--disable-gpu", f"--user-data-dir={profile}", "--no-pdf-header-footer",
             f"--print-to-pdf={target}", Path(page.name).as_uri()],
            check=True, capture_output=True, timeout=120,
        )  # fmt: skip
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
