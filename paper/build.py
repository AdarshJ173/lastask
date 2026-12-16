"""Build the paper: PDF (IEEE two-column, WeasyPrint) and the web page.

    python paper/build.py
Outputs docs/paper/index.html and docs/paper/lastask-bitcut-paper.pdf.
"""
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
SITE = "https://adarshj173.github.io/lastask/"
TITLE = ("Counting the Bits: An Exact Stopping Receipt for Binary Feedback and a "
         "Pre-registered Test of Bayesian Subspace Post-Training")
PDF_NAME = "lastask-bitcut-paper.pdf"


def body():
    b = (ROOT / "paper" / "body.html").read_text()
    p2 = ROOT / "paper" / "phase2.html"
    if p2.exists():
        b = b.replace("<!--PHASE2-->", p2.read_text())
    ab = ROOT / "paper" / "abstract_p2.txt"
    if ab.exists():
        b = b.replace("<!--ABSTRACT_P2-->", ab.read_text().strip())
    return b


def split_header(b):
    m = re.search(r"(<header.*?</header>)", b, re.S)
    return m.group(1), b[m.end():]


def copy_figs():
    out = DOCS / "paper" / "figs"
    out.mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "figs" / "out").glob("*"):
        shutil.copy(f, out / f.name)
    site_figs = DOCS / "figs"
    site_figs.mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "figs" / "out").glob("*"):
        if f.suffix in (".svg", ".png"):
            shutil.copy(f, site_figs / f.name)


def build_pdf(b):
    from weasyprint import HTML, CSS
    head, rest = split_header(b)
    # WeasyPrint only spans columns for direct children of the multicol box
    rest = re.sub(r"</?section[^>]*>", "", rest)
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{TITLE}</title>
<meta name="author" content="A. Adarsh Jagannath, Prashlesh Pratap Singh, Rushikesh Mule"></head><body>{head}<div class="paper-body">{rest}</div></body></html>"""
    out = DOCS / "paper" / PDF_NAME
    HTML(string=html, base_url=str(DOCS / "paper") + "/").write_pdf(
        out, stylesheets=[CSS(filename=str(ROOT / "paper" / "print.css"))])
    return out


def build_web(b):
    tpl = (ROOT / "paper" / "web_template.html").read_text()
    head, rest = split_header(b)
    html = tpl.replace("{{TITLE}}", TITLE).replace("{{HEADER}}", head).replace("{{BODY}}", rest)
    (DOCS / "paper" / "index.html").write_text(html)


def build_llms_full():
    """docs/llms-full.txt: llms.txt followed by RESULTS.md and PREREGISTRATION.md, verbatim."""
    parts = [(DOCS / "llms.txt").read_text().rstrip()]
    for name in ("RESULTS.md", "PREREGISTRATION.md"):
        parts.append(f"\n\n---\n\n# Full text of {name} "
                     f"(https://github.com/AdarshJ173/lastask/blob/main/{name})\n\n"
                     + (ROOT / name).read_text().strip())
    (DOCS / "llms-full.txt").write_text("".join(parts) + "\n")


if __name__ == "__main__":
    build_llms_full()
    b = body()
    copy_figs()
    print(build_pdf(b))
    build_web(b)
    print("web ok")
