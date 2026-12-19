"""Build ``paper/iim_ru.docx`` (+ .doc and .pdf via LibreOffice) from ``iim_ru.md``: 14 pt, 1.5 spacing (almanac rules)."""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
FONT = "Times New Roman"


def set_font(style, size, bold=None):
    style.font.name, style.font.size, style.font.color.rgb = FONT, Pt(size), RGBColor(0, 0, 0)
    rf = style.element.get_or_add_rPr().get_or_add_rFonts()
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), FONT)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        rf.attrib.pop(qn(a), None)
    if bold is not None:
        style.font.bold = bold
    style.font.italic = False


def nbsp(t):
    """Non-breaking spaces in numbers with units, initials, years and 'n из m'."""
    t = re.sub(r"п\. п\.", "п.\u00a0п.", t)
    t = re.sub(r"(?<=\d) (?=%|п\.|г\.|гг\.|из|лет|\d{3}\b)", "\u00a0", t)
    t = re.sub(r"(?<=\b[А-ЯЁ]\.) (?=[А-ЯЁ])", "\u00a0", t)
    return re.sub(r"(?<=[рт]\w[сб]\.) (?=\d)", "\u00a0", t)


def runs(p, text, size=None, bold=False):
    text = nbsp(text)
    for part in re.split(r"(\*\*.+?\*\*|\*.+?\*)", text):
        if not part:
            continue
        b, i = part.startswith("**"), part.startswith("*") and not part.startswith("**")
        r = p.add_run(part.strip("*") if b or i else part)
        r.bold, r.italic = (b or bold) or None, i or None
        if size:
            r.font.size = Pt(size)


def fmt(p, align=AL.JUSTIFY, indent=1.25, before=0, after=0, line=1.5, keep=False, hang=False):
    f = p.paragraph_format
    f.alignment, f.space_before, f.space_after, f.line_spacing, f.keep_with_next = align, Pt(before), Pt(after), line, keep
    if hang:
        f.left_indent, f.first_line_indent = Cm(1), Cm(-1)
    else:
        f.first_line_indent = Cm(indent)
    return p


def table(doc, rows):
    cells = [[c.strip() for c in r.strip()[1:-1].split("|")] for r in rows]
    t = doc.add_table(len(cells), len(cells[0]))
    t.style, t.autofit = "Table Grid", False
    need = [max(1.2, 0.55 + 0.215 * max(len(w) for r in cells for w in r[j].split() or [""])) for j in range(len(cells[0]))]
    spare = max(0.0, 16.5 - sum(need)) / len(need)
    for j, w in enumerate(need):
        t.columns[j].width = Cm(w + spare)
        for c in t.columns[j].cells:
            c.width = Cm(w + spare)
    for i, row in enumerate(cells):
        assert len(row) == len(cells[0]), row
        tr = t.rows[i]._tr.get_or_add_trPr()
        tr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            tr.append(OxmlElement("w:tblHeader"))
        for j, c in enumerate(row):
            p = fmt(t.cell(i, j).paragraphs[0], AL.LEFT if j == 0 else AL.CENTER, 0, line=1.0, keep=i < len(cells) - 1)
            runs(p, c, 11, bold=i == 0)


def build() -> Path:
    doc = Document()
    s = doc.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin, s.right_margin, s.top_margin, s.bottom_margin = Cm(2.5), Cm(2), Cm(2), Cm(2)
    set_font(doc.styles["Normal"], 14)
    for k in (1, 2):
        set_font(doc.styles[f"Heading {k}"], 14, True)
    set_font(doc.styles["Title"], 16, True)
    for e in list(doc.styles["Title"].element.iter(qn("w:pBdr"))):
        e.getparent().remove(e)
    p = s.footer.paragraphs[0]
    p.alignment = AL.CENTER
    for kind in ("begin", None, "end"):
        el = OxmlElement("w:fldChar" if kind else "w:instrText")
        if kind:
            el.set(qn("w:fldCharType"), kind)
        else:
            el.text = "PAGE"
        p.add_run()._r.append(el)
    blocks = re.split(r"\n\s*\n", (HERE / "iim_ru.md").read_text(encoding="utf-8").strip())
    bib = False
    for b in blocks:
        if b.startswith("# "):
            fmt(doc.add_paragraph(b[2:], style="Title"), AL.CENTER, 0, after=12, line=1.15)
        elif b.startswith("### "):
            fmt(doc.add_paragraph(b[4:], style="Heading 2"), AL.LEFT, 0, 12, 4, keep=True)
        elif b.startswith("## "):
            bib = b == "## Библиография"
            fmt(doc.add_paragraph(b[3:], style="Heading 1"), AL.LEFT, 0, 16, 6, keep=True)
        elif b.startswith("@author "):
            runs(fmt(doc.add_paragraph(), AL.CENTER, 0, after=12), b[8:])
        elif b.startswith("@abstract "):
            runs(fmt(doc.add_paragraph(), after=6), b[10:])
        elif b.startswith("@note "):
            runs(fmt(doc.add_paragraph(), indent=0, after=12, line=1.0), b[6:], 12)
        elif b.startswith("**Таблица"):
            runs(fmt(doc.add_paragraph(), AL.LEFT, 0, 12, 6, 1.0, keep=True), b)
        elif b.startswith("|"):
            table(doc, b.splitlines())
            fmt(doc.add_paragraph(), line=0.5, indent=0)
        elif b.startswith("!["):
            cap, path = re.fullmatch(r"!\[(.+)\]\((.+)\)", b, re.S).groups()
            p = fmt(doc.add_paragraph(), AL.CENTER, 0, 12, 4, 1.0, keep=True)
            p.add_run().add_picture(str(HERE / path), width=Cm(15.5))
            p._p.find(".//" + qn("wp:docPr")).set("descr", cap)
            runs(fmt(doc.add_paragraph(), AL.CENTER, 0, after=12, line=1.0), cap, 12)
        elif re.match(r"(\d+\.|-) ", b):
            for ln in b.splitlines():
                runs(fmt(doc.add_paragraph()), re.sub(r"^- ", "— ", ln))
        else:
            runs(fmt(doc.add_paragraph(), hang=bib, after=4 if bib else 0), b.replace("\n", " "))
    doc.core_properties.author, doc.core_properties.title = "Ф. И. Филиппов", blocks[0][2:]
    out = HERE / "iim_ru.docx"
    doc.save(out)
    return out


if __name__ == "__main__":
    o = build()
    so = shutil.which("soffice") or r"C:\Program Files\LibreOffice\program\soffice.exe"
    for f in ("doc", "pdf"):
        subprocess.run([so, "--headless", "--convert-to", f, "--outdir", str(HERE), str(o)], check=True, capture_output=True)
