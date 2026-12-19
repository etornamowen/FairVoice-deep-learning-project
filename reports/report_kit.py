"""Render one content model (a list of blocks) to Word (.docx) and to print HTML -> PDF.

Block types:
  ("title", dict)            title page fields
  ("h1"|"h2"|"h3", text)     headings (numbering is part of the text)
  ("p", text)                paragraph; **bold** and *italic* inline markup, [n] citations kept as text
  ("bullets", [text, ...])
  ("eq", text, label)        display equation (plain text / Unicode maths) with label "(n)"
  ("fig", path, caption, width_cm)
  ("table", header, rows, caption, col_widths_cm | None)
  ("refs", [text, ...])      numbered reference list
  ("pagebreak",)
"""
from __future__ import annotations

import base64
import html
import re
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BODY_FONT = "Calibri"
BODY_PT = 10
ACCENT = RGBColor(0x1F, 0x3A, 0x5F)
INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")


# --------------------------------------------------------------------------- DOCX
def _runs(par, text, size=None, color=None):
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**"):
            r = par.add_run(part[2:-2]); r.bold = True
        elif part.startswith("*"):
            r = par.add_run(part[1:-1]); r.italic = True
        elif part.startswith("`"):
            r = par.add_run(part[1:-1]); r.font.name = "Consolas"
        else:
            r = par.add_run(part)
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = color


def _field(par, instr):
    r = par.add_run()
    for tag, attr in [("w:fldChar", {"w:fldCharType": "begin"}), ("w:instrText", None), ("w:fldChar", {"w:fldCharType": "end"})]:
        el = OxmlElement(tag)
        if attr:
            for k, v in attr.items():
                el.set(qn(k), v)
        else:
            el.set(qn("xml:space"), "preserve"); el.text = instr
        r._r.append(el)


def _shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def _keep_with_next(par):
    pPr = par._p.get_or_add_pPr()
    el = OxmlElement("w:keepNext")
    pPr.append(el)


def to_docx(blocks, out: Path, root: Path):
    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    for side in ["left_margin", "right_margin"]:
        setattr(sec, side, Cm(1.9))
    sec.top_margin, sec.bottom_margin = Cm(1.7), Cm(1.7)
    st = doc.styles["Normal"]
    st.font.name = BODY_FONT; st.font.size = Pt(BODY_PT)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
    st.paragraph_format.space_after = Pt(3); st.paragraph_format.line_spacing = 1.05
    for lvl, size in [(1, 14), (2, 12), (3, 11)]:
        h = doc.styles[f"Heading {lvl}"]
        h.font.name = BODY_FONT; h.font.size = Pt(size); h.font.color.rgb = ACCENT; h.font.bold = True
        h.element.rPr.rFonts.set(qn("w:asciiTheme"), "") if False else None
        rf = h.element.rPr.rFonts
        for a in ["w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"]:
            rf.set(qn(a), BODY_FONT)
        for a in ["w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"]:
            if rf.get(qn(a)) is not None:
                del rf.attrib[qn(a)]
        h.paragraph_format.space_before = Pt(10 if lvl == 1 else 7); h.paragraph_format.space_after = Pt(3)
    sec.different_first_page_header_footer = True
    fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _runs(fp, "Page ", size=9); _field(fp, "PAGE")
    for r in fp.runs:
        r.font.size = Pt(9)

    for b in blocks:
        kind = b[0]
        if kind == "title":
            t = b[1]
            for _ in range(5):
                doc.add_paragraph()
            for text, size, bold in [(t["institution"], 13, True), (t["faculty"], 11, False), ("", 11, False),
                                     (t["course"], 12, True), (t["option"], 11, False), ("", 11, False),
                                     (t["title"], 22, True), (t["subtitle"], 13, False), ("", 11, False), ("", 11, False)]:
                p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                if text:
                    r = p.add_run(text); r.font.size = Pt(size); r.bold = bold
                    if size >= 13:
                        r.font.color.rgb = ACCENT
            tab = doc.add_table(rows=0, cols=2); tab.alignment = WD_TABLE_ALIGNMENT.CENTER
            for k, v in t["fields"]:
                row = tab.add_row().cells
                row[0].text = k; row[1].text = v
                row[0].paragraphs[0].runs[0].bold = True
                row[0].width, row[1].width = Cm(4.5), Cm(8.5)
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        elif kind in ("h1", "h2", "h3"):
            doc.add_heading(b[1], level=int(kind[1]))
        elif kind == "p":
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            _runs(p, b[1])
        elif kind == "bullets":
            for item in b[1]:
                p = doc.add_paragraph(style="List Bullet"); p.paragraph_format.space_after = Pt(2)
                _runs(p, item)
        elif kind == "eq":
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(b[1]); r.font.name = "Cambria Math"; r.italic = True
            if len(b) > 2 and b[2]:
                r2 = p.add_run(f"\t\t{b[2]}"); r2.font.size = Pt(BODY_PT)
        elif kind == "fig":
            _, rel, cap, width = b
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0); _keep_with_next(p)
            p.add_run().add_picture(str(root / rel), width=Cm(width))
            c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
            c.paragraph_format.space_after = Pt(8)
            _runs(c, cap, size=8.5, color=RGBColor(0x40, 0x40, 0x40))
        elif kind == "table":
            _, header, rows, cap, widths = b
            c = doc.add_paragraph(); _keep_with_next(c); c.paragraph_format.space_before = Pt(4)
            _runs(c, cap, size=8.5, color=RGBColor(0x40, 0x40, 0x40))
            t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for j, h in enumerate(header):
                cell = t.rows[0].cells[j]; cell.text = ""
                _runs(cell.paragraphs[0], f"**{h}**", size=8)
                _shade(cell, "DCE6F0")
            for row in rows:
                cells = t.add_row().cells
                for j, v in enumerate(row):
                    cells[j].text = ""
                    _runs(cells[j].paragraphs[0], str(v), size=8)
            for row in t.rows:
                for j, cell in enumerate(row.cells):
                    cell.paragraphs[0].paragraph_format.space_after = Pt(0)
                    if widths:
                        cell.width = Cm(widths[j])
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
        elif kind == "refs":
            for i, r in enumerate(b[1], 1):
                p = doc.add_paragraph(); p.paragraph_format.left_indent = Cm(0.8)
                p.paragraph_format.first_line_indent = Cm(-0.8); p.paragraph_format.space_after = Pt(1)
                _runs(p, f"[{i}]\t{r}", size=8)
        elif kind == "pagebreak":
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    doc.save(out)


# --------------------------------------------------------------------------- HTML / PDF
CSS = """
@page { size: A4; margin: 17mm 19mm 17mm 19mm;
        @bottom-center { content: "Page " counter(page); font: 9pt Calibri, Carlito, Arial, sans-serif; color: #444; } }
@page :first { @bottom-center { content: none; } }
body { font-family: Calibri, Carlito, "Segoe UI", Arial, sans-serif; font-size: 10pt; line-height: 1.27; color: #111; background: #fff; }
h1, h2, h3 { color: #1F3A5F; font-weight: 700; page-break-after: avoid; break-after: avoid; }
h1 { font-size: 14pt; margin: 13pt 0 3pt; } h2 { font-size: 12pt; margin: 9pt 0 3pt; } h3 { font-size: 11pt; margin: 7pt 0 2pt; }
p { text-align: justify; margin: 0 0 4pt; }
ul { margin: 0 0 4pt 0; padding-left: 16pt; } li { margin-bottom: 2pt; text-align: justify; }
.eq { text-align: center; font-family: "Cambria Math", "STIX Two Math", Cambria, serif; font-style: italic; margin: 5pt 0; position: relative; }
.eq .lab { position: absolute; right: 0; font-style: normal; font-family: Calibri, Arial, sans-serif; }
figure { margin: 6pt 0 8pt; text-align: center; break-inside: avoid; page-break-inside: avoid; }
figure img { max-width: 100%; }
figcaption, .tcap { font-size: 8.5pt; color: #404040; text-align: center; margin-top: 2pt; }
.tcap { text-align: left; margin: 6pt 0 2pt; break-after: avoid; }
table { border-collapse: collapse; margin: 0 auto 8pt; font-size: 8pt; } tr { break-inside: avoid; }
th, td { border: 0.6pt solid #888; padding: 1.5pt 4pt; text-align: left; }
th { background: #DCE6F0; }
.refs p { font-size: 8pt; text-indent: -22pt; padding-left: 22pt; margin: 0 0 1.5pt; text-align: left; }
.title { text-align: center; padding-top: 70mm; page-break-after: always; }
.title .inst { font-size: 13pt; font-weight: 700; color: #1F3A5F; }
.title .big { font-size: 22pt; font-weight: 700; color: #1F3A5F; margin: 18pt 0 4pt; }
.title table { margin-top: 30pt; font-size: 10.5pt; } .title td { border: none; padding: 2pt 10pt; }
.pb { page-break-after: always; }
"""


def _inline_html(t: str) -> str:
    t = html.escape(t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", t)
    return re.sub(r"`([^`]+)`", r"<code style='font-size:0.92em'>\1</code>", t)


def to_html(blocks, out: Path, root: Path, title: str):
    h = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{CSS}</style></head><body>"]
    for b in blocks:
        k = b[0]
        if k == "title":
            t = b[1]
            rows = "".join(f"<tr><td><b>{html.escape(a)}</b></td><td>{html.escape(v)}</td></tr>" for a, v in t["fields"])
            h.append(f"<div class='title'><div class='inst'>{t['institution']}</div><div>{t['faculty']}</div><br>"
                     f"<div><b>{t['course']}</b></div><div>{t['option']}</div><div class='big'>{t['title']}</div>"
                     f"<div style='font-size:13pt'>{t['subtitle']}</div><table style='margin-left:auto;margin-right:auto'>{rows}</table></div>")
        elif k in ("h1", "h2", "h3"):
            h.append(f"<{k}>{_inline_html(b[1])}</{k}>")
        elif k == "p":
            h.append(f"<p>{_inline_html(b[1])}</p>")
        elif k == "bullets":
            h.append("<ul>" + "".join(f"<li>{_inline_html(x)}</li>" for x in b[1]) + "</ul>")
        elif k == "eq":
            lab = f"<span class='lab'>{b[2]}</span>" if len(b) > 2 and b[2] else ""
            h.append(f"<div class='eq'>{html.escape(b[1])}{lab}</div>")
        elif k == "fig":
            _, rel, cap, width = b
            data = base64.b64encode((root / rel).read_bytes()).decode()
            h.append(f"<figure><img src='data:image/png;base64,{data}' style='width:{width}cm'><figcaption>{_inline_html(cap)}</figcaption></figure>")
        elif k == "table":
            _, header, rows, cap, _w = b
            body = "".join("<tr>" + "".join(f"<td>{_inline_html(str(v))}</td>" for v in r) + "</tr>" for r in rows)
            keep = " style='break-inside:avoid;page-break-inside:avoid'" if len(rows) <= 8 else ""
            h.append(f"<div class='tcap'>{_inline_html(cap)}</div><table{keep}><thead><tr>" + "".join(f"<th>{html.escape(x)}</th>" for x in header)
                     + f"</tr></thead><tbody>{body}</tbody></table>")
        elif k == "refs":
            h.append("<div class='refs'>" + "".join(f"<p>[{i}]&nbsp;&nbsp;{_inline_html(r)}</p>" for i, r in enumerate(b[1], 1)) + "</div>")
        elif k == "pagebreak":
            h.append("<div class='pb'></div>")
    h.append("</body></html>")
    out.write_text("".join(h), encoding="utf-8")


def html_to_pdf(html_path: Path, pdf_path: Path) -> None:
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", f"file://{html_path}"], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)


def word_page_count(docx_path: Path) -> int | None:
    """Ask Microsoft Word (if installed) how many pages the .docx renders to."""
    script = f'''tell application "Microsoft Word"
    open POSIX file "{docx_path}"
    set n to compute statistics document 1 statistic statistic pages
    close document 1 saving no
    return n
end tell'''
    try:
        r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=180)
        return int(r.stdout.strip()) if r.returncode == 0 else None
    except Exception:
        return None


def pdf_page_count(pdf_path: Path) -> int:
    data = pdf_path.read_bytes()
    return len(re.findall(rb"/Type\s*/Page[^s]", data))
