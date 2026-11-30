"""Build the assignment PDF from compte_rendu.md (requires reportlab)."""

from __future__ import annotations

import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable, Image, KeepTogether, Paragraph, Preformatted, SimpleDocTemplate,
    Spacer, Table, TableStyle,
)


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "compte_rendu.md"
OUTPUT = ROOT / "output" / "pdf" / "compte_rendu.pdf"


def markup(line: str) -> str:
    value = html.escape(line)
    return re.sub(r"`([^`]+)`", r'<font name="Courier">\1</font>', value)


def build() -> Path:
    styles = getSampleStyleSheet()
    styles["Normal"].fontSize = 9
    styles["Normal"].leading = 13
    styles["Normal"].spaceAfter = 7
    styles["Heading1"].fontSize = 16
    styles["Heading1"].spaceBefore = 18
    styles["Heading1"].spaceAfter = 9
    styles["Heading2"].fontSize = 11
    styles["Heading2"].spaceBefore = 12
    styles["Heading2"].spaceAfter = 6
    styles["Title"].fontSize = 22
    styles["Title"].spaceAfter = 15
    styles["Code"].fontName = "Courier"
    styles["Code"].fontSize = 8
    styles["Code"].leading = 11
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    story = []
    paragraph = []
    table = []
    code = []
    in_code = False

    def flush_paragraph() -> None:
        if paragraph:
            story.append(Paragraph(markup(" ".join(paragraph)), styles["Normal"]))
            paragraph.clear()

    def flush_table() -> None:
        if not table:
            return
        rows = [row for row in table if not all(re.fullmatch(r"[-: ]+", cell) for cell in row)]
        cells = [[Paragraph(markup(cell), styles["Normal"]) for cell in row] for row in rows]
        item = Table(cells, colWidths=[2 * cm, 14.4 * cm], repeatRows=1, hAlign="LEFT")
        item.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eff6")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.HexColor("#55718e")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f9fb")]),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ]))
        story.extend([item, Spacer(1, 9)])
        table.clear()

    for line in lines + [""]:
        if line.startswith("```"):
            flush_paragraph()
            flush_table()
            if in_code:
                story.append(Preformatted("\n".join(code), styles["Code"]))
                story.append(Spacer(1, 8))
                code.clear()
            in_code = not in_code
        elif in_code:
            code.append(line)
        elif line.startswith("|"):
            flush_paragraph()
            table.append([cell.strip() for cell in line.strip("|").split("|")])
        elif line.startswith("!["):
            flush_paragraph()
            flush_table()
            match = re.match(r"!\[(.*)\]\((.*)\)", line)
            if match:
                path = ROOT / match.group(2)
                if not path.exists():
                    raise FileNotFoundError(path)
                picture = Image(str(path), width=15.6 * cm, height=9.75 * cm)
                story.append(KeepTogether([picture, Paragraph(html.escape(match.group(1)), styles["Normal"])]))
                story.append(Spacer(1, 8))
        elif line.startswith("# "):
            flush_paragraph()
            flush_table()
            story.append(Paragraph(markup(line[2:]), styles["Title"]))
            story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#55718e")))
        elif line.startswith("## "):
            flush_paragraph()
            flush_table()
            story.append(Paragraph(markup(line[3:]), styles["Heading1"]))
        elif line.startswith("### "):
            flush_paragraph()
            flush_table()
            story.append(Paragraph(markup(line[4:]), styles["Heading2"]))
        elif not line.strip():
            flush_paragraph()
            flush_table()
        else:
            paragraph.append(line.strip())

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(str(OUTPUT), pagesize=A4, rightMargin=2.2 * cm,
                                 leftMargin=2.2 * cm, topMargin=1.8 * cm,
                                 bottomMargin=1.7 * cm)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#657488"))
        canvas.drawRightString(A4[0] - 2.2 * cm, 1 * cm, str(doc.page))
        canvas.restoreState()

    document.build(story, onFirstPage=footer, onLaterPages=footer)
    return OUTPUT


if __name__ == "__main__":
    print(build())
