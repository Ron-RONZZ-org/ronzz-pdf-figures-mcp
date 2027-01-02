"""Synthetic PDF fixtures for the detector tests.

Each builder writes one PDF.  The fixtures are generated at test time so no
binary files are committed and the geometry stays in one place.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

PAGE_WIDTH, PAGE_HEIGHT = A4


def _bar_image(path: Path) -> Path:
    image = Image.new("RGB", (300, 200), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    for index in range(6):
        left = 20 + index * 44
        draw.rectangle([left, 20 + index * 8, left + 30, 180], fill=(30 + index * 25, 90, 170))
    image.save(path)
    return path


def _body_text(pdf: canvas.Canvas, top: float = 72, lines: int = 8) -> None:
    pdf.setFont("Helvetica", 10)
    text = "Lorem ipsum dolor sit amet, consectetur adipiscing elit."
    for index in range(lines):
        pdf.drawString(60, PAGE_HEIGHT - top - index * 14, text)


def make_raster_figure(path: Path) -> Path:
    image = _bar_image(path.with_suffix(".png"))
    pdf = canvas.Canvas(str(path), pagesize=A4)
    _body_text(pdf)
    pdf.drawImage(str(image), 150, 220, width=300, height=200)
    pdf.setFont("Helvetica-Oblique", 9)
    pdf.drawString(150, 200, "Figure 1: A raster bar chart used as a fixture.")
    pdf.showPage()
    pdf.save()
    return path


def make_vector_figure(path: Path) -> Path:
    pdf = canvas.Canvas(str(path), pagesize=A4)
    _body_text(pdf)
    pdf.rect(150, 220, 300, 200, stroke=1, fill=0)
    pdf.line(150, 220, 450, 420)
    pdf.line(150, 420, 450, 220)
    pdf.setFont("Helvetica-Oblique", 9)
    pdf.drawString(150, 200, "Figure 2: A vector diagram used as a fixture.")
    pdf.showPage()
    pdf.save()
    return path


def make_table(path: Path) -> Path:
    pdf = canvas.Canvas(str(path), pagesize=A4)
    pdf.setFont("Helvetica-Bold", 10)
    pdf.drawString(60, PAGE_HEIGHT - 72, "Table 1: Results of the fixture experiment.")
    rows = [
        ("Layer", "Complexity", "Path"),
        ("Self-attention", "O(n^2)", "1"),
        ("Recurrent", "O(n)", "n"),
        ("Convolution", "O(k n)", "log n"),
    ]
    top = PAGE_HEIGHT - 110
    for row, values in enumerate(rows):
        y = top - row * 22
        for column, value in enumerate(values):
            pdf.setFont("Helvetica", 9)
            pdf.drawString(64 + column * 140, y, value)
        pdf.line(60, y - 4, 520, y - 4)
    pdf.setFont("Helvetica", 10)
    pdf.drawString(
        60, top - 150, "The table above is followed by body text with a large vertical gap."
    )
    pdf.showPage()
    pdf.save()
    return path


def make_table_heading(path: Path) -> Path:
    """A table whose caption is an all-caps heading without punctuation after the number."""
    pdf = canvas.Canvas(str(path), pagesize=A4)
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawString(70, PAGE_HEIGHT - 72, "TABLE 1")
    pdf.drawString(70, PAGE_HEIGHT - 84, "SPEED ESTIMATES FOR THE VERBS")
    rows = [
        ("Verb", "Mean speed estimate"),
        ("Smashed", "40.8"),
        ("Hit", "34.0"),
    ]
    top = PAGE_HEIGHT - 120
    for row, values in enumerate(rows):
        y = top - row * 22
        for column, value in enumerate(values):
            pdf.setFont("Helvetica", 9)
            pdf.drawString(74 + column * 140, y, value)
        pdf.line(70, y - 4, 360, y - 4)
    pdf.setFont("Helvetica", 10)
    pdf.drawString(60, top - 140, "The table above is followed by body text after a large gap.")
    pdf.showPage()
    pdf.save()
    return path


def _draw_right(pdf: canvas.Canvas, x_right: float, y: float, text: str) -> None:
    pdf.setFont("Helvetica", 9)
    width = pdf.stringWidth(text, "Helvetica", 9)
    pdf.drawString(x_right - width, y, text)


def _draw_centred(pdf: canvas.Canvas, x_center: float, y: float, text: str) -> None:
    pdf.setFont("Helvetica", 9)
    width = pdf.stringWidth(text, "Helvetica", 9)
    pdf.drawString(x_center - width / 2, y, text)


def make_unruled_table(path: Path) -> Path:
    """An unruled whitespace-column table with tight line pitch (Loftus T1)."""
    pdf = canvas.Canvas(str(path), pagesize=A4)
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawString(70, PAGE_HEIGHT - 72, "TABLE 1")
    pdf.drawString(70, PAGE_HEIGHT - 84, "SPEED ESTIMATES FOR THE VERBS")
    rows = [
        ("Verb", "Mean speed estimate"),
        ("Smashed", "40.8"),
        ("Collided", "39.3"),
        ("Bumped", "38.1"),
        ("Hit", "34.0"),
        ("Contacted", "31.8"),
    ]
    top = 120
    for row_index, (label, value) in enumerate(rows):
        y = PAGE_HEIGHT - (top + row_index * 11)
        pdf.setFont("Helvetica", 9)
        pdf.drawString(76, y, label)
        if row_index == 0:
            pdf.drawString(150, y, value)
        else:
            _draw_right(pdf, 200, y, value)
    pdf.setFont("Helvetica", 10)
    pdf.drawString(60, PAGE_HEIGHT - 240, "The table above is followed by body text after a gap.")
    pdf.showPage()
    pdf.save()
    return path


def make_unruled_two_header_rows(path: Path) -> Path:
    """An unruled table with a spanning parent header and a leaf header row."""
    pdf = canvas.Canvas(str(path), pagesize=A4)
    pdf.setFont("Helvetica-Bold", 10)
    pdf.drawString(60, PAGE_HEIGHT - 80, "Table 2: Distribution of responses.")
    _draw_centred(pdf, 226, PAGE_HEIGHT - 104, "Verb condition")
    pdf.setFont("Helvetica", 9)
    pdf.drawString(60, PAGE_HEIGHT - 115, "Response")
    _draw_centred(pdf, 165, PAGE_HEIGHT - 115, "Smashed")
    _draw_centred(pdf, 246, PAGE_HEIGHT - 115, "Hit")
    _draw_centred(pdf, 307, PAGE_HEIGHT - 115, "Control")
    data = [
        ("Yes", "16", "7", "6"),
        ("No", "34", "43", "44"),
    ]
    for row_index, values in enumerate(data):
        y = PAGE_HEIGHT - (126 + row_index * 11)
        pdf.setFont("Helvetica", 9)
        pdf.drawString(70, y, values[0])
        _draw_right(pdf, 175, y, values[1])
        _draw_right(pdf, 247, y, values[2])
        _draw_right(pdf, 330, y, values[3])
    pdf.setFont("Helvetica", 10)
    pdf.drawString(60, PAGE_HEIGHT - 170, "Body text follows the table after a large gap.")
    pdf.showPage()
    pdf.save()
    return path


def make_unruled_span_header(path: Path) -> Path:
    """An unruled table with a three-level header (Loftus T3)."""
    pdf = canvas.Canvas(str(path), pagesize=A4)
    pdf.setFont("Helvetica-Bold", 10)
    pdf.drawString(60, PAGE_HEIGHT - 80, "Table 3: Conditional probability of saying yes.")
    _draw_centred(pdf, 278, PAGE_HEIGHT - 104, "Speed estimate (mph)")
    pdf.setFont("Helvetica", 9)
    pdf.drawString(70, PAGE_HEIGHT - 115, "Verb")
    pdf.drawString(70, PAGE_HEIGHT - 126, "condition")
    _draw_centred(pdf, 187, PAGE_HEIGHT - 126, "1-5")
    _draw_centred(pdf, 263, PAGE_HEIGHT - 126, "6-10")
    _draw_centred(pdf, 333, PAGE_HEIGHT - 126, "11-15")
    _draw_centred(pdf, 389, PAGE_HEIGHT - 126, "16-20")
    data = [
        ("Smashed", ".09", ".27", ".41", ".62"),
        ("Hit", ".06", ".09", ".25", ".50"),
    ]
    for row_index, values in enumerate(data):
        y = PAGE_HEIGHT - (137 + row_index * 11)
        pdf.setFont("Helvetica", 9)
        pdf.drawString(70, y, values[0])
        _draw_right(pdf, 200, y, values[1])
        _draw_right(pdf, 270, y, values[2])
        _draw_right(pdf, 340, y, values[3])
        _draw_right(pdf, 410, y, values[4])
    pdf.setFont("Helvetica", 10)
    pdf.drawString(60, PAGE_HEIGHT - 185, "Body text follows the table after a large gap.")
    pdf.showPage()
    pdf.save()
    return path


def make_table_bottom_caption(path: Path) -> Path:
    """A two-column page with a bottom-half caption and its table below it."""
    pdf = canvas.Canvas(str(path), pagesize=A4)
    pdf.setFont("Helvetica", 10)
    for index in range(24):
        pdf.drawString(60, PAGE_HEIGHT - 500 - index * 12, "Left column body text for the page.")
    for index in range(6):
        pdf.drawString(
            315, PAGE_HEIGHT - 520 - index * 12, "Right column prose line above the caption."
        )
    pdf.drawString(315, PAGE_HEIGHT - 620, "Table 3: Low-caption result.")
    pdf.setFont("Helvetica", 9)
    pdf.drawString(330, PAGE_HEIGHT - 648, "Group")
    _draw_right(pdf, 480, PAGE_HEIGHT - 648, "Score")
    rows = [("A", "1.5"), ("B", "2.5")]
    for row_index, (label, value) in enumerate(rows):
        y = PAGE_HEIGHT - (659 + row_index * 11)
        pdf.setFont("Helvetica", 9)
        pdf.drawString(330, y, label)
        _draw_right(pdf, 480, y, value)
    pdf.showPage()
    pdf.save()
    return path


def make_table_wrapped_cell(path: Path) -> Path:
    """An unruled table whose first-column label wraps onto a second line."""
    pdf = canvas.Canvas(str(path), pagesize=A4)
    pdf.setFont("Helvetica-Bold", 10)
    pdf.drawString(60, PAGE_HEIGHT - 80, "Table 4: Wrapped label.")
    pdf.setFont("Helvetica", 9)
    pdf.drawString(70, PAGE_HEIGHT - 110, "Method")
    _draw_right(pdf, 200, PAGE_HEIGHT - 110, "Score")
    pdf.drawString(76, PAGE_HEIGHT - 121, "Self")
    _draw_right(pdf, 200, PAGE_HEIGHT - 121, "0.9")
    pdf.drawString(76, PAGE_HEIGHT - 132, "attention")
    pdf.drawString(76, PAGE_HEIGHT - 143, "Recurrent")
    _draw_right(pdf, 200, PAGE_HEIGHT - 143, "0.8")
    pdf.setFont("Helvetica", 10)
    pdf.drawString(60, PAGE_HEIGHT - 190, "Body text follows the table after a large gap.")
    pdf.showPage()
    pdf.save()
    return path


def make_uncaptioned_table(path: Path) -> Path:
    """A bordered table with no caption at all (found only by the table finder)."""
    pdf = canvas.Canvas(str(path), pagesize=A4)
    _body_text(pdf, lines=4)
    rows = [
        ("Group", "Value"),
        ("A", "1"),
        ("B", "2"),
    ]
    top = PAGE_HEIGHT - 300
    for row, values in enumerate(rows):
        y = top - row * 22
        for column, value in enumerate(values):
            pdf.setFont("Helvetica", 9)
            pdf.drawString(74 + column * 140, y, value)
        pdf.line(70, y - 4, 360, y - 4)
    pdf.showPage()
    pdf.save()
    return path


def make_table_footnote(path: Path) -> Path:
    pdf = canvas.Canvas(str(path), pagesize=A4)
    pdf.setFont("Helvetica-Bold", 10)
    pdf.drawString(60, PAGE_HEIGHT - 72, "Table 2: Results with a footnote.")
    rows = [
        ("Method", "Effect"),
        ("Attention\u2020", "0.42"),
        ("Recurrent", "0.18"),
    ]
    top = PAGE_HEIGHT - 110
    for row, values in enumerate(rows):
        y = top - row * 22
        for column, value in enumerate(values):
            pdf.setFont("Helvetica", 9)
            pdf.drawString(64 + column * 140, y, value)
        pdf.line(60, y - 4, 400, y - 4)
    pdf.setFont("Helvetica", 9)
    pdf.drawString(60, top - 3 * 22 - 25, "\u2020 estimated from the source table")
    pdf.showPage()
    pdf.save()
    return path


def make_false_caption(path: Path) -> Path:
    pdf = canvas.Canvas(str(path), pagesize=A4)
    _body_text(pdf)
    pdf.setFont("Helvetica", 10)
    pdf.drawString(60, PAGE_HEIGHT - 260, "Table 2 summarizes our results and compares our model.")
    pdf.showPage()
    pdf.save()
    return path


def make_multi_panel(path: Path) -> Path:
    first = _bar_image(path.with_name(path.stem + "-a.png"))
    second = _bar_image(path.with_name(path.stem + "-b.png"))
    pdf = canvas.Canvas(str(path), pagesize=A4)
    _body_text(pdf)
    pdf.drawImage(str(first), 100, 220, width=140, height=200)
    pdf.drawImage(str(second), 260, 220, width=140, height=200)
    pdf.setFont("Helvetica-Oblique", 9)
    pdf.drawString(100, 200, "Figure 3: Two panels sharing one caption.")
    pdf.showPage()
    pdf.save()
    return path


def make_two_column(path: Path) -> Path:
    pdf = canvas.Canvas(str(path), pagesize=A4)
    pdf.setFont("Helvetica", 9)
    for index in range(20):
        pdf.drawString(60, PAGE_HEIGHT - 80 - index * 12, "Left column text for the fixture page.")
        pdf.drawString(
            310, PAGE_HEIGHT - 80 - index * 12, "Right column text for the fixture page."
        )
    pdf.setStrokeColorRGB(0.2, 0.2, 0.2)
    pdf.rect(310, 240, 230, 150, stroke=1, fill=0)
    pdf.setFont("Helvetica-Oblique", 9)
    pdf.drawString(310, 220, "Figure 4: A figure in the right column.")
    pdf.showPage()
    pdf.save()
    return path


def make_no_figures(path: Path) -> Path:
    pdf = canvas.Canvas(str(path), pagesize=A4)
    _body_text(pdf, lines=30)
    pdf.showPage()
    pdf.save()
    return path


def make_scanned(path: Path) -> Path:
    """Render a page to an image, then embed it as a text-less page."""
    inner = path.with_name(path.stem + "-inner.pdf")
    make_raster_figure(inner)
    with pymupdf.open(inner) as document:
        pixmap = document[0].get_pixmap(dpi=150)
        scan_png = path.with_name(path.stem + ".png")
        pixmap.save(scan_png)
    with pymupdf.open() as output:
        page = output.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
        page.insert_image(page.rect, filename=str(scan_png))
        output.save(path)
    return path


BUILDERS = {
    "raster": make_raster_figure,
    "vector": make_vector_figure,
    "table": make_table,
    "table_heading": make_table_heading,
    "unruled_table": make_unruled_table,
    "unruled_two_header_rows": make_unruled_two_header_rows,
    "unruled_span_header": make_unruled_span_header,
    "table_bottom_caption": make_table_bottom_caption,
    "table_wrapped_cell": make_table_wrapped_cell,
    "uncaptioned_table": make_uncaptioned_table,
    "table_footnote": make_table_footnote,
    "false_caption": make_false_caption,
    "multi_panel": make_multi_panel,
    "two_column": make_two_column,
    "no_figures": make_no_figures,
    "scanned": make_scanned,
}


def build_all(directory: Path) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    return {name: builder(directory / f"{name}.pdf") for name, builder in BUILDERS.items()}
