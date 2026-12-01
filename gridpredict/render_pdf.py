"""Local PDF fallback for the shapes used by GridPredict's generated decks.

The normal export uses LibreOffice. This renderer reads the actual PPTX layout
and embedded assets and uses Pillow when headless office export is unavailable.
It is intended for these generated slides, not general PowerPoint documents.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN

DPI = 144
EMU = 914400
FONT_ROOT = Path("/System/Library/Fonts/Supplemental")


def px(v):
    return round(int(v or 0) * DPI / EMU)


def color(obj, fallback):
    try:
        return "#" + str(obj.rgb)
    except (AttributeError, TypeError):
        return fallback


def fill_color(fill, fallback=None):
    try:
        return color(fill.fore_color, fallback)
    except (AttributeError, TypeError):
        return fallback


def font(size, bold=False, italic=False):
    style = " Bold Italic" if bold and italic else " Bold" if bold else " Italic" if italic else ""
    path = FONT_ROOT / f"Arial{style}.ttf"
    if path.exists():
        return ImageFont.truetype(str(path), size)
    family = "DejaVuSans"
    variant = "-BoldOblique" if bold and italic else "-Bold" if bold else "-Oblique" if italic else ""
    return ImageFont.truetype(family + variant + ".ttf", size)


def layout(draw, frame, width, scale):
    paragraphs = []
    for par in frame.paragraphs:
        runs = []
        for run in par.runs:
            f = run.font
            size = round((f.size.pt if f.size else 14) * DPI / 72 * scale)
            ft = font(max(8, size), f.bold, f.italic)
            if any(ch in run.text for ch in "✓✗") and (FONT_ROOT / "Arial Unicode.ttf").exists():
                ft = ImageFont.truetype(str(FONT_ROOT / "Arial Unicode.ttf"), max(8, size))
            ink = color(f.color, "#0B0B0B")
            # Preserve nonbreaking whitespace between numbers and units.
            for part in re.findall(r"[^ \t\r\n\v]+|[ \t]+|[\n\v]", run.text):
                runs.append((part, ft, ink))
        lines, current, advance = [], [], 0.0
        for part, ft, ink in runs:
            w = draw.textlength(part, font=ft)
            if part in ("\n", "\v") or (current and not part.isspace() and advance + w > width):
                while current and current[-1][0].isspace():
                    current.pop()
                lines.append(current)
                current, advance = [], 0.0
                if part in ("\n", "\v"):
                    continue
            if current or not part.isspace():
                current.append((part, ft, ink))
                advance += w
        if current:
            lines.append(current)
        for i, line in enumerate(lines):
            ascent = max((ft.getmetrics()[0] for _, ft, _ in line), default=16)
            descent = max((ft.getmetrics()[1] for _, ft, _ in line), default=4)
            height = ascent + descent
            gap = px(par.space_after) if i == len(lines) - 1 else 0
            paragraphs.append((line, ascent, height, gap, par.alignment))
    return paragraphs


def write_frame(draw, frame, box, name):
    x, y, w, h = box
    left, right, top, bottom = (px(getattr(frame, f"margin_{side}")) for side in ("left", "right", "top", "bottom"))
    if not frame.text.strip():
        return
    width, height = max(1, w - left - right), max(1, h - top - bottom)
    for scale in (1.0, 0.97, 0.94, 0.91, 0.88, 0.85, 0.80, 0.75, 0.7):
        lines = layout(draw, frame, width, scale)
        total = sum(line[2] + line[3] for line in lines)
        if lines:
            total -= lines[-1][3]
        if total <= height + 2:
            break
    if scale <= .85:
        print(f"Adjusted text to {scale:.0%}: {name} ({frame.text[:55]})")
    offset = 0
    if frame.vertical_anchor == MSO_ANCHOR.MIDDLE:
        offset = max(0, (height - total) / 2)
    elif frame.vertical_anchor == MSO_ANCHOR.BOTTOM:
        offset = max(0, height - total)
    baseline = y + top + offset
    for line, ascent, row_h, gap, align in lines:
        line_width = sum(draw.textlength(t, font=f) for t, f, _ in line)
        shift = (width - line_width) / 2 if align == PP_ALIGN.CENTER else width - line_width if align == PP_ALIGN.RIGHT else 0
        cx = x + left + max(0, shift)
        for t, ft, ink in line:
            draw.text((cx, baseline + ascent), t, font=ft, fill=ink, anchor="ls")
            cx += draw.textlength(t, font=ft)
        baseline += row_h + gap


def chart(draw, shape, box):
    x, y, w, h = box
    series = shape.chart.series[0]
    categories = [str(c.label) for c in shape.chart.plots[0].categories]
    values = list(series.values)
    label_font, value_font = font(25), font(34, True)
    base = y + h - 76
    bar_height = h - 142
    column_w = w / len(values)
    maximum = max(values) * 1.13
    for i, (category, value) in enumerate(zip(categories, values, strict=True)):
        center = x + (i + .5) * column_w
        b = bar_height * value / maximum
        col = fill_color(series.points[i].format.fill, "#2A78D6")
        draw.rectangle((center - column_w * .27, base - b, center + column_w * .27, base), fill=col)
        draw.text((center, base - b - 9), f"{value:.3f}".replace(".", ","), anchor="ms", font=value_font, fill="#0B0B0B")
        words = category.split()
        if len(category) > 16 and len(words) > 1:
            split = len(words) // 2
            category = " ".join(words[:split]) + "\n" + " ".join(words[split:])
        draw.multiline_text((center, base + 14), category, anchor="ma", align="center", font=label_font, fill="#52514E")


def render(pptx, pdf):
    p = Presentation(str(pptx))
    pages = []
    for index, slide in enumerate(p.slides, 1):
        bg = fill_color(slide.background.fill, "#FFFFFF")
        image = Image.new("RGB", (px(p.slide_width), px(p.slide_height)), bg)
        draw = ImageDraw.Draw(image)
        for shape in slide.shapes:
            box = x, y, w, h = tuple(px(getattr(shape, k)) for k in ("left", "top", "width", "height"))
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                im = Image.open(io.BytesIO(shape.image.blob)).convert("RGB")
                image.paste(im.resize((w, h), Image.Resampling.LANCZOS), (x, y))
                continue
            if shape.shape_type == MSO_SHAPE_TYPE.CHART:
                chart(draw, shape, box)
                continue
            if shape.shape_type == MSO_SHAPE_TYPE.LINE:
                ink = color(shape.line.color, "#8A8984")
                draw.line((px(shape.begin_x), px(shape.begin_y), px(shape.end_x), px(shape.end_y)), fill=ink, width=3)
                continue
            if shape.has_table:
                table = shape.table
                cy = y
                for ri, row in enumerate(table.rows):
                    rh = px(row.height)
                    cx = x
                    for ci, cell in enumerate(row.cells):
                        cw = px(table.columns[ci].width)
                        draw.rectangle((cx, cy, cx + cw, cy + rh), fill=fill_color(cell.fill, "#FFFFFF"),
                                       outline="#E6E5E0", width=1)
                        write_frame(draw, cell.text_frame, (cx, cy, cw, rh), f"slide {index} table {ri},{ci}")
                        cx += cw
                    cy += rh
                continue
            if shape.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE:
                bg = fill_color(shape.fill)
                if bg:
                    bounds = (x, y, x + w, y + h)
                    if shape.auto_shape_type == MSO_SHAPE.OVAL:
                        draw.ellipse(bounds, fill=bg)
                    else:
                        draw.rounded_rectangle(bounds, radius=round(min(w, h) * .06), fill=bg)
            if shape.has_text_frame:
                write_frame(draw, shape.text_frame, box, f"slide {index} {shape.name}")
        pages.append(image)
    pages[0].save(str(pdf), save_all=True, append_images=pages[1:], resolution=DPI, quality=92)
    return pages
