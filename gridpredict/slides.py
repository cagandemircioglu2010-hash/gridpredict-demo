"""Build the five-slide Turkish deck (editable PPTX) from the saved outputs.

Every number is taken from :func:`gridpredict.report.numbers`, so the deck
cannot drift from the results. Run ``python -m gridpredict slides``; a PDF is
exported too when LibreOffice (``soffice``) is installed.
"""
from __future__ import annotations

import json
import shutil
import subprocess

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

from . import config, report
from .data import sha256_of
from .report import numbers, write_sources_table
from .textfmt import iyelik_de
from .texts import write_texts

NAVY, NAVY_2 = "0F1B2D", "1C2B44"
INK, INK_2, MUTED = "0B0B0B", "52514E", "8A8984"
WHITE, SOFT = "FFFFFF", "C9D3E3"
BLUE, ORANGE, AQUA, AMBER = "2A78D6", "EB6834", "1BAF7A", "F2A900"
CARD, BLUE_TINT, AMBER_TINT = "F3F2EE", "DCE9FA", "FDF0CC"
AMBER_DARK = "9A6700"
GOOD, BAD = "0CA30C", "D03B3B"
FONT = "Calibri"
FIG = config.FIGURE_DIR
MANIFEST = config.SUBMISSION_DIR / "pdf_manifest.json"
SOURCE = ("Veri: Hebrail, G. & Berard, A. (2006). Individual Household Electric Power Consumption. "
          "UCI Machine Learning Repository. doi.org/10.24432/C58K54 · CC BY 4.0")


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


# ------------------------------------------------------------------ helpers
def text(slide, x, y, w, h, paragraphs, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None, space_after=4, line_spacing=None):
    """paragraphs: str | list[str | list[(text, {opts})]]"""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", 0)
    _fill(tf, paragraphs, size, color, bold, align, space_after, line_spacing)
    return box


def _fill(tf, paragraphs, size, color, bold, align, space_after=4, line_spacing=None):
    if isinstance(paragraphs, str):
        paragraphs = [paragraphs]
    for i, para in enumerate(paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        if line_spacing:
            p.line_spacing = line_spacing
        runs = [(para, {})] if isinstance(para, str) else para
        for t, opts in runs:
            r = p.add_run()
            r.text = t.replace(" kW", "\u00a0kW")   # never split a number from its unit
            f = r.font
            f.name = FONT
            f.size = Pt(opts.get("size", size))
            f.bold = opts.get("bold", bold)
            f.italic = opts.get("italic", False)
            f.color.rgb = rgb(opts.get("color", color))


def card(slide, x, y, w, h, fill=CARD, name=None, radius=0.06):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = radius
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(fill)
    shp.line.fill.background()
    shp.shadow.inherit = False
    if name:
        shp.name = name
    return shp


def card_text(slide, x, y, w, h, paragraphs, fill=CARD, size=14, color=INK, pad=0.18, name=None,
              anchor=MSO_ANCHOR.TOP, space_after=4):
    shp = card(slide, x, y, w, h, fill, name)
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("left", "right"):
        setattr(tf, f"margin_{side}", Inches(pad))
    for side in ("top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(pad * 0.75))
    _fill(tf, paragraphs, size, color, False, PP_ALIGN.LEFT, space_after)
    return shp


def stat(slide, x, y, w, h, big, small, fill=CARD, big_color=INK, small_color=INK_2, big_size=30, name=None):
    card(slide, x, y, w, h, fill, name)
    text(slide, x + 0.2, y + 0.14, w - 0.4, 0.62, big, size=big_size, bold=True, color=big_color)
    text(slide, x + 0.2, y + 0.14 + big_size / 72 * 1.2, w - 0.4, h - 0.9, small, size=12, color=small_color)


def picture(slide, path, x, y, w, h, name=None, align="center"):
    """Fit an image inside the box, keeping its aspect ratio."""
    with Image.open(path) as im:
        ratio = im.width / im.height
    pw, ph = (w, w / ratio) if w / ratio <= h else (h * ratio, h)
    px = x + (w - pw) / 2 if align == "center" else x
    pic = slide.shapes.add_picture(str(path), Inches(px), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    if name:
        pic.name = name
    return pic


def arrow(slide, x1, y1, x2, y2, color=INK_2, width=1.5, head=True):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    if head:
        ln = c.line._get_or_add_ln()
        tail = etree.SubElement(ln, qn("a:tailEnd"))
        tail.set("type", "triangle")
        tail.set("w", "med")
        tail.set("len", "med")
    return c


def title(slide, words, dark=False, size=32):
    t = slide.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.6), Inches(0.38), Inches(12.13), Inches(0.9)
    tf = t.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", 0)
    tf.text = ""
    _fill(tf, words, size, WHITE if dark else INK, True, PP_ALIGN.LEFT)


def footer(slide, page, dark=False, note=SOURCE, label=None):
    col = SOFT if dark else MUTED
    text(slide, 0.6, 7.02, 10.6, 0.3, note, size=10, color=col, name="Kaynak")
    text(slide, 11.53, 7.02, 1.2, 0.3, label or f"{page}/6", size=10, color=col, align=PP_ALIGN.RIGHT, name="Sayfa")


def table(slide, x, y, col_widths, rows, header, size=12, row_h=0.42, name=None):
    """Native, editable table: dark header, alternating light rows."""
    shape = slide.shapes.add_table(len(rows) + 1, len(header), Inches(x), Inches(y),
                                   Inches(sum(col_widths)), Inches(row_h * (len(rows) + 1)))
    if name:
        shape.name = name
    tbl = shape.table
    for j, w in enumerate(col_widths):
        tbl.columns[j].width = Inches(w)
    for i, values in enumerate([header] + rows):
        tbl.rows[i].height = Inches(row_h)
        for j, value in enumerate(values):
            cell = tbl.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(NAVY if i == 0 else (CARD if i % 2 else WHITE))
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            tf.text = ""
            runs = value if isinstance(value, list) else [(str(value), {})]
            _fill(tf, [runs], size, WHITE if i == 0 else INK, i == 0, PP_ALIGN.LEFT, 0)
    return shape


def background(slide, hex_color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb(hex_color)


# ------------------------------------------------------------------ main deck (5 slides)
def _numbered(s, x, y, num, head, body, color=AMBER, text_color=WHITE, w=6.3):
    circ = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(0.42), Inches(0.42))
    circ.fill.solid()
    circ.fill.fore_color.rgb = rgb(color)
    circ.line.fill.background()
    circ.text_frame.text = num
    r = circ.text_frame.paragraphs[0].runs[0]
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(14), True, rgb(NAVY), FONT
    circ.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    text(s, x + 0.6, y + 0.04, w, 0.5, [[(f"{head}: ", {"bold": True}), (body, {})]], size=15, color=text_color)


def slide_question(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    background(s, NAVY)
    title(s, [[("GridPredict", {"size": 44})]], dark=True)
    text(s, 7.85, 0.57, 4.88, 0.40, "Çağan Demircioğlu", size=19, color=WHITE, bold=True, align=PP_ALIGN.RIGHT)
    text(s, 0.6, 1.3, 7.0, 0.5, "Evlerde Elektrik Talebi Tahmini ve Cihaz Planlama", size=22, color=AMBER, bold=True)
    card_text(s, 0.6, 2.0, 6.9, 2.05, [
        [("Çamaşır makinesini normalde 16.00'da çalıştırıyorsunuz.", {"size": 22, "color": WHITE})],
        [("Bu tahmini görseydiniz saati değiştirir miydiniz?", {"size": 26, "color": AMBER, "bold": True})],
    ], fill=NAVY_2, name="Hane sorusu", anchor=MSO_ANCHOR.MIDDLE, space_after=8)
    _numbered(s, 0.6, 4.35, "1", "Tahmin", "her gece 00.00'da ertesi günün 24 saati, yalnızca geçmiş ölçümlerle")
    _numbered(s, 0.6, 4.95, "2", "Tavsiye", "saati yalnızca tahmin net bir kazanç gösterirse değiştir; "
                                            "değmiyorsa rutine dokunma")
    _numbered(s, 0.6, 5.55, "3", "Şebeke", "yükü puanttan (17.00–22.00) kaydır, ama tahmine göre evin kendi tepesini "
                                            "büyütmeden")
    text(s, 0.6, 6.35, 6.9, 0.6, [
        [("Ölçtüğümüz şey: ", {"bold": True, "color": AMBER}),
         ("günün en yüksek saatlik tüketimi (ev tepesi) ve puanttan kayan cihaz enerjisi; makine her planda aynı "
          "2 kWh'i tüketir.", {})],
    ], size=13, color=WHITE)
    card(s, 7.85, 1.3, 4.88, 3.55, fill=WHITE, name="Profil kartı")
    picture(s, FIG / "slide_average_profile.png", 7.98, 1.42, 4.62, 3.3, name="Ortalama profil")
    if "agg_gap" in N:
        card(s, 7.85, 5.05, 4.88, 1.8, fill=NAVY_2, name="Ana bulgu")
        text(s, 8.05, 5.12, 4.5, 0.75, f"−{N['agg_gap']} kW", size=40, bold=True, color=AMBER)
        text(s, 8.05, 5.86, 4.55, 0.95, [
            [("evlerin toplam günlük tepesi", {"bold": True}),
             (f" ({N['agg_timer']} → {N['agg_flex']} kW), sabit 22.00 zamanlayıcısına göre: "
              f"Almanya, {N['agg_days']} günün "
              f"{iyelik_de(N['agg_lower'])} daha düşük, "
              f"{iyelik_de(N['agg_higher'])} daha yüksek; kural hiç ayarlanmadan (simülasyon)", {})]], size=12.5, color=WHITE)
    else:
        text(s, 7.85, 5.05, 4.88, 1.8, [
            [("Veri: ", {"bold": True, "color": AMBER}),
             (f"Fransa'da tek bir hane, 2006–2010, {N['raw_rows']} dakika ölçümü (UCI).", {})],
        ], size=14, color=WHITE, space_after=8)
    footer(s, 1, dark=True, note="Çağan Demircioğlu · EduCatHub / Enerjisa İklim Değişikliği Hackathonu · "
                                 "Veri: Fransa (UCI) · Almanya (OPSD) · Türkiye (EPİAŞ)")
    s.notes_slide.notes_text_frame.text = (
        "Çamaşır makinesini normalde 16.00'da çalıştırdığınızı düşünün. Gece yarısı ertesi günün bir tahminini "
        "görseydiniz saati değiştirir miydiniz? Projemiz tam bu soruyu soruyor: bir evden saat değişikliği istemek ne "
        "zaman gerçekten değer? Ölçtüğümüz şey günlük tepe talep, yani günün en yüksek saatlik tüketimi; şebekeyi en "
        "çok zorlayan an bu. Makine her planda aynı enerjiyi kullanıyor, yalnızca saati değişiyor. Veri, Fransa'da tek "
        "bir hanenin dört yıllık dakika ölçümleri.")


def slide_interaction(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    title(s, "Demo: gece yarısı tavsiye, gün bitince gerçek")
    picture(s, FIG / "slide_demo_story.png", 0.6, 1.25, 12.13, 3.95, name="Demo günü")
    cards = [
        ("1 · Gece 00.00", BLUE_TINT,
         [f"“Makineyi 16.00'da çalıştırabilirsiniz. Daha erken başlatmak tahmini tepeyi düşürmüyor.” "
          f"Tahmine göre 14.00 ve 16.00 aynı tepeyi veriyor ({N['demo_fc_peak']} kW)."]),
        ("2 · Siz olsanız?", CARD,
         ["Jüri 10.00–16.00 arasından kendi saatini seçer. Tablo her planın tahmini günlük tepesini gösterir; "
          "aynı saati paylaşan planlar tek satırda."]),
        ("3 · Gerçeği açınca", AMBER_TINT,
         [f"16.00: {N['demo_peak_fixed']} kW. 14.00'e kaysaydı: {N['demo_peak_rec']} kW "
          f"(+{N['demo_peak_rec_minus_fixed']} kW). İlk kuralımız eşitlikte en erken saati seçip 14.00'e "
          "kaydırıyordu; hane kuralı rutini korur."]),
    ]
    w = (12.13 - 2 * 0.25) / 3
    for i, (head, fill, body) in enumerate(cards):
        card_text(s, 0.6 + i * (w + 0.25), 5.35, w, 1.55, [[(head, {"bold": True, "size": 15})]] + body,
                  fill=fill, size=13, name=head, space_after=3)
    footer(s, 2, note=f"{N['demo_date']}: test döneminin ilk günü (kurala göre seçildi) · simülasyon · bu senaryo yalnızca "
                      f"evin tepesine bakar; çok zamanlı tarifede 14.00 daha ucuz ({N['tl_cycle_14']} / {N['tl_cycle_16']} TL), "
                      "puant hedefi: ana sunum slayt 4 ve Ek 7")
    s.notes_slide.notes_text_frame.text = (
        f"Demo test dönemindeki ilk günle açılıyor: {N['demo_date']}. Solda gece yarısı bildiğimiz tek şey var: tahmin. "
        "Tavsiye net: makineyi her zamanki saatte, 16.00'da çalıştırabilirsiniz, çünkü daha erken başlatmak tahmini "
        "tepeyi düşürmüyor. Jüri burada kendi saatini seçebiliyor. Sonra gerçeği açıyoruz: 16.00'da günün tepesi "
        f"{N['demo_peak_fixed']} kW. 14.00'e kaysaydık {N['demo_peak_rec']} kW olacaktı. İlk kuralımız eşitlikte en erken "
        "saati seçtiği için tam bu hatayı yapıyordu; bu yüzden hane kuralını ekledik: kazanç yoksa rutine dokunma.")


def slide_forecast(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    title(s, f"Fransa: %{N['mae_reduction_pct']} daha az hata, seçici tavsiye", size=30)
    text(s, 0.6, 1.18, 12.13, 0.4, f"Test {N['test_first']} – {N['test_last']} · aynı {N['test_hours']} saat · "
         f"{N['test_days']} tam gün · model testte hiç güncellenmedi", size=15, color=INK_2)
    data = CategoryChartData()
    keys = ("mae_previous_day", "mae_same_hour_median_7d", "mae_random_forest")
    data.categories = ["Dünün aynı saati", "Son 7 gün medyanı", "Random Forest"]
    data.add_series("Saatlik MAE (kW)", [float(N[k].replace(",", ".")) for k in keys])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.75), Inches(5.6), Inches(3.35), data)
    gf.name = "MAE grafiği"
    ch = gf.chart
    ch.font.name, ch.font.size = FONT, Pt(13)
    ch.has_legend = False
    ch.has_title = True
    ch.chart_title.text_frame.text = "Saatlik ortalama mutlak hata (kW) · düşük daha iyi"
    tr_ = ch.chart_title.text_frame.paragraphs[0].runs[0]
    tr_.font.size, tr_.font.bold, tr_.font.color.rgb, tr_.font.name = Pt(13), True, rgb(INK), FONT
    plot = ch.plots[0]
    plot.gap_width = 70
    plot.vary_by_categories = False
    for i, (pt, color) in enumerate(zip(plot.series[0].points, (ORANGE, AQUA, BLUE), strict=True)):
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(color)
        dl = pt.data_label
        dl.has_text_frame = True
        dl.text_frame.text = N[keys[i]]
        dl.position = XL_LABEL_POSITION.OUTSIDE_END
        run = dl.text_frame.paragraphs[0].runs[0]
        run.font.size, run.font.bold, run.font.color.rgb = Pt(17), True, rgb(INK)
    va = ch.value_axis
    va.visible = False
    va.has_major_gridlines = False
    va.minimum_scale, va.maximum_scale = 0, 0.62
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(13)
    ca.tick_labels.font.color.rgb = rgb(INK_2)
    ca.format.line.color.rgb = rgb("E6E5E0")
    card_text(s, 0.6, 5.35, 5.6, 1.3, [
        [("Tahmin: ", {"bold": True, "color": BLUE}),
         (f"dünün aynı saatine göre %{N['mae_reduction_pct']} daha az hata. Eğitim gerektirmeyen 7 günlük medyan "
          "(son 7 günün aynı saatinin ortancası) da aynı isabette; başka evlere bu basit yöntemle gidiyoruz.", {})],
    ], fill=BLUE_TINT, size=13, name="Tahmin özeti", anchor=MSO_ANCHOR.MIDDLE)
    text(s, 6.55, 1.72, 6.18, 0.35, "Tahmine göre saat değiştirmek: iki kural", size=13, bold=True)
    picture(s, FIG / "rule_comparison.png", 6.55, 2.05, 6.18, 3.1, name="Kural karşılaştırması")
    card_text(s, 6.55, 5.35, 6.18, 1.3, [
        [("Karar: ", {"bold": True, "color": AMBER_DARK}),
         (f"{N['test_days']} günün yalnızca {iyelik_de(N['opp_days'])} 16.00'dan daha iyi bir saat vardı. Hane kuralı "
          f"saat değişikliği isteğini {N['pub_moved']} günden {N['hh_moved']} güne, ev tepesini yükselttiği günleri "
          f"{N['pub_mv_worsened']} günden {N['hh_mv_worsened']} güne indirdi. Her zamanki saate göre ortalama fark "
          f"istatistiksel olarak anlamlı değil: tek hanede kazanç küçük; kuralın değeri gereksiz isteği ve zararı "
          "azaltması.", {})],
    ], fill=AMBER_TINT, size=13, name="Karar özeti", anchor=MSO_ANCHOR.MIDDLE)
    footer(s, 3)
    s.notes_slide.notes_text_frame.text = (
        f"Fransa'daki hanenin test döneminde Random Forest, dünün aynı saatine göre hatayı yaklaşık yüzde "
        f"{N['mae_reduction_pct']} azaltıyor. Dürüst olalım: eğitim gerektirmeyen 7 günlük medyan da aynı isabette. "
        f"Asıl soru karar: {N['test_days']} günün yalnızca {iyelik_de(N['opp_days'])} saati değiştirmek işe yarayabilirdi. "
        f"İlk kural bu fırsatların {iyelik_de(N['pub_opp_improved'])} başarılı oldu ama fırsat olmayan günlerde "
        f"{N['pub_noopp_worsened']} kez tepeyi yükseltti. Bu yüzden hane kuralı: kazanç yoksa rutine dokunma.")


def slide_schedule(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    title(s, f"Saati değiştirmek {N['test_days']} günün yalnızca {N['opp_days']}'ında işe yarayabilirdi", size=30)
    picture(s, FIG / "slide_opportunity_breakdown.png", 0.6, 1.3, 7.45, 3.55, name="Fırsat grafiği")
    text(s, 0.6, 5.0, 7.45, 1.9, [
        [("Fırsat: ", {"bold": True}),
         ("gerçekleşen yükle bakıldığında 16.00'dan daha düşük tepe veren en az bir izinli saat vardı. Bu yalnızca "
          "geriye dönük değerlendirmede kullanılır; tavsiyeye girmez.", {})],
        [("İlk kural (önceden ilan edildi): ", {"bold": True}),
         (f"{N['opp_days']} fırsatın {N['pub_opp_improved']}'inde tepeyi düşürdü; fırsat olmayan {N['noopp_days']} "
          f"günün {N['pub_noopp_worsened']}'sında yükseltti. Ortalama {N['imp_random_forest']} kW "
          f"[{N['imp_lo']}; {N['imp_hi']}]: her zamanki 16.00'yı geçemedi.", {})],
    ], size=14, space_after=8)
    xr, wr = 8.35, 4.38
    card_text(s, xr, 1.3, wr, 1.95, [
        [("Hane kuralı", {"bold": True, "size": 15, "color": BLUE})],
        f"Eşitlikte her zamanki saati korur. {N['hh_moved']} istek: {N['hh_mv_improved']} düşürdü, "
        f"{N['hh_mv_unchanged']} fark yok, {N['hh_mv_worsened']} yükseltti. Ortalama {N['hh_imp']} kW, aralık sıfırı "
        "kapsıyor. Simüle istekler; veride kabul/ret kaydı yok.",
    ], fill=BLUE_TINT, size=13, name="Hane kuralı")
    card_text(s, xr, 3.4, wr, 1.75, [
        [("Akşam 18.00–24.00 (keşif)", {"bold": True, "size": 15})],
        f"Her zamanki 18.00'e göre +{N['eve_imp']} kW (Holm p = {N['eve_p_holm']}). Doğrulamada seçilen "
        f"{N['timer']} zamanlayıcısına göre +{N['eve_vs_timer']} kW; aralık [{N['eve_vs_timer_lo']}; "
        f"{N['eve_vs_timer_hi']}] sıfırı kapsıyor.",
    ], size=13, name="Akşam")
    card_text(s, xr, 5.3, wr, 1.6, [
        [("Sınırlar", {"bold": True, "size": 15, "color": BAD})],
        "Tek Fransız hanesi, test Nisan–Kasım; kaydedilmiş yük üzerinde simülasyon. Aynı 2 kWh → enerji, karbon "
        "veya fatura tasarrufu iddiası yok.",
    ], fill=AMBER_TINT, size=13, name="Sınırlar")
    footer(s, 4)
    s.notes_slide.notes_text_frame.text = (
        f"Asıl soru karar. {N['test_days']} günün yalnızca {N['opp_days']}'ında, gerçeği bilseydik, 16.00'dan daha iyi bir "
        f"saat vardı. Önceden ilan ettiğimiz ilk kural bu fırsatların {N['pub_opp_improved']}'inde tepeyi düşürdü. Ama "
        f"fırsat olmayan {N['noopp_days']} günde saati değiştirmek tepeyi azaltamazdı ve {N['pub_noopp_worsened']} günde "
        "tepeyi yükseltti. Ortalamada her zamanki saati geçemedi. Bu yüzden hane kuralı eşitlikte rutini koruyor: "
        f"{N['hh_moved']} istekte {N['hh_mv_improved']} iyileşme, {N['hh_mv_worsened']} kötüleşme; o da anlamlı bir kazanç "
        "değil. Akşam penceresinde tahmin her zamanki 18.00'i geçiyor ama doğrulamada seçilmiş basit bir 22.00 "
        "zamanlayıcısını net geçemiyor. Bunların hepsi tek bir hanede simülasyon.")


def slide_pilot(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    title(s, "Şebeke için esneklik, hane için öngörü", size=32)
    text(s, 0.6, 1.30, 12.13, 0.61, [
        "Talep kaydırma senaryosu: yoğun pencere puant (17.00–22.00). Cihaz 18.00–24.00 arasında "
        "bitmeli (1 kW × 2 saat, her zamanki başlangıç 18.00). Aynı 186 test günü."
    ], size=16, color=INK_2)
    rows = [
        ["Sabit 22.00", N["flex_timer_shifted_kwh"], N["flex_timer_days_worsened"]],
        ["Yalnız ev tepesi", N["flex_peak_shifted_kwh"], N["flex_peak_days_worsened"]],
        ["Esneklik önerisi", N["flex_flexibility_shifted_kwh"], N["flex_flexibility_days_worsened"]],
    ]
    table(s, 0.6, 2.10, [3.15, 2.2, 2.2], rows,
          ["Plan", "Taşınan enerji (kWh)", "Ev tepesi yükselen gün"], size=15, row_h=0.66)
    card_text(s, 0.6, 5.02, 7.55, 1.72, [
        [("Kural: ", {"bold": True, "color": BLUE}),
         ("Tahmini ev tepesini artırmayan seçenekler arasından yoğun saatlerden en fazla enerjiyi kaydıran saati seç.", {})],
        "Gerçek ev tepesinin artmayacağı garanti edilmez. Tüketim değişmez; şebeke ve karbon etkisi ölçülmedi.",
    ], fill=BLUE_TINT, size=15, space_after=8)
    card_text(s, 8.45, 2.10, 4.28, 4.64, [
        [("Türkiye'de pilot", {"bold": True, "size": 20, "color": BLUE})],
        "Gönüllü hane · 4 hafta · saatlik akıllı sayaç verisi.",
        "İlk iki hafta rutin ve tepeyi kaydet.",
        "Sonraki iki hafta, yoğun saat hedefiyle öneri ver; hane kabul veya ret seçsin.",
        "Kabul oranını, taşınan cihaz enerjisini ve ölçülen ev tepesini kaydet.",
        "Kendi verinle dene: saatlik CSV ile yerel tahmin.",
    ], fill=CARD, size=15, space_after=8)
    footer(s, 5)
    s.notes_slide.notes_text_frame.text = (
        "Bir dağıtım şirketinin puantta (17.00–22.00) tüketimi azaltmak istediğini varsayalım. "
        "Sabit 22.00 zamanlayıcı her gün 2 kWh'yi kaydırıyor ama evin tepesini sık sık yükseltiyor. "
        f"Tahmine dayalı esneklik kuralı {N['flex_flexibility_shifted_kwh']} kWh'yi kaydırıyor ve tepenin yükseldiği "
        f"gün sayısı {N['flex_timer_days_worsened']}'den {N['flex_flexibility_days_worsened']}'e iniyor. "
        "Bu, tek bir hanede geriye dönük simülasyon; gerçek şebeke yükünü veya karbonu ölçmedik. "
        "Gönüllü bir hanede ölçüm ve kabul oranıyla pilot yapmak istiyoruz.")


# ------------------------------------------------------------------ pitch deck (v1.5): one scenario, product first
DEMO_URL = "gridpredict.streamlit.app"   # set after deployment; the offline HTML demo needs no install


def to_appendix(s, n: int, total: int) -> None:
    """Turn a former main slide into appendix slide n: title prefix and page label."""
    run = s.shapes.title.text_frame.paragraphs[0].runs[0]
    run.text = f"Ek {n} · {run.text}"
    run.font.size = Pt(min(28, run.font.size.pt if run.font.size else 28))
    for shp in s.shapes:
        if shp.name == "Sayfa":
            shp.text_frame.paragraphs[0].runs[0].text = f"Ek {n}/{total}"


def phone(s, x, y, N):
    """A phone showing the evening advice, drawn with shapes (editable)."""
    card(s, x, y, 3.0, 5.55, fill="111A2B", name="Telefon", radius=0.12)
    card(s, x + 0.14, y + 0.32, 2.72, 4.95, fill="EEF2F8", name="Ekran", radius=0.06)
    text(s, x + 0.3, y + 0.42, 2.4, 0.3, "GridPredict · yarın", size=11, bold=True, color=INK_2)
    card_text(s, x + 0.26, y + 0.8, 2.48, 2.15, [
        [("Çamaşır makinesi", {"bold": True, "size": 12, "color": INK_2})],
        [("22.00'de başlatın", {"bold": True, "size": 19, "color": BLUE})],
        [("Akşam yoğun saatinin dışında; evinizin en yüksek yükü artmıyor", {"size": 11})],
        [(f"Örnek: {N['tl_cycle_usual']} → {N['tl_cycle_timer']} TL (çok zamanlı tarife)", {"size": 10.5, "color": INK_2})],
    ], fill=WHITE, size=11, pad=0.14, name="Bildirim 1", space_after=3)
    card_text(s, x + 0.26, y + 3.05, 1.18, 0.42, [[("Kabul", {"bold": True, "color": WHITE})]], fill=BLUE, size=11,
              pad=0.08, name="Kabul", anchor=MSO_ANCHOR.MIDDLE)
    card_text(s, x + 1.52, y + 3.05, 1.22, 0.42, [[("Kendi saatim", {"bold": True, "color": INK})]], fill="D5DCE6",
              size=11, pad=0.08, name="Ret", anchor=MSO_ANCHOR.MIDDLE)
    card_text(s, x + 0.26, y + 3.62, 2.48, 1.48, [
        [("Komşu ev · aynı akşam", {"bold": True, "size": 11, "color": INK_2})],
        [("Bugün her zamanki saatiniz (18.00) uygun.", {"size": 12, "bold": True})],
        [("Kaydırmak evinizin en yüksek yükünü artırabilir.", {"size": 10.5, "color": INK_2})],
    ], fill=WHITE, size=11, pad=0.14, name="Bildirim 2", space_after=2)


def pitch_title(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    background(s, NAVY)
    title(s, [[("GridPredict", {"size": 44})]], dark=True)
    text(s, 7.85, 0.57, 4.88, 0.40, "Çağan Demircioğlu", size=19, color=WHITE, bold=True, align=PP_ALIGN.RIGHT)
    text(s, 0.6, 1.3, 12.1, 0.5, "Akşam puantını evler arasında akıllıca dağıtan gece tavsiyesi", size=24, color=AMBER,
         bold=True)
    text(s, 0.6, 2.15, 12.1, 1.6, [
        [("Çok zamanlı tarife herkese aynı şeyi söylüyor: ", {"color": WHITE}),
         ("22.00'yi bekle.", {"bold": True, "color": WHITE})],
        [("Herkes 22.00'de başlatırsa yük gece yarısına taşınır; evlerin saatleri bugün farklıysa yeni tepe bugünkünden "
          "bile yüksek olur.", {"color": SOFT})],
        [("GridPredict her eve, kendi yükünü tahmin ederek ve evleri dağıtarak, ", {"color": WHITE}),
         ("kendi saatini", {"bold": True, "color": AMBER}), (" söyler.", {"color": WHITE})],
    ], size=21, space_after=10)
    cards = [(f"+{N['tr_puant_gap']} GW", f"Türkiye'de puant (17–22), 22.00–24.00'ten daha yüklü: {N['tr_n']} ayın "
                                          "her birinden seçilen bir hafta içi gün (EPİAŞ)"),
             (f"{N['co_peak_coordinated']} kW", f"100 evlik grubun günlük tepesi; rastgele saat {N['co_peak_random_all']}, "
                                               f"herkes 22.00'de {N['co_peak_timer']} (Londra, yeni 1.000 ev, önceden "
                                               "yazılmış test)"),
             (f"−%{N['sv_varied_usual_pct_coordinated']}", "tepe, bugüne göre, evlerin saatleri farklıyken ve %100 katılımda; herkes "
                                                         f"22.00'ye geçse +%{N['sv_varied_usual_pct_timer']} "
                                                         "(duyarlılık analizi)")]
    w = (12.13 - 2 * 0.25) / 3
    for i, (big, small) in enumerate(cards):
        x = 0.6 + i * (w + 0.25)
        card(s, x, 4.35, w, 2.3, fill=NAVY_2, name=f"Kart {i + 1}")
        text(s, x + 0.25, 4.5, w - 0.5, 0.8, big, size=40, bold=True, color=AMBER)
        text(s, x + 0.25, 5.4, w - 0.5, 1.15, small, size=13.5, color=WHITE)
    footer(s, 1, dark=True, note="Çağan Demircioğlu · EduCatHub / Enerjisa İklim Değişikliği Hackathonu · Veri: EPİAŞ, "
                                 "EPDK, Londra (UKPN), Almanya (OPSD), Fransa (UCI) · tüm sonuçlar simülasyon")
    s.notes_slide.notes_text_frame.text = (
        "Türkiye'de akşam puantı her ay gece saatlerinden belirgin biçimde daha yüklü. Çok zamanlı tarife bu yüzden "
        "herkese aynı şeyi söylüyor: 22.00'yi bekle. Ama herkes aynı anda başlatırsa yeni bir tepe oluşur; evlerin "
        "saatleri bugün farklıysa bu tepe bugünkünden de yüksek. GridPredict her eve, kendi yükünü tahmin ederek ve "
        "evleri dağıtarak, kendi saatini söylüyor; kazanç yoksa rutine dokunmuyor.")


def pitch_problem(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    title(s, "Sorun: puant geceden ağır, tarife ise herkesi aynı saate itiyor", size=30)
    card(s, 0.6, 1.35, 6.9, 4.45, fill=WHITE, name="EPİAŞ kartı")
    picture(s, FIG / "slide_turkey_monthly.png", 0.7, 1.45, 6.7, 4.25, name="EPİAŞ grafiği")
    text(s, 0.6, 5.9, 6.9, 0.9, f"EPİAŞ günlük raporları, her ay bir hafta içi gün ({N['tr_first']} – {N['tr_last']}; "
         "tatil ve Ramazan hariç). Ulusal yük; yerel dağıtım bölgesinden farklı olabilir.", size=11.5, color=MUTED)
    xr, wr = 7.85, 4.88
    _numbered(s, xr, 1.45, "1", "Puant gerçek",
              f"Her ayın seçilen gününde 17.00–22.00, 22.00–24.00'ten ortalama {N['tr_puant_gap']} GW "
              "daha yüklü.", text_color=INK, w=wr - 0.6)
    _numbered(s, xr, 2.55, "2", "Tarife tek başına yetmiyor",
              f"Puant {N['tl_puant']}, gece {N['tl_gece']} TL/kWh. Evlerin saatleri farklıyken herkes 22.00'ye kayarsa "
              f"100 evlik grubun tepesi bugünkünden %{N['sv_varied_usual_pct_timer']} yüksek "
              f"({N['sv_varied_usual_peak_usual']} → {N['sv_varied_usual_peak_timer']} kW; Londra'daki gerçek yüklerle "
              "simülasyon). Risk, "
              "zamanlayıcılı cihazlar ve elektrikli araçlar yaygınlaştıkça büyür.", text_color=INK, w=wr - 0.6)
    _numbered(s, xr, 4.85, "3", "Yoğun saat sabit değil",
              f"Günün en yüksek saati {N['tr_n']} ayın {iyelik_de(N['tr_peak_day'])} gündüz: sinyali dağıtım şirketi "
              "vermeli.", text_color=INK, w=wr - 0.6)
    footer(s, 2, note="EPİAŞ Türkiye Elektrik Piyasası Günlük Raporları · EPDK tarife tablosu (4 Nisan 2026, vergiler "
                      "hariç) · Low Carbon London (UKPN, CC BY 4.0), duyarlılık analizi: evlerin her zamanki saati 18–21")
    s.notes_slide.notes_text_frame.text = (
        "Üç şey söylüyoruz. Puant gerçek: EPİAŞ'ın son on iki ayında akşam saatleri her ay daha yüklü. Tarife tek başına "
        "yetmiyor: puant ile gece arasında iki katın üzerinde fiyat farkı var, ama evlerin saatleri bugün farklıyken "
        "herkes 22.00'ye kayarsa grubun tepesi bugünkünden yükseliyor. Ve yoğun saat sabit değil: bu yüzden sinyali "
        "dağıtım şirketinin vermesi gerekiyor.")


def pitch_product(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    title(s, "Çözüm: her eve kendi saatini söyleyen gece tavsiyesi", size=30)
    phone(s, 0.9, 1.3, N)
    xr, wr = 4.6, 8.13
    text(s, xr, 1.35, wr, 0.4, "Nasıl çalışır?", size=19, bold=True, color=BLUE)
    _numbered(s, xr, 1.9, "1", "Gece 00.00", "evin yarınki 24 saatini, son 7 günün aynı saatlerinden tahmin eder "
              f"(eğitim gerekmez; ev başına gecede ~{N['ms_per_home']} ms, ölçüldü).", color=BLUE, text_color=INK, w=wr - 0.6)
    _numbered(s, xr, 2.85, "2", "Şebeke sinyali", "dağıtım şirketinin yoğun saatleri (bugün puant 17.00–22.00).",
              color=BLUE, text_color=INK, w=wr - 0.6)
    _numbered(s, xr, 3.55, "3", "Koordineli öneri", "her eve yalnızca kendi en yüksek saatlik tüketimini artırmayan saatler "
              "önerilir; evler bu saatlere dağıtılır. Hanenin yarın çalıştırıp çalıştırmayacağını bildirmesi gerekmez.",
              color=BLUE, text_color=INK, w=wr - 0.6)
    card_text(s, xr, 4.75, wr, 1.95, [
        [("Dağıtım şirketi için", {"bold": True, "size": 15, "color": BLUE})],
        "Grubun akşam yükü ve katılım oranına göre etkisi tek ekranda (canlı demoda “Dağıtım şirketi” sekmesi).",
        "Sinyal dağıtım şirketinden, bildirim perakende uygulamasından; hane her öneriyi reddedebilir.",
        "Veri: akıllı sayaç ya da panoya takılan ölçer; yalnızca saatlik tüketim, açık rızayla (KVKK).",
    ], fill=CARD, size=13, name="Dağıtım şirketi", space_after=4)
    footer(s, 3, note="Ekran tasarımı örnektir; TL örnek hesabı EPDK çok zamanlı tarifesiyle (vergiler hariç), yalnızca "
                      "bu tarifedeki haneler için")
    s.notes_slide.notes_text_frame.text = (
        "Ürün çok basit: her gece evin yarınını tahmin ediyoruz, dağıtım şirketinin yoğun saatlerine bakıyoruz ve hane "
        "için tek bir cümle üretiyoruz. Kaydırmak evin en yüksek saatlik tüketimini artırıyorsa, öneri yok: rutine dokunmuyoruz. "
        "Dağıtım şirketi tarafında evler farklı saatlere dağıtılıyor; bunu canlı demonun ilk sekmesinde gösteriyoruz.")


def pitch_demo(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    title(s, "Demo: aynı ev, iki akşam", size=30)
    text(s, 0.6, 1.18, 12.13, 0.4, "Fransa'da gerçek bir hane · makine 1 kW × 2 saat, her zamanki başlangıç 18.00 · "
         "günler kurala göre seçildi (her türün ilk test günü) · tahmin: Random Forest (7 günlük medyan aynı isabette)",
         size=13, color=INK_2)
    picture(s, FIG / "demo_evening.png", 0.6, 1.65, 12.13, 4.25, name="Demo grafiği")
    card_text(s, 0.6, 6.05, 12.13, 0.82, [
        [("Canlı dene: ", {"bold": True, "color": BLUE}),
         (f"{DEMO_URL} · kurulum gerektirmeyen çevrimdışı demo: GridPredict_Demo.html · “Siz olsanız?” deyip saati "
          "kendiniz seçin, sonra gerçek ölçümleri gösterin.", {})],
    ], fill=BLUE_TINT, size=13.5, name="Canlı demo", anchor=MSO_ANCHOR.MIDDLE)
    footer(s, 4)
    s.notes_slide.notes_text_frame.text = (
        "Aynı ev, iki akşam. Birinci gün uygulama makineyi 22.00'ye alıyor: tahmine göre evin tepesi yükselmiyor ve iki "
        "kilovatsaat puanttan çıkıyor. İkinci gün 22.00 evin tepesini yükseltecekti; uygulama her zamanki 18.00'de kalıyor. "
        "Seçici olmak, hanenin güvenini kazanmanın yolu.")


def pitch_evidence(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    title(s, "Kanıt: yeni 1.000 gerçek evde, önceden yazılmış test", size=30)
    text(s, 0.6, 1.18, 12.13, 0.4, f"Londra akıllı sayaçları, 2013 · önceki testte kullanılmayan 1.000 ev, 10 grup × 100 ev · "
         f"her grup ~{N['co_days_per_group']} gün · protokol ve başarı ölçütü çalıştırılmadan önce kaydedildi", size=13, color=INK_2)
    picture(s, FIG / "slide_feeder_coord.png", 0.6, 1.6, 12.13, 4.2, name="Londra grafiği")
    cards = [
        (BLUE_TINT, "Önceden yazılan ölçüt geçti", f"Tepe rastgele saatten {N['co_gap_random_all']} kW daha düşük (%95 güven aralığı "
                                                   f"{N['co_gap_random_all_lo']}–{N['co_gap_random_all_hi']}) ve puanttan "
                                                   f"%{N['co_shift_vs_random_pct']} daha çok kaydırma; sabit 22.00'ye göre "
                                                   f"{N['co_gap_timer']} kW (%{N['co_pct_timer']}) daha düşük."),
        (CARD, "Tahmin ne katıyor?", f"Tahminsiz eşit dağıtım {N['sv_base_peak_even_stagger']} kW; koordineli öneri "
                                     f"{N['sv_base_gap_even']} kW daha düşük, %{N['sv_base_shift_vs_even_pct']} daha çok kaydırır "
                                     "(sonradan)."),
        (AMBER_TINT, "Duyarlılık (sonradan)", f"Evlerin saatleri farklıyken de en düşük tepe "
                                              f"({N['sv_varied_usual_peak_coordinated']} kW; herkes 22.00: "
                                              f"{N['sv_varied_usual_peak_timer']}). Katılım düşükken (%30; herkes "
                                              "18.00'deyse %50) avantaj kaybolur (Ek 10)."),
    ]
    widths = [5.2, 3.3, 3.19]
    x = 0.6
    for (fill, head, body), w in zip(cards, widths, strict=True):
        card_text(s, x, 5.92, w, 0.98, [[(head + (" " if head.endswith("?") else ": "), {"bold": True}), (body, {})]], fill=fill,
                  size=11.5, name=head,
                  pad=0.12)
        x += w + 0.22
    footer(s, 5, note="Tindemans (2023), Low Carbon London, 4TU, CC BY 4.0 · protokol: feeder_coord.py (commit 59b89cc, "
                      "sonuçtan önce) · simülasyon")
    s.notes_slide.notes_text_frame.text = (
        "İlk testte sabit zamanlayıcıyı geçtik ama rastgele saat dağıtımı tepeyi biraz daha düşük tutuyordu. Bu yüzden "
        "koordineli bir öneri tasarladık ve testini, sonucu görmeden önce yazıp kaydettik: Londra'da hiç kullanmadığımız yeni "
        f"bin ev. Sonuç: grubun günlük tepesi rastgele dağıtımdan {N['co_gap_random_all']} kilovat, sabit zamanlayıcıdan "
        f"{N['co_gap_timer']} kilovat daha düşük; üstelik puanttan rastgele dağıtıma göre yüzde {N['co_shift_vs_random_pct']} "
        "daha çok enerji kayıyor. Önceden yazdığımız başarı ölçütü geçti.")


def pitch_business(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    background(s, NAVY)
    title(s, "Enerjisa için: değer, katılım arttıkça büyür", dark=True, size=30)
    text(s, 0.6, 1.25, 6.0, 0.62, "1.000 evin toplam yükünün günlük tepesi, bugüne göre (Londra'daki gerçek yükler; evlerin "
         "her zamanki saati 18.00–21.00 arası)", size=13.5, color=SOFT)
    rows = [("%30", N["sv_varied_accept_30_drop1000_coordinated"], N["sv_varied_accept_30_drop1000_timer"]),
            ("%50", N["sv_varied_accept_50_drop1000_coordinated"], N["sv_varied_accept_50_drop1000_timer"]),
            ("%100", N["sv_varied_usual_drop1000_coordinated"], None)]
    heads = [("Katılım", 1.3), ("GridPredict koordineli", 2.35), ("Katılanlar 22.00'de", 2.35)]
    x = 0.6
    for head, w in heads:
        text(s, x, 1.95, w, 0.4, head, size=13, bold=True, color=AMBER)
        x += w
    for i, (acc, co, tm) in enumerate(rows):
        y = 2.42 + i * 0.86
        card(s, 0.6, y, 6.0, 0.74, fill=NAVY_2, name=f"Katılım {acc}")
        text(s, 0.75, y + 0.13, 1.15, 0.5, acc, size=20, bold=True, color=WHITE)
        text(s, 1.9, y + 0.1, 2.35, 0.55, f"−{co} kW", size=24, bold=True, color=AMBER)
        tm_text = f"−{tm} kW" if tm is not None else f"+{N['sv_rise1000_timer']} kW"
        text(s, 4.25, y + 0.1, 2.3, 0.55, tm_text, size=24, bold=True, color=WHITE if tm is not None else "F28B82")
    text(s, 0.6, 5.08, 6.0, 1.75, [
        f"Az katılımda herhangi bir kaydırma işe yarar; katılım arttıkça herkesin aynı saati yeni bir tepe yaratır, "
        f"koordinasyon gerekir. %100 katılımda günde ~{N['sv_varied_usual_kwh1000_coordinated']} kWh puanttan "
        f"kayar (hanelerin faturasında, çok zamanlı tarifede ~{N['sv_varied_usual_tl1000_coordinated']} TL/gün).",
        f"Karbon etkisi pratikte sıfır: puant {N['co2_puant']}, 22.00–24.00 {N['co2_gece']} g CO₂e/kWh (Ek 11). "
        f"Önceden yazılmış testin senaryosunda (herkes 18.00'de, %100 katılım; 1.000 evin toplamı sonradan hesaplandı) "
        "tepe koordineli öneriyle "
        f"{N['sv_base_c_peak_coordinated']} kW, herkes 22.00'de {N['sv_base_c_peak_timer']} kW. Katılım ve saat varyantları "
        "sonradan eklendi; hepsi simülasyon.",
    ], size=11.5, color=SOFT, space_after=5)
    xr, wr = 6.95, 5.78
    card_text(s, xr, 1.3, wr, 2.95, [
        [("Nasıl uygulanır?", {"bold": True, "size": 15, "color": AMBER})],
        "Sinyal: dağıtım şirketinin (Başkent, AYEDAŞ, Toroslar) gün öncesi yoğun saatleri.",
        "Kanal: perakende şirketinin uygulaması ya da SMS; hane her öneriyi reddedebilir.",
        f"Veri: akıllı sayaç ya da panoya takılan ölçer; açık rıza (KVKK). Hesaplama ev başına gecede ~{N['ms_per_home']} ms.",
        "Teşvik: kabul edilen kaydırmaya puan ya da indirim; tutarı ve donanım maliyeti pilotta belirlenecek.",
    ], fill=NAVY_2, size=12.5, color=WHITE, name="Uygulama", space_after=4)
    card_text(s, xr, 4.4, wr, 2.42, [
        [("Önerimiz: 20 hanelik pilot · henüz yapılmadı", {"bold": True, "size": 15, "color": AMBER})],
        "4 hafta: 2 hafta ölçüm, 2 hafta gece tavsiyesi.",
        "Başarı ölçütleri önceden yazılı: kabul ≥ %30, ev tepesi artmasın, puant payı düşsün.",
        "Sonra: gerçek bir dağıtım hattında koordineli saat dağıtımı.",
    ], fill=NAVY_2, size=12.5, color=WHITE, name="Pilot", space_after=4)
    footer(s, 6, dark=True, note="Londra akıllı sayaçları, yeni 1.000 ev · tepe = 1.000 evin toplam yükünün günlük tepesi · "
                                 "EPDK tarifesi 4 Nisan 2026, vergiler hariç · ayrıntı: Ek 9–11")
    s.notes_slide.notes_text_frame.text = (
        "Dağıtım şirketi için asıl soru: kaç ev katılırsa ne değişir? Evlerin her zamanki saatleri farklıyken, bin evde "
        f"yüzde elli katılımla akşam tepesi bugünden yaklaşık {N['sv_varied_accept_50_drop1000_coordinated']} kilovat düşük; "
        f"herkes katılırsa {N['sv_varied_usual_drop1000_coordinated']}. Herkes aynı 22.00 zamanlayıcısını kullansaydı tepe "
        f"bugünden {N['sv_rise1000_timer']} kilovat yüksek olurdu. Az katılımda basit kaydırma da işe yarıyor; bunu "
        "saklamıyoruz. Koordinasyonun değeri katılımla büyüyor. İstediğimiz şey yirmi hanelik, dört haftalık, başarı "
        "ölçütleri önceden yazılmış bir pilot.")


def appendix_flexibility(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    title(s, "Ek 7 · Fransa'da şebeke esnekliği: aynı 186 gün", size=30)
    text(s, 0.6, 1.18, 12.13, 0.4, "1 kW × 2 saat makine, 18.00–24.00 arasında çalışabilir, her zamanki başlangıç 18.00; "
         "puant 17.00–22.00 · her plan aynı 2 kWh'i tüketir · öneri yalnızca gece yarısı tahminine bakar", size=14,
         color=INK_2)
    picture(s, FIG / "flexibility_france.png", 0.6, 1.7, 12.13, 3.6, name="Fransa esneklik grafiği")
    fx = json.loads((config.OUTPUT_DIR / "metrics.json").read_text(encoding="utf-8"))["flexibility_exploratory"]
    from .textfmt import tr_num as _t
    card_text(s, 0.6, 5.45, 12.13, 1.35, [
        [("Okuma: ", {"bold": True}),
         ("Sabit 22.00 zamanlayıcısı en çok enerjiyi kaydırır ama evin tepesini en sık yükseltir. Esneklik kuralı, "
          "tahmine göre evin tepesini yükseltmeyen saatler arasından puant dışına en çok enerjiyi taşıyanı seçer.", {})],
        [("Esneklik kuralı − sabit 22.00, ortalama ev tepesi düşüşü: ", {"bold": True}),
         (f"{_t(fx['flex_vs_timer_mean_peak_improvement_kw'], 3)} kW, %95 GA [{_t(fx['flex_vs_timer_ci95_low_kw'], 4)}; "
          f"{_t(fx['flex_vs_timer_ci95_high_kw'], 3)}] (sıfırı kapsıyor). Geriye dönük keşif; ölçülmüş şebeke yükü değil.",
          {})],
    ], size=13, name="Esneklik okuma notu", space_after=4)
    footer(s, 7, label="Ek 7/14")
    s.notes_slide.notes_text_frame.text = (
        "Fransa'daki hanede aynı akşam senaryosu: makine 18.00 ile 24.00 arasında çalışabilir, her zamanki saat 18.00. "
        "Sabit 22.00 zamanlayıcısı en çok enerjiyi puanttan çıkarır ama evin tepesini en sık yükseltir. Esneklik kuralı, "
        "tahmine göre evin tepesini yükseltmeyen saatler arasından seçer; daha az kaydırır, evi daha az zorlar. Tek bir "
        "evde bu fark istatistiksel olarak net değil; asıl sonuç Londra'daki ev gruplarında.")

def appendix_grid(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    title(s, "Ek 8 · Evlerin toplam yükü ve önerilen ürün akışı", size=30)
    text(s, 0.6, 1.18, 7.5, 0.4, f"Almanya, 2017 · {N['agg_days']} gün · her gün ölçümü olan evlerin toplamı "
         f"(ort. {N['agg_homes']} ev)", size=13, color=INK_2)
    picture(s, FIG / "slide_aggregate_profile.png", 0.6, 1.62, 7.5, 3.66, name="Toplam yük grafiği")
    card_text(s, 0.6, 5.42, 7.5, 1.45, [
        [("Toplam günlük tepe (ortalama): ", {"bold": True}),
         (f"her zamanki 18.00 {N['agg_usual']} · sabit 22.00 {N['agg_timer']} · yalnız ev tepesi {N['agg_peak']} "
          f"(puanttan daha az kaydırır) · GridPredict {N['agg_flex']} kW.", {})],
        [("Sabit 22.00 − GridPredict: ", {"bold": True}),
         (f"{N['agg_gap']} kW, %95 GA [{N['agg_ci_lo']}; {N['agg_ci_hi']}]; {N['agg_days']} günün "
          f"{iyelik_de(N['agg_lower'])} daha düşük, {iyelik_de(N['agg_higher'])} daha yüksek. Zamanlayıcıda toplam tepe "
          f"{N['agg_timer_22']}/{N['agg_days']} günde 22.00–24.00'te.", {})],
        [("Sınır: ", {"bold": True, "color": AMBER_DARK}),
         ("gerçek bir dağıtım hattı değil, küçük bir ev grubu; ölçüt sonuçlar görüldükten sonra eklendi, kural "
          "değiştirilmedi.", {})],
    ], fill=CARD, size=11.5, name="Toplam yük özeti", space_after=3)
    text(s, 8.45, 1.18, 4.3, 0.4, "Önerilen ürün akışı", size=17, bold=True, color=BLUE)
    steps = [
        ("Ölçüm", "akıllı sayaç ya da panoya takılan ölçer; saatlik veri, hane onayıyla"),
        ("00.00 tahmin", f"son 7 günün medyanı; eğitim yok, ev başına gecede ~{N['ms_per_home']} ms (bu dizüstünde ölçüldü)"),
        ("Şebeke sinyali", "dağıtım şirketinin gün öncesi yoğun saatleri; bugün puant 17.00–22.00 varsayılıyor"),
        ("Öneri", "yalnızca evin tahmini tepesini yükseltmeyen bir saat varsa: uygulama ya da SMS"),
        ("Geri bildirim", "kabul / ret ve ölçülen tepe kaydedilir; pilotun göstergeleri bunlar"),
    ]
    y = 1.72
    for k, (head, body) in enumerate(steps, 1):
        _numbered(s, 8.45, y, str(k), head, body, color=BLUE, text_color=INK, w=3.75)
        y += 1.02
    footer(s, 8, label="Ek 8/14", note="OPSD Household Data v2020-04-15 (CoSSMic), CC BY · simülasyon; ölçülmüş şebeke "
                                     "yükü değil")
    s.notes_slide.notes_text_frame.text = (
        "Bir dağıtım şirketi tek bir evin tepesine değil, evlerin toplamına bakar. Almanya'daki evleri her gün topladık. "
        f"Sabit 22.00 zamanlayıcısı bütün evleri aynı saate topladığı için toplam tepe ortalama {N['agg_timer']} kilovat; "
        f"tahmine göre dağılan başlangıçlarda {N['agg_flex']} kilovat. Bu ölçütü sonradan ekledik ve küçük bir ev grubu; "
        "gerçek bir hat değil. Sağda ürünün nasıl çalışacağı: saatlik ölçüm, gece tahmini, şirketin sinyali, öneri ve "
        "geri bildirim.")


def appendix_tariff(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    title(s, "Ek 9 · Örnek hesap: fatura ve ölçek (ölçülmüş tasarruf değil)", size=30)
    text(s, 0.6, 1.18, 12.13, 0.4, "EPDK tarife tablosu, 4 Nisan 2026'dan itibaren geçerli (Kurul Kararı 14461) · AG tek terim "
         "mesken · enerji + dağıtım bedeli, vergiler hariç", size=13, color=INK_2)
    table(s, 0.6, 1.75, [2.3, 1.25, 1.05], [
        ["Çok zamanlı · gündüz", "06.00–17.00", N["tl_gunduz"]],
        ["Çok zamanlı · puant", "17.00–22.00", N["tl_puant"]],
        ["Çok zamanlı · gece", "22.00–06.00", N["tl_gece"]],
        ["Tek zamanlı · ≤8 kWh/gün", "tüm gün", N["tl_single_low"]],
        ["Tek zamanlı · >8 kWh/gün", "tüm gün", N["tl_single_high"]],
    ], ["Tarife", "Saat", "TL/kWh"], size=12, row_h=0.36, name="Tarife")
    card_text(s, 0.6, 4.0, 4.6, 0.82, [
        [("Puant − gece: ", {"bold": True}), (f"{N['tl_diff']} TL/kWh. Makinenin 18.00 çevrimi {N['tl_cycle_usual']} TL, "
                                              f"22.00 çevrimi {N['tl_cycle_timer']} TL.", {})],
    ], fill=AMBER_TINT, size=12.5, name="Fark")
    text(s, 5.55, 1.75, 7.2, 0.35, "Almanya simülasyonu, hane-günü başına (1.313 gün)", size=14, bold=True)
    table(s, 5.55, 2.15, [2.9, 2.1, 2.18], [
        ["Sabit 22.00", N["de_kwh_timer"], N["tl_de_timer"]],
        ["Yalnız ev tepesi", N["de_kwh_peak"], N["tl_de_peak"]],
        ["GridPredict esneklik", N["de_kwh_flexibility"], N["tl_de_flex"]],
    ], ["Plan", "Puanttan kayan kWh", "TL (çok zamanlı)"], size=13, row_h=0.46, name="Plan TL")
    text(s, 5.55, 4.1, 7.2, 0.35, "Ölçek: 1.000 ev, Londra, koordineli öneri (saatler farklı, Ek 10)", size=14, bold=True)
    table(s, 5.55, 4.5, [1.6, 1.85, 1.85, 1.88], [
        ["%30", N["sv_varied_accept_30_kwh1000_coordinated"], N["sv_varied_accept_30_drop1000_coordinated"],
         N["sv_varied_accept_30_tl1000_coordinated"]],
        ["%50", N["sv_varied_accept_50_kwh1000_coordinated"], N["sv_varied_accept_50_drop1000_coordinated"],
         N["sv_varied_accept_50_tl1000_coordinated"]],
        ["%100", N["sv_varied_usual_kwh1000_coordinated"], N["sv_varied_usual_drop1000_coordinated"],
         N["sv_varied_usual_tl1000_coordinated"]],
    ], ["Katılım", "Puanttan kWh/gün", "Tepe düşüşü kW", "TL/gün"], size=13, row_h=0.42, name="Senaryo")
    card_text(s, 0.6, 4.95, 4.6, 1.95, [
        [("Okuma: ", {"bold": True}),
         ("tarife tek başına herkesi 22.00'ye iter: sabit zamanlayıcı faturada daha çok kazandırır ama evleri aynı saate "
          f"toplar (toplam tepe {N['agg_timer']} kW; kuralla {N['agg_flex']} kW).", {})],
        [("Sınır: ", {"bold": True, "color": AMBER_DARK}),
         (f"az tüketen hane için tek zamanlı tarife ({N['tl_single_low']}) gece fiyatından bile ucuz; fark yalnızca çok "
          "zamanlı tarifedeki hanede oluşur. Asıl değer dağıtım şirketinde. Karbon etkisi pratikte sıfır (Ek 11); kabul oranı "
          "bilinmiyor.",
          {})],
    ], fill=CARD, size=11.5, name="Okuma", space_after=4)
    footer(s, 9, label="Ek 9/14", note="EPDK, Elektrik Faturalarına Esas Tarife Tabloları (4 Nisan 2026) · ölçek: Londra, yeni "
                                     "1.000 ev, makine haftada ~4 gün, tepe = 1.000 evin toplam yükünün günlük tepesi · TL "
                                     "yuvarlanmamış fiyatlarla hesaplandı")
    s.notes_slide.notes_text_frame.text = (
        f"'Bunun parasal karşılığı ne?' sorusuna: çok zamanlı tarifede puant {N['tl_puant']}, gece {N['tl_gece']} "
        f"lira. Puanttan geceye kayan her kilovatsaat {N['tl_diff']} lira daha ucuz. Almanya simülasyonunda kural hane-günü "
        f"başına ortalama {N['tl_de_flex']} lira eder; sabit zamanlayıcı {N['tl_de_timer']} lira eder ama bütün evleri aynı "
        "saate toplar. Bu bir örnek hesap; ölçülmüş tasarruf değil. Karbon etkisi Ek 11'de: pratikte sıfır.")


def appendix_sensitivity(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    title(s, "Ek 10 · Duyarlılık: koordineli öneri hangi varsayımlara dayanıyor?", size=28)
    text(s, 0.6, 1.15, 12.13, 0.4, "Aynı yeni 1.000 Londra evi · grubun günlük tepesi (kW) · sonradan eklendi, kurallar aynı · "
         "katılım yaklaşık: %10/30/50 → 113/300/503 ev · en düşük mavi", size=12, color=INK_2)
    plans = ("usual", "timer", "random_all", "even_stagger", "flexibility", "coordinated")
    variants = [("Ana test: herkes 18.00, %100 katılım", "base"),
                ("Kimin çalıştıracağı bilinmeden", "no_intent"),
                ("Saatler farklı (18–21), %100", "varied_usual"),
                ("Saatler farklı, %50 katılım", "varied_accept_50"),
                ("Saatler farklı, %30 katılım", "varied_accept_30"),
                ("Herkes 18.00, %50 katılım", "accept_50"),
                ("Herkes 18.00, %30 katılım", "accept_30"),
                ("Herkes 18.00, %10 katılım", "accept_10"),
                ("1 kWh'lik çevrim (0,5 kW × 2 sa)", "small_cycle")]
    rows = []
    for label, v in variants:
        vals = [N[f"sv_{v}_peak_{p}"] for p in plans]
        best = min(float(x.replace(",", ".")) for x in vals)
        rows.append([label] + [[(x, {"bold": True, "color": BLUE})] if float(x.replace(",", ".")) == best else x
                               for x in vals])
    table(s, 0.6, 1.62, [3.43, 1.35, 1.45, 1.35, 1.75, 1.4, 1.4], rows,
          ["Varsayım", "Bugün", "Sabit 22.00", "Rastgele", "Eşit (tahminsiz)", "Esneklik k.", "Koordineli"], size=12,
          row_h=0.4, name="Duyarlılık")
    card_text(s, 0.6, 5.85, 12.13, 0.9, [
        [("Okuma: ", {"bold": True}),
         ("Kimin çalıştıracağı bilinmese de sonuç aynı. Tahminsiz eşit dağıtım her satırda koordineli önerinin gerisinde: "
          "tahmin işe yarıyor. Saatler farklıyken herkesin 22.00'si tepeyi bugünden yükseltir. ", {}),
         ("Zayıf yan: ", {"bold": True, "color": AMBER_DARK}),
         ("katılım düşükken (%30; herkes 18.00'deyse %50) katılanları 22.00'ye almak eşit ya da daha iyi; "
          "koordinasyonun değeri katılımla büyür.", {})],
    ], fill=BLUE_TINT, size=12, name="Okuma", space_after=2)
    footer(s, 10, label="Ek 10/14", note="gridpredict/feeder_sensitivity.py · outputs/feeder_sensitivity.json · Tindemans "
                                       "(2023), Low Carbon London, CC BY 4.0 · simülasyon")
    s.notes_slide.notes_text_frame.text = (
        "Ana test tek bir varsayım setiydi: herkes 18.00'de, herkes katılıyor. Burada varsayımları tek tek değiştirdik. "
        "Hanenin yarın çalıştıracağını bildirmesi gerekmiyor. Evlerin saatleri farklıyken sabit zamanlayıcı tepeyi "
        "bugünden yükseltiyor ve koordinasyon en iyi sonucu veriyor. Ama katılım düşükken basit kaydırma da aynı işi "
        "görüyor; bunu açıkça söylüyoruz.")


def appendix_carbon(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    title(s, "Ek 11 · Karbon: puanttan 22.00'ye kaydırmak iklim için nötr", size=28)
    text(s, 0.6, 1.15, 12.13, 0.4, f"EPİAŞ Şeffaflık, Gerçek Zamanlı Üretim (TEİAŞ) · {N['co2_hours']} saat, Aralık 2025 – "
         "Kasım 2026 · IPCC AR5 yaşam döngüsü medyanları · ortalama yoğunluk, marjinal değil", size=12.5, color=INK_2)
    picture(s, FIG / "slide_turkey_carbon.png", 0.6, 1.62, 12.13, 4.1, name="Karbon grafiği")
    cards = [
        (BLUE_TINT, "Sonuç", f"Puant {N['co2_puant']}, 22.00–24.00 {N['co2_gece']} g CO₂e/kWh: kaydırılan her kWh "
                             f"{N['co2_delta']} g ({N['co2_delta_pct'].replace('+', '+%')}). 1.000 evde günde "
                             f"{N['co2_kg_day']} kg; pratikte sıfır."),
        (CARD, "Neden", f"Gece doğal gazın payı %{N['co2_gas_puant']} → %{N['co2_gas_gece']} düşüyor, kömür ve linyitin "
                       f"payı %{N['co2_coal_puant']} → %{N['co2_coal_gece']} artıyor; hidro iki pencerede de "
                       f"%{N['co2_hyd_puant']}. {N['co2_months_dirtier']}/12 ayda gece daha kirli."),
        (AMBER_TINT, "Sınır", "Yalnızca lisanslı üretim: lisanssız güneş tabloda yok, gündüz olduğundan kirli görünüyor. "
                              f"Kömür ağırlıklı katsayılarla fark {N['co2_delta_heavy']} g/kWh."),
    ]
    w = (12.13 - 2 * 0.22) / 3
    for i, (fill, head, body) in enumerate(cards):
        card_text(s, 0.6 + i * (w + 0.22), 5.85, w, 1.02, [[(head + ": ", {"bold": True}), (body, {})]], fill=fill,
                  size=11.5, name=head, pad=0.12)
    footer(s, 11, label="Ek 11/14", note="gridpredict/carbon.py · samples/epias_uretim_ozeti_2025-12_2026-11.csv · "
                                       "outputs/turkey_carbon.json · katsayılar: IPCC AR5 WGIII Annex III, Tablo A.III.2")
    s.notes_slide.notes_text_frame.text = (
        "Karbonu sorarlarsa: hesapladık ve olumlu çıkmadı. EPİAŞ'ın bir yıllık saatlik üretim verisinde akşam puantının "
        f"ortalama yoğunluğu {N['co2_puant']}, gece 22 ile 24 arası {N['co2_gece']} gram. Yani puanttan geceye kaydırmak "
        "iklim için nötr, hatta biraz olumsuz. Çünkü gece doğal gazın payı azalıyor, kömür ve linyitin payı artıyor. "
        "GridPredict'in değeri "
        "karbon değil, şebeke tepesi ve hat kaybı. Sinyal değiştirilebilir; ama hangi saatin gerçekten temiz olduğunu "
        "göstermek için lisanssız güneşi de içeren saatlik veri gerekir.")


def slide_external(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    title(s, "Almanya'da 6 ev: kural hiç ayarlanmadan sınandı", size=30)
    text(s, 0.6, 1.18, 12.13, 0.4, f"OPSD (CoSSMic), 2017 · {N['ext_days']} hane-günü · Fransa'daki 7 günlük medyan ve "
         "esneklik kuralı aynen uygulandı · puant 17.00–22.00", size=15, color=INK_2)
    picture(s, FIG / "slide_external_validation.png", 0.6, 1.78, 12.13, 4.15, name="Harici doğrulama grafiği")
    cards = [
        (BLUE_TINT, "Tahmin", f"Medyan 6/6 evde daha isabetli: MAE {N['ext_mae_median']} kW, dünün aynı saati "
                              f"{N['ext_mae_yesterday']} kW (%{N['ext_mae_gain']} daha az hata)."),
        (CARD, "Esneklik", f"Kural puant dışına {N['ext_shift']} kWh taşıdı (sabit 22.00: {N['ext_timer_shift']}). "
                          f"Çok zamanlı tarifede hane-günü başına {N['tl_de_flex']} TL (sabit 22.00: {N['tl_de_timer']} TL)."),
        (AMBER_TINT, "Toplam yük", f"Zamanlayıcı evleri aynı saate topluyor: toplam tepe {N['agg_timer']} kW. Kuralla "
                                  f"{N['agg_flex']} kW; {N['agg_days']} günün {iyelik_de(N['agg_lower'])} daha düşük."),
    ]
    w = (12.13 - 2 * 0.22) / 3
    for i, (fill, head, body) in enumerate(cards):
        card_text(s, 0.6 + i * (w + 0.22), 6.08, w, 0.85, [[(head + ": ", {"bold": True}), (body, {})]], fill=fill,
                  size=12, name=head, pad=0.14)
    footer(s, 4, note="Yalnız ev tepesi: puanta bakmadan evin tahmini tepesini en aza indiren saat · toplam yük sonradan "
                      "eklendi (Ek 8) · şebekeden çekilen güç · simülasyon · OPSD v2020-04-15, CC BY")
    s.notes_slide.notes_text_frame.text = (
        f"Tek bir Fransız hanesi yetmez. Bu yüzden kuralı hiç ayarlamadan Almanya'daki altı farklı evin {N['ext_days']} "
        "gününde denedik. Yedi günlük medyan altı evin hepsinde dünün aynı saatinden daha isabetli. Esneklik kuralı "
        f"yoğun akşam penceresinden {N['ext_shift']} kilovatsaat taşıdı; sabit bir 22.00 zamanlayıcısı daha fazlasını "
        f"taşıdı ama evin tepesini {N['ext_timer_harm']} günde yükseltti, bizim kuralımız {N['ext_harm']} günde. "
        "Bir dağıtım şirketi için asıl önemli olan evlerin toplamı: sabit zamanlayıcı herkesi 22.00'ye topladığı için "
        f"toplam tepe {N['agg_timer']} kilovata çıkıyor; tahmine göre dağılan başlangıçlarda {N['agg_flex']} kilovat. "
        "Bu toplam yük ölçütünü sonuçları gördükten sonra ekledik; kuralı değiştirmedik.")


def slide_turkey_pilot(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    background(s, NAVY)
    title(s, "Türkiye için sıradaki adım: gerçek şebeke sinyali ve gönüllü pilot", dark=True, size=28)
    card(s, 0.6, 1.35, 7.05, 4.25, fill=WHITE, name="EPİAŞ grafiği kartı")
    picture(s, FIG / "slide_turkey_monthly.png", 0.7, 1.43, 6.85, 4.1, name="EPİAŞ grafiği")
    text(s, 0.6, 5.75, 7.05, 1.15, [
        [("Neden önemli? ", {"bold": True, "color": AMBER}),
         (f"EPİAŞ verisinde puant (17–22), {N['tr_n']} ayın {iyelik_de(N['tr_puant_gt_late'])} 22.00–24.00'ten ortalama "
          f"{N['tr_puant_gap']} GW daha yüklü: yükü puanttan sonraya kaydırmak şebeke için anlamlı. Ama günün en yüksek "
          f"saati {N['tr_peak_day']} ayda gündüz; yoğun pencereyi dağıtım şirketinin gün öncesi sinyali belirlemeli.", {})],
        [("Her ay bir hafta içi gün; ulusal yük, yerel dağıtım bölgesinden farklı olabilir.", {"size": 12, "color": SOFT})],
    ], size=14, color=WHITE, space_after=4)
    xr, wr = 7.95, 4.78
    text(s, xr, 1.35, wr, 0.4, "Önerilen pilot · henüz yapılmadı", size=17, bold=True, color=AMBER)
    steps = [("1", "Veri", "saatlik tüketim akıllı sayaçtan ya da panoya takılan bir ölçerden; hane onayıyla"),
             ("2", "Hafta 1–4", "2 hafta yalnızca ölçüm, 2 hafta gece 00.00 tavsiyesi; her öneri reddedilebilir"),
             ("3", "Ölçülecek", "kabul ve ret oranı, kayan kWh, ölçülen günlük tepe")]
    y = 1.9
    for num, head, body in steps:
        _numbered(s, xr, y, num, head, body, w=wr - 0.65)
        y += 0.82
    card_text(s, xr, 4.45, wr, 2.45, [
        [("Bugün hazır", {"bold": True, "size": 15, "color": AMBER})],
        "Türkçe demo + çevrimdışı HTML sürümü",
        "2 dakika 33 saniyelik seslendirilmiş, altyazılı tanıtım filmi",
        "“Kendi verinle dene”: saatlik sayaç CSV'si yalnızca bilgisayarda işlenir",
        [("Örnek hesap: ", {"bold": True, "color": AMBER}),
         (f"çok zamanlı tarifede puanttan geceye kayan her kWh {N['tl_diff']} TL daha ucuz (EPDK, 4 Nisan 2026, vergiler "
          "hariç). Ölçülmüş tasarruf değil; karbon pilotta (Ek 9).", {})],
    ], fill=NAVY_2, size=13, color=WHITE, name="Hazır olanlar", space_after=5)
    footer(s, 5, dark=True, note=f"EPİAŞ Türkiye Elektrik Piyasası Günlük Raporları, {N['tr_first']} – {N['tr_last']} "
                                 "(her ay bir gün) · pilot önerisi; sonuçları simülasyondan ayrı raporlanacak")
    s.notes_slide.notes_text_frame.text = (
        f"Türkiye'de EPİAŞ'ın son {N['tr_n']} ayına baktık: puant her ay gece saatlerinden daha yüklü, yani yükü kaydırmak "
        f"anlamlı. Ama günün zirvesi {N['tr_peak_day']} ayda gündüz oluşuyor; yoğun saati sabit varsaymak yerine dağıtım "
        "şirketinin gerçek sinyalini kullanmak gerekiyor. Sıradaki adım "
        "gönüllü hanelerle dört haftalık bir pilot: önce rutini ve sayaç verisini kaydediyoruz, sonra her gece tavsiye "
        "veriyoruz ve kaç önerinin kabul edildiğini, ne kadar enerji kaydığını ve ölçülen tepeyi raporluyoruz.")


def appendix_data(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    title(s, "Ek 1 · Veri: Fransa'da bir hanenin 4 yıllık dakika ölçümleri", size=30)
    stats = [(N["raw_rows"], f"dakika satırı ({N['first_ts']} – {N['last_ts']})"),
             (N["valid_hours"], f"geçerli saat (%{N['valid_share']}): 60 dakikanın hepsi ölçülmüş"),
             (N["excluded_hours"], "geçersiz saat: silinmedi, indekste boş bırakıldı"),
             (N["full_days"], "24 saati de geçerli olan gün")]
    w = (12.13 - 3 * 0.3) / 4
    for i, (big, small) in enumerate(stats):
        stat(s, 0.6 + i * (w + 0.3), 1.45, w, 1.2, big, small, name=f"İstatistik {i + 1}")
    picture(s, FIG / "slide_example_week.png", 0.6, 2.95, 7.6, 3.85, name="Örnek hafta")
    text(s, 8.55, 2.95, 4.18, 0.4, "Nasıl hazırladık?", size=18, bold=True)
    text(s, 8.55, 3.45, 4.18, 3.4, [
        "Date, Time ve Global_active_power okundu; tarih gün-önce (16/12/2006), ayraç noktalı virgül, '?' eksik değer.",
        "Zaman sıralı, tekrar yok, dakika ızgarası kesintisiz.",
        "Hedef: saatlik ortalama aktif güç (kW). Bir saat, ancak 60 farklı geçerli dakika varsa geçerli.",
        "Geçersiz saatler indekste kalır; böylece 24 kaydırmak her zaman tam 24 saat demek.",
        [("Sınır: ", {"bold": True}),
         (f"saatlik ortalama kısa tepeleri gizler. En yüksek dakika {N['max_minute_kw']} kW, "
          f"en yüksek saatlik ortalama {N['max_hour_kw']} kW.", {})],
    ], size=14, color=INK, space_after=7)
    footer(s, 1, label="Ek 1/14")
    s.notes_slide.notes_text_frame.text = (
        f"Veri UCI'den: Paris yakınındaki Sceaux'da tek bir hanenin {N['first_ts']} ile {N['last_ts']} arasındaki "
        f"dakikalık ölçümleri, {N['raw_rows']} satır. Ham veriyi saatlik ortalama güce çevirdik ama bir kural koyduk: "
        "bir saatin 60 dakikasının hepsi ölçülmemişse o saati geçersiz sayıyoruz. Geçersiz saatleri silmiyoruz, "
        "boş bırakıyoruz; çünkü silseydik 'dünün aynı saati' dediğimiz kaydırma bazen yanlış saate denk gelirdi. "
        f"Bir sınırı baştan söyleyeyim: saatlik ortalama kısa sıçramaları gizliyor. En yüksek dakika "
        f"{N['max_minute_kw']} kW iken en yüksek saatlik ortalama {N['max_hour_kw']} kW.")


def appendix_method(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    title(s, "Ek 2 · Gece 00.00'da 24 saatlik tahmin, geleceğe bakmadan", size=30)
    # --- timeline
    x0, bw, gap, yb = 0.6, 0.78, 0.07, 2.25
    labels = [f"D−{k}" for k in range(7, 0, -1)] + ["D"]
    for i, lab in enumerate(labels):
        x = x0 + i * (bw + gap)
        fill = AMBER_TINT if lab == "D" else BLUE_TINT
        card_text(s, x, yb, bw, 0.55, [[(lab, {"bold": True, "size": 14})]], fill=fill, pad=0.05,
                  anchor=MSO_ANCHOR.MIDDLE, name=f"Gün {lab}").text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    mid_x = x0 + 7 * (bw + gap) - gap / 2
    arrow(s, mid_x, 1.55, mid_x, 3.0, color=AMBER, width=2.5, head=False)
    text(s, mid_x - 2.6, 1.5, 2.5, 0.35, "00.00 · tahmin anı", size=13, bold=True, color="B07A00",
         align=PP_ALIGN.RIGHT)
    text(s, x0, 1.85, 5.9, 0.35, "Bilinen geçmiş: kullanılabilir", size=13, color=INK_2)
    text(s, mid_x + 0.12, 1.85, 1.2, 0.35, "Bilinmiyor", size=13, color=INK_2)
    cx = lambda i: x0 + i * (bw + gap) + bw / 2  # noqa: E731
    arrow(s, cx(6), 3.05, cx(7) - 0.1, 3.05, color=ORANGE, width=2)
    text(s, cx(4) - 0.3, 2.9, 1.9, 0.3, "24 saat önce", size=12, color=INK_2, align=PP_ALIGN.RIGHT)
    arrow(s, cx(0), 3.4, cx(7) - 0.1, 3.4, color=AQUA, width=2)
    text(s, cx(1) - 0.2, 3.45, 3.0, 0.3, "168 saat önce (geçen hafta)", size=12, color=INK_2)
    card_text(s, 0.6, 3.95, 6.9, 0.85, [[
        ("Örnek: ", {"bold": True}),
        ("Salı 19.00 tahmin edilirken Pazartesi 19.00 kullanılabilir; Salı 18.00 kullanılamaz, çünkü "
         "Salı'nın tüm tahminleri gece yarısı verildi.", {})]], size=14, name="Örnek kartı")
    text(s, 0.6, 5.0, 6.9, 0.35, "Her hedef saat için girdiler", size=16, bold=True)
    text(s, 0.6, 5.4, 3.35, 1.5, ["Saat, haftanın günü, ay", "24 saat önceki ölçüm", "168 saat önceki ölçüm"],
         size=14, color=INK, space_after=5)
    text(s, 4.0, 5.4, 3.5, 1.5, ["Son 7 günün aynı saat ortalaması (en az 4/7 geçerli değer)",
                                 "24 saatin tahmini birlikte üretilir"], size=14, color=INK, space_after=5)
    # --- methods
    xr, wr = 7.85, 4.88
    methods = [
        (ORANGE, "Dünün / geçen haftanın aynı saati", "24 ve 168 saat önceki değer (önceden ilan)."),
        (AQUA, "Son 7 gün ortalaması / medyanı", "Sonradan eklenen kıyas; en az 4/7 gün."),
        (BLUE, "Random Forest", f"100 ağaç, sabit tohum. Derinlik 8 ve 16 denendi; doğrulama MAE "
                               f"{N['val_mae_d8']} / {N['val_mae_d16']} kW → {N['depth']} seçildi. "
                               "Eğitim+doğrulama ile yeniden eğitilip testte donduruldu."),
    ]
    y = 1.5
    for color, head, body in methods:
        h = 1.25 if head == "Random Forest" else 0.72
        card(s, xr, y, wr, h, name=head)
        dot = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(xr + 0.2), Inches(y + 0.2), Inches(0.2), Inches(0.2))
        dot.fill.solid()
        dot.fill.fore_color.rgb = rgb(color)
        dot.line.fill.background()
        text(s, xr + 0.55, y + 0.12, wr - 0.75, h - 0.2, [[(head, {"bold": True, "size": 15})], body],
             size=13, color=INK, space_after=2)
        y += h + 0.15
    text(s, xr, y + 0.05, wr, 0.3, "Kronolojik bölme (en az bir uygun saati olan gün, ~%70/15/15)", size=13, bold=True)
    text(s, xr, y + 0.42, wr, 0.95, [
        f"Eğitim {N['train_first']} – {N['train_last']} ({N['train_split_days']} gün)",
        f"Doğrulama {N['validation_first']} – {N['validation_last']} ({N['validation_split_days']} gün)",
        f"Test {N['test_first']} – {N['test_last']} ({N['test_split_days']} gün; {N['test_days']} tam gün puanlandı)",
    ], size=13, color=INK, space_after=1)
    card_text(s, xr, 5.85, wr, 1.0, [[
        ("Sızıntı testi: ", {"bold": True, "color": GOOD}),
        ("test gününün ve sonrasının ölçümleri rastgele değiştirildi → rastgele seçilen 20 günün hepsinde tahminler ve önerilen "
         f"saat aynı kaldı. {N['test_days']}/{N['test_days']} günde girdiler, gece yarısında kesilmiş geçmişten aynen "
         "yeniden üretildi.", {})]],
        size=12, name="Sızıntı testi")
    footer(s, 2, label="Ek 2/14")
    s.notes_slide.notes_text_frame.text = (
        "Tahmini gerçek hayattaki gibi kurduk: hedef günün 24 saatini gece 00.00'da, tek seferde tahmin ediyoruz. "
        "Bu yüzden modelin gördüğü en yeni bilgi dünün aynı saati. Örneğin Salı akşam 7'yi tahmin ederken Pazartesi "
        "akşam 7'yi kullanabiliriz ama Salı akşam 6'yı kullanamayız. Karşılaştırma için iki basit taban yöntemimiz var: "
        "dünün aynı saati ve geçen haftanın aynı saati. Random Forest'ta yalnızca iki derinliği denedik ve seçimi "
        "doğrulama dönemine göre yaptık; test dönemine model seçerken hiç bakmadık. Sızıntı olmadığını iki testle "
        "gösterdik: test gününün ölçümlerini rastgele sayılarla değiştirdiğimizde tahminler değişmedi.")


def appendix_forecast(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    title(s, "Ek 3 · Tahmin ayrıntıları: beş yöntem, aynı saatler", size=30)
    picture(s, FIG / "test_metrics.png", 0.6, 1.35, 6.9, 2.75, name="Beş yöntem")
    picture(s, FIG / "slide_mae_by_hour.png", 0.6, 4.2, 6.9, 2.7, name="Saate göre hata")
    rows = [
        ["Dünün aynı saati", N["mae_previous_day"], "taban (önceden)"],
        ["Geçen haftanın aynı saati", N["mae_previous_week"], "taban (önceden)"],
        ["Son 7 gün ortalaması", N["mae_same_hour_mean_7d"], "sonradan eklendi"],
        ["Son 7 gün medyanı", N["mae_same_hour_median_7d"], "sonradan eklendi"],
        ["Random Forest", N["mae_random_forest"], "ana model (önceden)"],
    ]
    table(s, 7.85, 1.4, [2.25, 1.0, 1.63], rows, ["Yöntem", "MAE (kW)", "Tür"], size=12, row_h=0.38,
          name="MAE tablosu")
    text(s, 7.85, 3.9, 4.88, 2.95, [
        [("Eşleştirilmiş gün bazlı bootstrap, %95 GA", {"bold": True})],
        f"RF − dünün aynı saati: [{N['mae_diff_lo']}; {N['mae_diff_hi']}] kW",
        f"7 gün medyanı − dünün aynı saati: [{N['median_vs_pd_lo']}; {N['median_vs_pd_hi']}] kW",
        f"RF − 7 gün medyanı: [{N['rf_vs_median_lo']}; {N['rf_vs_median_hi']}] kW",
        [("Mavi bant: ", {"bold": True}),
         (f"doğrulama hatalarından saat saat kurulan, %{N['interval_target']} kapsamayı hedefleyen ampirik bir hata "
          f"bandı. Testte gerçekleşen kapsama %{N['interval_cov']}; biçimsel bir garanti taşımaz.", {})],
        [("Hata ", {"bold": True}), ("en çok akşam saatlerinde büyüyor; tepe saatleri en zor kısım.", {})],
    ], size=13, space_after=6)
    footer(s, 3, label="Ek 3/14")
    s.notes_slide.notes_text_frame.text = (
        "Beş yöntemin hepsi aynı 4.904 saatte değerlendirildi. Random Forest ve son 7 günün medyanı pratikte aynı. "
        "Güven aralıkları günler eşleştirilerek hesaplandı. Mavi bant bir garanti değil; yüzde 80 kapsamayı hedefleyen "
        f"ampirik bir bant ve testte yüzde {N['interval_cov']} kapsadı.")


def appendix_robustness(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    title(s, "Ek 4 · Sonuç tek bir test dönemine mi bağlı?", size=30)
    picture(s, FIG / "slide_walk_forward.png", 0.6, 1.4, 7.7, 5.45, name="Kayan test grafiği")
    text(s, 8.6, 1.5, 4.13, 5.3, [
        [("Yöntem: ", {"bold": True}),
         (f"2008 Ç1 – 2010 Ç4 arası {N['wf_folds']} çeyrek. Her çeyrek için model, o çeyrekten önceki tüm "
          f"veriyle yeniden eğitildi ve yalnızca o çeyrekte test edildi ({N['wf_days']} tam gün). Ağaç derinliği "
          "sabit (8); bazı erken çeyreklerden sonraki doğrulama döneminde seçildi. Bu yüzden geriye dönük bir kontrol, "
          "gerçek zamanlı bir deneme değil.", {})],
        [("Tahmin: ", {"bold": True, "color": GOOD}),
         (f"RF {N['wf_rf_wins_pd']}/{N['wf_folds']} çeyrekte dünün aynı saatinden, {N['wf_rf_wins_pw']}/{N['wf_folds']} "
          f"çeyrekte geçen haftanın aynı saatinden daha az hatalı. Havuzlanmış MAE {N['wf_mae_rf']} kW, dünün aynı "
          f"saati {N['wf_mae_pd']} kW.", {})],
        [("Planlama: ", {"bold": True, "color": BAD}),
         (f"kazanç yalnızca {N['wf_sched_pos']}/{N['wf_folds']} çeyrekte pozitif; havuzlanmış ortalama "
          f"{N['wf_sched_rf']} kW. Gerçeği bilen kural ise {N['wf_sched_oracle']} kW.", {})],
        [("Sonuç: ", {"bold": True}),
         ("Tahmin kazancı da planlama boşluğu da tek bir test dönemine bağlı görünmüyor.", {})],
    ], size=14, space_after=10)
    footer(s, 4, label="Ek 4/14")
    s.notes_slide.notes_text_frame.text = (
        "'Belki test dönemi şanslıydı' denebilir. Bunu yanıtlamak için 2008'den itibaren her çeyrekte modeli "
        f"o ana kadarki veriyle yeniden eğittik. Random Forest {N['wf_folds']} çeyreğin {N['wf_rf_wins_pd']}'inde dünün "
        f"aynı saatinden daha iyi. Planlama ise yalnızca {N['wf_sched_pos']} çeyrekte kazanç sağlıyor. Dürüst not: ağaç "
        "derinliğini daha sonraki bir dönemde seçtik; bu yüzden bu test geriye dönük bir kontrol.")


def appendix_attempts(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    title(s, "Ek 5 · Planlamayı iyileştirmek için denediklerimiz", size=30)
    picture(s, FIG / "slide_window_comparison.png", 0.6, 1.4, 6.0, 2.95, name="Pencere karşılaştırması")
    rows = [
        ["Ana kural (önceden ilan edildi)", f"{N['imp_random_forest']} kW", "fark yok"],
        ["Hane kuralı (eşitlikte rutini korur)", f"{N['hh_imp']} kW", "anlamlı değil"],
        ["Eşikli kural (δ doğrulamada seçildi)", f"+{N['thr_imp']} kW", "anlamlı değil"],
        ["Geçmiş hata senaryoları ile beklenen tepe", f"+{N['scen_imp']} kW", "anlamlı değil"],
        [f"Üst kantil tahmin (q = {N['q_sel']})", f"{N['q_imp']} kW", f"p = {N['q_p']}"],
        ["Akşam penceresi 18–24, 1 kW", f"+{N['eve_imp']} kW", f"Holm p = {N['eve_p_holm']}"],
        [f"Akşam 18–24, 1 kW, zamanlayıcı {N['timer_e']} göre", f"+{N['eve_vs_timer']} kW",
         "aralık sıfırı kapsıyor"],
        ["Akşam penceresi 18–24, 2 kW", f"+{N['eve2_imp']} kW", f"Holm p = {N['eve2_p_holm']}"],
        ["Gerçeği bilen kural (üst sınır, 10–18)", f"+{N['oracle_imp']} kW", "ulaşılabilir en iyi"],
    ]
    table(s, 6.95, 1.45, [3.2, 1.15, 1.43], rows, ["Deneme (test, 186 gün)", "Tepe düşüşü", "Yorum"],
          size=11, row_h=0.4, name="Denemeler tablosu")
    text(s, 0.6, 4.55, 6.0, 2.3, [
        [("Okuma: ", {"bold": True}),
         (f"Akşamda RF önerisi her zamanki 18.00'i geçiyor (+{N['eve_imp']} kW; dünün aynı saati yalnızca "
          f"+{N['eve_pd_imp']} kW). Ama yalnızca doğrulama döneminden seçilen sabit {N['timer']} zamanlayıcısına göre "
          f"fark +{N['eve_vs_timer']} kW ve aralık sıfırı kapsıyor: kazancın bir kısmı basit bir 'daha geç başlat' "
          "kuralından geliyor. Tablodaki Holm p değerleri her zamanki 18.00 ile karşılaştırmadır; 22.00'ye göre "
          "fark için yalnızca güven aralığı verildi.", {})],
        [("Dürüstlük notu: ", {"bold": True}),
         (f"Bu denemeler ana sonuç görüldükten sonra yapıldı. Parametreler yalnızca doğrulama döneminde "
          f"seçildi; {N['n_comparisons']} senaryo karşılaştırması Holm yöntemiyle düzeltildi.", {})],
    ], size=14, space_after=10)
    text(s, 6.95, 5.75, 5.78, 1.1, [
        [("Yan bulgu: ", {"bold": True}),
         (f"Medyanı hedefleyen gradyan artırma testte MAE {N['hgb_mae']} kW verdi (RF {N['mae_random_forest']}). "
          "Önceden seçilmediği için ana sonuç değil; sonraki sürüm için aday.", {})],
    ], size=13, color=INK_2)
    footer(s, 5, label="Ek 5/14")
    s.notes_slide.notes_text_frame.text = (
        "Planlamanın neden işe yaramadığını anladıktan sonra üç düzeltme denedik: eşikli kural, hata senaryoları ve "
        "üst kantil tahmin. Hiçbiri öğleden sonra penceresinde anlamlı kazanç sağlamadı. Pencere akşama kaydığında "
        "tahmine dayalı öneri her zamanki 18.00'i çoklu test düzeltmesinden sonra da geçti; ama doğrulamada seçilmiş "
        "sabit bir 22.00 zamanlayıcısına göre fark anlamlı değil.")


def appendix_checks(prs, N):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    checks = json.loads((config.OUTPUT_DIR / "verification.json").read_text(encoding="utf-8"))["checks"]
    title(s, f"Ek 6 · Gerçek veride {len(checks)} otomatik kontrol: gelecek bilgisi sızmadı", size=27)
    half = (len(checks) + 1) // 2
    for col, chunk in enumerate((checks[:half], checks[half:])):
        rows = [[[("✓ " if c["passed"] else "✗ ", {"bold": True, "color": GOOD if c["passed"] else BAD}),
                  (c["check"], {})]] for c in chunk]
        table(s, 0.6 + col * 6.17, 1.35, [5.96], rows, ["Kontrol" if col == 0 else "Kontrol (devam)"],
              size=11, row_h=0.40, name=f"Kontroller {col + 1}")
    text(s, 0.6, 6.32, 12.13, 0.4, [[("Komut: ", {"bold": True}),
                                    (".venv/bin/python -m gridpredict verify · ayrıca otomatik birim ve demo testleri; "
                                     "temiz kurulumda metrikler birebir aynı", {})]], size=13, color=INK_2)
    footer(s, 6, label="Ek 6/14")
    s.notes_slide.notes_text_frame.text = (
        "Bu kontroller her çalıştırmada gerçek veri üzerinde tekrar ediliyor. En önemlisi bozma testi: test gününün ve "
        "sonrasının ölçümlerini rastgele sayılarla değiştirdik, 20 günün hiçbirinde tahmin ya da önerilen saat değişmedi.")


def _save(prs, name: str) -> None:
    out = config.SUBMISSION_DIR / name
    prs.save(out)
    print(f"[gridpredict] slides written to {out.relative_to(config.ROOT)}")
    pdf = out.with_suffix(".pdf")
    soffice = shutil.which("soffice")
    pdf.unlink(missing_ok=True)
    renderer = "LibreOffice"
    try:
        if not soffice:
            raise FileNotFoundError("LibreOffice bulunamadı")
        subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(config.SUBMISSION_DIR),
                        str(out)], check=True, capture_output=True, timeout=240)
        if not pdf.exists():
            raise FileNotFoundError("PDF oluşturulmadı")
    except (OSError, subprocess.SubprocessError):
        from .render_pdf import render
        renderer = "PPTX layout / Pillow (raster PDF)"
        render(out, pdf)
    print(f"[gridpredict] PDF written to {pdf.relative_to(config.ROOT)} ({renderer})")
    record_pdf(out, pdf, renderer)


def record_pdf(pptx, pdf, renderer=None) -> None:
    """Remember which PPTX and which result files each PDF was rendered from."""
    manifest = read_manifest()
    manifest[pptx.name] = {"pptx_sha256": sha256_of(pptx), "outputs_sha256": report.outputs_fingerprint(),
                           "pdf": pdf.name if pdf else None, "pdf_sha256": sha256_of(pdf) if pdf else None,
                           "renderer": renderer}
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _new_presentation(title_text: str) -> Presentation:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    prs.core_properties.title = title_text
    prs.core_properties.author = "Çağan Demircioğlu"
    prs.core_properties.subject = "EduCatHub İklim Değişikliği Hackathonu"
    return prs


def read_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}


def build_deck() -> None:
    N = numbers()
    write_sources_table(N)
    write_texts(N)
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    prs = _new_presentation("GridPredict: Evlerde Elektrik Talebi Tahmini ve Cihaz Planlama")
    for build in (pitch_title, pitch_problem, pitch_product, pitch_demo, pitch_evidence, pitch_business):
        build(prs, N)
    _save(prs, "GridPredict_sunum.pptx")
    extra = _new_presentation("GridPredict: Ek slaytlar (jüri soruları için)")
    for build in (appendix_data, appendix_method, appendix_forecast, appendix_robustness, appendix_attempts,
                  appendix_checks, appendix_flexibility, appendix_grid, appendix_tariff):
        build(extra, N)
    appendix_sensitivity(extra, N)
    appendix_carbon(extra, N)
    for n, build in ((12, slide_interaction), (13, slide_forecast), (14, slide_external)):
        build(extra, N)
        to_appendix(extra.slides[-1], n, 14)
    _save(extra, "GridPredict_ek_slaytlar.pptx")
