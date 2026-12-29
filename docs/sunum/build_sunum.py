"""Esma'nın Türkçe proje sunumu: neler denedim, kendi katkılarım, hatalarım, işe yaramayanlar.

    ~/ntl-local/pptenv/bin/python build_sunum.py   ->  NTL_Sunum_Esma.pptx
"""
import os

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "https://github.com/esmaesss/Name-That-LLM"
BLOB = REPO + "/blob/model-agents/"

INK = RGBColor(0x12, 0x2B, 0x33)      # koyu petrol: başlıklar, koyu slaytlar
TEAL = RGBColor(0x1F, 0x6F, 0x78)     # ana renk
MIST = RGBColor(0xE8, 0xF1, 0xF2)     # açık kart zemini
AMBER = RGBColor(0xE8, 0x9B, 0x2D)    # vurgu
RED = RGBColor(0xC0, 0x45, 0x3A)
GREEN = RGBColor(0x3B, 0x8A, 0x5A)
GREY = RGBColor(0x5F, 0x6B, 0x70)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD, BODY = "Cambria", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = color


def text(slide, x, y, w, h, runs, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None):
    """runs: str, or list of paragraphs; a paragraph is str or list of (text, opts) pieces."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    paras = [runs] if isinstance(runs, str) else runs
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(6)
        pieces = [(para, {})] if isinstance(para, str) else para
        for t, o in pieces:
            r = p.add_run()
            r.text = t
            r.font.name = o.get("font", font)
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.italic = o.get("italic", False)
            r.font.color.rgb = o.get("color", color)
            if "link" in o:
                r.hyperlink.address = o["link"]
    return tb


def card(slide, x, y, w, h, fill=MIST, line=None, name=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.08
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line:
        s.line.color.rgb = line
        s.line.width = Pt(1.25)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def badge(slide, x, y, label, fill=TEAL, d=0.62, size=18):
    """Motif: numbered / symbol circle."""
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    c.fill.solid()
    c.fill.fore_color.rgb = fill
    c.line.fill.background()
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size, r.font.bold, r.font.name = Pt(size), True, BODY
    r.font.color.rgb = WHITE
    return c


def title(slide, t, sub=None, dark=False):
    text(slide, 0.6, 0.38, 12.1, 0.8, t, size=34, bold=True, font=HEAD, color=WHITE if dark else INK, name="Title")
    if sub:
        text(slide, 0.6, 1.12, 12.1, 0.5, sub, size=16, color=RGBColor(0xC9, 0xDD, 0xE0) if dark else GREY)


def repo_line(slide, paths, y=6.85, dark=False):
    """GitHub references at the bottom of the slide, each a link."""
    if dark:   # links take the theme link colour, so give them a light pill to sit on
        card(slide, 0.5, y - 0.04, 12.3, 0.42, fill=MIST)
    pieces = [("GitHub:  ", {"bold": True, "size": 12, "color": TEAL})]
    for i, p in enumerate(paths):
        if i:
            pieces.append(("   ·   ", {"size": 12, "color": GREY}))
        url = p if p.startswith("http") else BLOB + p
        label = p.replace(REPO, "Name-That-LLM") if p.startswith("http") else p
        pieces.append((label, {"size": 12, "color": TEAL, "link": url}))
    text(slide, 0.6, y, 12.1, 0.4, [pieces], name="Repo links")


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


def table(slide, x, y, w, rows, widths, size=13, head_fill=INK, hl=None, right_last=True):
    nr, nc = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(0.4 * nr)).table
    for j, cw in enumerate(widths):
        gt.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = gt.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.04)
            c.fill.solid()
            c.fill.fore_color.rgb = head_fill if i == 0 else (RGBColor(0xFD, 0xF0, 0xDC) if hl and i in hl else
                                                               (WHITE if i % 2 else MIST))
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if (right_last and j == nc - 1 and i) else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name, r.font.size = BODY, Pt(size)
            r.font.bold = i == 0
            r.font.color.rgb = WHITE if i == 0 else INK
    return gt


# ---------------------------------------------------------------- 1. kapak
s = prs.slides.add_slide(BLANK)
bg(s, INK)
text(s, 0.8, 1.5, 11.5, 1.2, "Name That LLM", size=54, bold=True, font=HEAD, color=WHITE)
text(s, 0.8, 2.6, 11.5, 0.8, "18 dil modelinden hangisi yazdı? Denediklerim, katkılarım ve hatalarım", size=24,
     color=RGBColor(0xC9, 0xDD, 0xE0))
for i, (k, v) in enumerate([("Kaggle", "esmaal"), ("En iyi skor", "0.779"), ("Gönderim", "13")]):
    card(s, 0.8 + i * 3.0, 4.0, 2.7, 1.3, fill=TEAL)
    text(s, 0.95 + i * 3.0, 4.08, 2.4, 0.4, k, size=14, color=RGBColor(0xC9, 0xDD, 0xE0))
    text(s, 0.95 + i * 3.0, 4.45, 2.4, 0.7, v, size=30, bold=True, color=WHITE)
text(s, 0.8, 5.75, 11.5, 0.5, "Esma  ·  Kaggle “Name That LLM” yarışması  ·  Aralık 2026", size=16, color=WHITE)
repo_line(s, [REPO + "/tree/model-agents", "ROADMAP.md", "NTL-LOG.md"], y=6.5, dark=True)
notes(s, "Bu sunumda yarışma boyunca denediğim her şeyi kronolojik sırayla anlatıyorum: kendi fikirlerim, kendi eğittiğim "
         "modeller, yaptığım hatalar ve işe yarayacağını düşünüp yaramayan şeyler. Tüm kodlar GitHub'da.")

# ---------------------------------------------------------------- 2. yarışma
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Görev: bir metni hangi model yazdı?", "Kaggle kod yarışması · son gönderim 6 Ocak, bitiş 14 Ocak 2027")
stats = [("18", "aday model (Claude, Gemini, GPT, GLM, Kimi, Qwen)"), ("2.699", "eğitim metni, 150 farklı prompt"),
         ("~4.000", "test metni, eğitimde hiç görülmemiş promptlar"), ("BA", "ölçüt: dengeli doğruluk (her sınıf eşit sayılır)")]
for i, (big, small) in enumerate(stats):
    x = 0.6 + i * 3.08
    card(s, x, 1.9, 2.85, 2.6)
    text(s, x + 0.2, 2.05, 2.5, 1.0, big, size=44, bold=True, font=HEAD, color=TEAL)
    text(s, x + 0.2, 3.1, 2.5, 1.3, small, size=15)
card(s, 0.6, 4.8, 12.1, 1.75, fill=RGBColor(0xFD, 0xF0, 0xDC))
badge(s, 0.85, 5.18, "!", fill=AMBER)
text(s, 1.7, 4.95, 10.8, 1.5, [[("Zor kısım: ", {"bold": True}),
     ("aynı aileden kardeş modeller. Gemini 3.6 / 3.7 / 3.8 Flash neredeyse aynı biçimde yazıyor; GLM-5.3 ile "
      "GLM-5.3-Flash ve Claude Fable-5 sürekli karışıyor. Hataların yaklaşık 3/4'ü doğru aile içinde kalıyor.", {})]],
     size=16, anchor=MSO_ANCHOR.MIDDLE)
repo_line(s, ["README.md", "docs/model-agents.md"])
notes(s, "Test promptları eğitimde yok, bu yüzden her doğrulamayı prompt'a göre gruplayarak yaptım.")

# ---------------------------------------------------------------- 3. skor yolculuğu (native chart)
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Skor yolculuğum: 0.738 → 0.779", "Her nokta bir Kaggle gönderimi (public leaderboard)")
subs = [("NTL-02", .738), ("NTL-07", .737), ("NTL-08", .751), ("NTL-12", .527), ("NTL-15", .746), ("NTL-17", .756),
        ("NTL-19", .776), ("NTL-20", .779), ("NTL-22", .774)]
cd = CategoryChartData()
cd.categories = [a for a, _ in subs]
cd.add_series("Skorum", [b for _, b in subs])
cd.add_series("Bronz çizgisi (0.780)", [0.780] * len(subs))
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.6), Inches(1.7), Inches(8.2), Inches(5.0), cd)
ch = gf.chart
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.BOTTOM
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(12)
va = ch.value_axis
va.minimum_scale, va.maximum_scale = 0.50, 0.80
va.tick_labels.font.size = Pt(12)
va.major_gridlines.format.line.color.rgb = RGBColor(0xDD, 0xE3, 0xE5)
ch.category_axis.tick_labels.font.size = Pt(12)
s1, s2 = ch.plots[0].series
s1.format.line.color.rgb = TEAL
s1.format.line.width = Pt(2.5)
s1.marker.format.fill.solid()
s1.marker.format.fill.fore_color.rgb = TEAL
s1.data_labels.show_value = True
s1.data_labels.number_format, s1.data_labels.number_format_is_linked = "0.000", False
s1.data_labels.position = XL_LABEL_POSITION.ABOVE
s1.data_labels.font.size = Pt(11)
s2.format.line.color.rgb = AMBER
s2.format.line.dash_style = 4
s2.marker.style = None
from pptx.enum.chart import XL_MARKER_STYLE
s2.marker.style = XL_MARKER_STYLE.NONE
card(s, 9.1, 1.7, 3.6, 5.0)
text(s, 9.3, 1.85, 3.25, 4.8, [
    [("Büyük sıçramalar", {"bold": True, "color": TEAL})],
    "Doğrulanmış public notebook'ları erkenden göndermekten geldi (0.756 → 0.776 → 0.779).",
    [("Kendi eklemelerim", {"bold": True, "color": TEAL})],
    "Çevrimdışı +0.003 ile +0.006 arası kazanç; leaderboard gürültüsü ±0.01 olduğu için görünmedi.",
    [("Dip noktası", {"bold": True, "color": RED})],
    "NTL-12: kendi okuyucumu tek başına gönderdim (0.527), bilerek yapılmış bir teşhis denemesiydi.",
], size=14)
repo_line(s, ["ROADMAP.md", "NTL-LOG.md"])
notes(s, "NTL-16, NTL-21 ve NTL-23 skor almadı: 9 saatlik süre sınırına takıldılar (Kaggle diski yavaşladığında oluyor).")

# ---------------------------------------------------------------- 4. çalışma kurallarım
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Çalışma kurallarım", "Her fikri aynı dürüst sınavdan geçirdim")
rules = [("1", "Prompt'a göre gruplanmış 5 katlı CV", "Aynı prompt hem eğitimde hem testte olmasın. Rastgele bölme skoru şişiriyor."),
         ("2", "İç içe seçim + bootstrap güven aralığı", "Ağırlıklar iç katlarda seçildi; bir kazanç ancak %95 aralığı sıfırın üstündeyse sayıldı."),
         ("3", "Önce CPU'da ele, GPU'yu en iyi ikiye sakla", "Fikirleri yerelde ucuzca taradım; Kaggle GPU'su sadece kazananlar için."),
         ("4", "Public notebook'u sürümünü sabitleyip kopyala", "Skoru doğrulanmış tam sürümü çektim; eşitlikte erken gönderen kazanır.")]
for i, (n, h, d) in enumerate(rules):
    x, y = 0.6 + (i % 2) * 6.15, 1.85 + (i // 2) * 2.35
    card(s, x, y, 5.95, 2.1)
    badge(s, x + 0.25, y + 0.3, n)
    text(s, x + 1.05, y + 0.22, 4.7, 0.6, h, size=18, bold=True, color=TEAL)
    text(s, x + 1.05, y + 0.85, 4.7, 1.2, d, size=15)
repo_line(s, ["local/stack_eval.py", "local/arm_screen.py", "local/bench.py"])
notes(s, "Bu kurallar birkaç sahte kazancı yakaladı; en çarpıcısı +0.062 görünüp aslında sınıf önsellerinden gelen sonuç.")

# ---------------------------------------------------------------- 5. bölüm: kendi katkılarım
s = prs.slides.add_slide(BLANK)
bg(s, TEAL)
text(s, 0.8, 2.6, 11.5, 1.0, "Kendi fikirlerim ve kendi eğittiğim modeller", size=40, bold=True, font=HEAD, color=WHITE)
text(s, 0.8, 3.6, 11.5, 0.8, "Public notebook'ların üstüne kendi kanıtımı eklemeye çalıştığım her şey", size=20,
     color=RGBColor(0xD8, 0xEB, 0xEC))

# ---------------------------------------------------------------- 6. model ajanları
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Fikrim 1: model ajanlarından oluşan hibrit takım",
      "Her ajan farklı bir şeye bakar, bir yönlendirici hangisine güveneceğine karar verir")
flow = [("Metin", "test pasajı"), ("Ajanlar", "yazım, ritim, açılış, kelime (116 özellik)"),
        ("Yönlendirici", "aile ve kat bazında: ajanı kullan / kullanma"), ("Karar", "ana yığın + seçilen ajanlar")]
for i, (h, d) in enumerate(flow):
    x = 0.6 + i * 3.1
    card(s, x, 1.85, 2.7, 1.6, line=TEAL)
    text(s, x + 0.15, 1.95, 2.4, 0.5, h, size=18, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
    text(s, x + 0.15, 2.45, 2.4, 0.95, d, size=14, align=PP_ALIGN.CENTER)
    if i < 3:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.75), Inches(2.5), Inches(0.3), Inches(0.3))
        a.fill.solid(); a.fill.fore_color.rgb = AMBER; a.line.fill.background()
card(s, 0.6, 3.8, 5.95, 2.8, fill=MIST)
text(s, 0.85, 3.95, 5.5, 2.6, [[("Ne bekledim", {"bold": True, "color": TEAL, "size": 18})],
     "Her ajan farklı bilgi getirirse, karışan aile içinde doğru modeli ayırır.",
     "Yönlendirici sadece işe yarayan yerde ajanı açar, böylece zarar vermez."], size=15)
card(s, 6.75, 3.8, 5.95, 2.8, fill=RGBColor(0xFB, 0xE6, 0xE3))
text(s, 7.0, 3.95, 5.5, 2.6, [[("Ne oldu", {"bold": True, "color": RED, "size": 18})],
     "Yönlendirici 20 kararın 18'inde “kullanma” dedi.",
     "Kazanç 0.7098 → 0.7098, güven aralığı [−0.0015, +0.0015].",
     [("Ders: ", {"bold": True}), ("LLM okuyucuları bu stili zaten görüyor; ajanların yeni bilgisi yoktu.", {})]], size=15)
repo_line(s, ["Model agents.md", "docs/model-agents.md", "local/hybrid_features.py", "local/glm_expert.py"])
notes(s, "Bu mimari benim fikrimdi: farklı zamanlarda farklı kararlar veren, ajan gibi çalışan hibrit ML modelleri.")

# ---------------------------------------------------------------- 7. imza özellikleri
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Fikrim 2: her modelin “imzası”", "Açılış cümleleri, ton, ritim, noktalama: tek başına ne kadar bilgi taşıyor?")
cd = CategoryChartData()
views = [("TF-IDF (taban)", .473), ("İskelet", .378), ("Ritim (27 ölçü)", .270), ("SVD artığı", .205),
         ("Açılış/kapanış", .184), ("zlib sözlüğü", .162), ("Burrows Delta", .117)]
cd.categories = [a for a, _ in views][::-1]
cd.add_series("Dengeli doğruluk", [b for _, b in views][::-1])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.7), Inches(7.2), Inches(4.95), cd)
ch = gf.chart
ch.has_legend = False
ch.plots[0].series[0].format.fill.solid()
ch.plots[0].series[0].format.fill.fore_color.rgb = TEAL
ch.plots[0].has_data_labels = True
dl = ch.plots[0].data_labels
dl.number_format, dl.number_format_is_linked, dl.font.size = "0.000", False, Pt(12)
dl.position = XL_LABEL_POSITION.OUTSIDE_END
ch.value_axis.maximum_scale = 0.55
ch.value_axis.tick_labels.font.size = Pt(12)
ch.value_axis.major_gridlines.format.line.color.rgb = RGBColor(0xDD, 0xE3, 0xE5)
ch.category_axis.tick_labels.font.size = Pt(13)
ch.has_title = True
ch.chart_title.text_frame.text = "Her görünüm tek başına (şans = 0.056)"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
for i, (big, small, col) in enumerate([("+0.021", "TF-IDF'e ritim eklenince (CI +0.011…+0.031)", GREEN),
                                       ("+0.000", "güçlü LLM okuyucu yığınına eklenince", RED)]):
    y = 1.8 + i * 2.45
    card(s, 8.1, y, 4.6, 2.2)
    text(s, 8.3, y + 0.15, 4.2, 0.9, big, size=40, bold=True, font=HEAD, color=col)
    text(s, 8.3, y + 1.15, 4.2, 0.95, small, size=15)
repo_line(s, ["local/views_test.py", "local/opener_test.py", "local/rhythm_on_stack.py"])
notes(s, "İmza özellikleri basit modellere yardım etti ama büyük dil modeli okuyucular aynı bilgiyi zaten yakalıyor.")

# ---------------------------------------------------------------- 8. kendi eğittiğim okuyucular
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Kendi eğittiğim dil modeli okuyucuları", "LoRA ile ince ayar: önce public havuz, sonra train.csv (iki aşamalı)")
rows = [["Deney", "Model ve veri", "Tek başına BA", "Yığına eklenince"],
        ["NTL-09", "Qwen3-4B, filtrelenmiş vs rastgele havuz", "0.492 / 0.491", "fark yok"],
        ["NTL-10", "Qwen3-4B, 3.400 metin/sınıf", "0.555", "–"],
        ["NTL-11", "Qwen3-4B, 2. aşama (5 kat)", "0.563", "−0.009"],
        ["NTL-12", "NTL-11'i tek başına gönderdim", "LB 0.527", "teşhis"],
        ["NTL-13", "Qwen3-14B QLoRA, 2×T4, 9.9 saat", "0.579", "−0.007"],
        ["NTL-14", "Qwen3-14B, 2. aşama", "kota bitti", "–"]]
table(s, 0.6, 1.8, 8.1, rows, [1.2, 3.75, 1.6, 1.55], size=14, hl={4})
card(s, 9.0, 1.8, 3.7, 4.75)
text(s, 9.2, 1.95, 3.35, 4.5, [[("Neden işe yaramadı?", {"bold": True, "color": TEAL, "size": 18})],
     "Public okuyucular 14B–31B boyutunda ve haftalarca eğitilmiş.",
     "Benimkiler onlara çok benzer hatalar yaptı; yeni bilgi getirmedi.",
     [("Öğrendiğim: ", {"bold": True}), ("veri miktarı seçimden önemli (filtreleme = rastgele).", {})]], size=15)
repo_line(s, ["kernels/ntl-09-filtered-reader/filtered_reader.py", "kernels/ntl-13-q14-stage1/q14_stage1.py",
              "local/eval_ntl13.py"])
notes(s, "LB ≈ CV − 0.036 çıktı (0.563 → 0.527). 14B eğitimi haftalık GPU kotamın çoğunu harcadı.")

# ---------------------------------------------------------------- 9. Gemini ajanı + ücretsiz veri
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Gemini Flash uzmanı ve ücretsiz veri üretimi", "En çok karışan üçlüye (Gemini 3.6 / 3.7 / 3.8 Flash) özel çözüm")
for i, (h, lines, col) in enumerate([
        ("Flash uzmanı (NTL-04 → 08)", ["Sadece Flash üçlüsü için TF-IDF sınıflandırıcı.", "İç içe sınıf düzeltmesi: 3.7 recall 0.21 → 0.53.",
                                         "Yığında +0.003; LB 0.737 / 0.751."], AMBER),
        ("Google AI Studio ile veri", ["Ücretsiz API ile Gemini metinleri ürettim.", "3.7 istekleri 3.8'e yönleniyordu.",
                                        "Biçim farklı (uzun tire), günlük kota küçük."], RED),
        ("GLM olabilirlik ajanı", ["Açık GLM modelinde log-olabilirlik.", "En güçlü yeni kanıt: +0.042 [+0.033, +0.051].",
                                    "Ama public yığınlarda zaten vardı."], GREEN)]):
    x = 0.6 + i * 4.1
    card(s, x, 1.85, 3.85, 3.9)
    badge(s, x + 0.25, 2.05, str(i + 1), fill=col)
    text(s, x + 1.0, 2.05, 2.7, 0.8, h, size=17, bold=True, color=INK)
    text(s, x + 0.25, 3.0, 3.4, 3.4, lines, size=15)
repo_line(s, ["kernels/ntl-04-flash-specialist/flash_specialist.py", "gen/gen_gemini.py", "local/fidelity_check.py"])

# ---------------------------------------------------------------- 10. birleştirme katmanı
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "En büyük çevrimdışı kazancım: birleştirme katmanı", "7 paylaşılan okuyucunun çıktısını birleştiren lojistik regresyon")
card(s, 0.6, 1.85, 4.2, 4.7, fill=INK)
text(s, 0.85, 2.1, 3.8, 1.2, "+0.031", size=60, bold=True, font=HEAD, color=AMBER)
text(s, 0.85, 3.4, 3.8, 3.0, ["0.666 → 0.697", "Standartlaştır + güçlü düzenlileştirme (C = 0.01, 5 katın 5'inde seçildi)",
                              "Güven aralığı [+0.018, +0.044]"], size=16, color=WHITE)
rows = [["Birleştirici", "BA"], ["Eski varsayılan (C = 0.1)", "0.666"], ["Standart + C = 0.01", "0.697"],
        ["+ özel özellikler", "0.701"], ["XGBoost", "0.681"], ["Hiyerarşik (aile → model)", "0.676"],
        ["+ sınıf düzeltmesi", "0.694"]]
table(s, 5.1, 1.85, 7.6, rows, [5.8, 1.8], size=15, hl={2})
text(s, 5.1, 5.4, 7.6, 1.1, [[("Dürüst not: ", {"bold": True}),
     ("bu benim değerlendirme aracımdaki bir düzeltmeydi. Public notebook zaten ayarlı bir birleştirici kullandığı için "
      "leaderboard'a yeni bir kaldıraç olmadı.", {})]], size=14, color=GREY)
repo_line(s, ["local/stack_tuning.py", "local/hier_stack.py", "local/reader_on_tuned.py"])

# ---------------------------------------------------------------- 11. Colab deneyleri
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Colab A100 deneyleri", "Ağır işleri Google Colab'a taşıdım; Kaggle sadece gönderim için")
for i, (h, big, d, col) in enumerate([
        ("Beyaz kutu olabilirlik", "+0.004", "Qwen3 1.7B / 8B / 14B altında 20 token istatistiği. Farklı bölmelerde +0.007 / +0.005 / −0.000: kararsız.", AMBER),
        ("Çift uzmanları", "+0.006", "En çok karışan çiftler için iç içe sınıflandırıcılar. Aralık [−0.001, +0.012] sıfıra değiyor.", AMBER),
        ("Okuyucu karışımı", "+0.062?", "Bir tuzaktı: veri bankasında 18 değil 12 sınıf vardı. Adil karşılaştırmada kazanç sınıf önsellerinden geliyordu.", RED)]):
    x = 0.6 + i * 4.1
    card(s, x, 1.85, 3.85, 4.0)
    text(s, x + 0.25, 2.0, 3.4, 0.6, h, size=18, bold=True, color=TEAL)
    text(s, x + 0.25, 2.6, 3.4, 1.0, big, size=44, bold=True, font=HEAD, color=col)
    text(s, x + 0.25, 3.7, 3.4, 2.7, d, size=15)
repo_line(s, ["colab/ntl_whitebox_colab.ipynb", "local/wb_check.py", "local/pair_specialists.py", "local/bank_blend.py"])

# ---------------------------------------------------------------- 12. bölüm: hatalar
s = prs.slides.add_slide(BLANK)
bg(s, RED)
text(s, 0.8, 2.6, 11.5, 1.0, "Yaptığım hatalar ve işe yaramayanlar", size=40, bold=True, font=HEAD, color=WHITE)
text(s, 0.8, 3.6, 11.5, 0.8, "Her biri bir ders bıraktı", size=20, color=RGBColor(0xF6, 0xD9, 0xD5))

# ---------------------------------------------------------------- 13. hatalarım
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Hatalarım ve aldığım dersler")
mistakes = [("GPU kotasını bitirdim", "14B eğitimi 30 saatlik haftalık kotayı 21 Aralık'ta tüketti; NTL-18 gönderilemedi.",
             "Artık en az 10 saat yedekte tutuyorum."),
            ("İki küçük iyileştirmeyi birleştirdim", "İki ayrı 0.755 notebook değişikliği birlikte 0.746 verdi (NTL-15).",
             "Küçük kazançlar toplanmıyor; her seferinde tek değişiklik."),
            ("Dizüstünde ağır GPU işi", "Yerel GPU testi bilgisayarı 70 °C'de kapattı.", "Ağır işler Colab'da."),
            ("Süre sınırını hesaba katmadım", "NTL-16, NTL-21, NTL-23 9 saati aşıp skor almadı.", "Daha hızlı notebook sürümünü kullanıyorum."),
            ("Sahte kazanca az kalsın inandım", "+0.062 görünen karışım 12 sınıflı veriden geliyordu.", "Her zaman 18 sınıfta adil test.")]
for i, (h, what, lesson) in enumerate(mistakes):
    y = 1.35 + i * 1.08
    badge(s, 0.6, y + 0.15, "✗", fill=RED, d=0.6, size=20)
    text(s, 1.4, y, 3.6, 1.0, h, size=16, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 5.0, y, 4.4, 1.0, what, size=14, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 9.5, y, 3.25, 1.0, [[("→ ", {"bold": True, "color": GREEN}), (lesson, {"color": GREEN})]], size=14,
         anchor=MSO_ANCHOR.MIDDLE)
repo_line(s, ["NTL-LOG.md", "kernels/ntl-15-combo-755/kernel-metadata.json"])

# ---------------------------------------------------------------- 14. işe yarar sanıp yaramayanlar
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "İşe yarayacağını düşündüm, yaramadı")
rows = [["Fikir", "Neden umutluydum", "Sonuç"],
        ["Havuz verisini kaliteye göre filtrelemek", "Temiz veri daha iyi öğretir", "= rastgele seçim"],
        ["Ücretsiz Gemini API verisi", "Yarışmaya özel taze metin", "biçim farkı, küçük kota"],
        ["Kendi 4B / 14B okuyucularım", "Yığına yeni bir göz", "−0.009 / −0.007"],
        ["İmza ve stil özellikleri", "Her modelin alışkanlıkları var", "yığında +0.000"],
        ["Ajan takımı + yönlendirici", "Doğru yerde doğru uzman", "18/20 “kullanma”"],
        ["XGBoost / hiyerarşik birleştirici", "Daha esnek karar", "düz modelden kötü"],
        ["Üretken Naive Bayes", "Farklı türde bir model", "kazanç yok"],
        ["Okuyucu payını 0.6'ya düşürmek (NTL-22)", "Destek modellerine daha çok söz", "0.779 → 0.774"]]
table(s, 0.6, 1.4, 12.1, rows, [4.6, 4.3, 3.2], size=15, right_last=False)
repo_line(s, ["local/filter_test.py", "local/generative_nb.py", "local/tree_test.py", "ROADMAP.md"])

# ---------------------------------------------------------------- 15. işe yarayanlar
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "İşe yarayanlar")
good = [("Dürüst doğrulama", "Prompt gruplu CV ve bootstrap aralıkları birkaç sahte kazancı yakaladı."),
        ("Aynı prompt'un cevaplarını birlikte okumak", "Okuyucular 6 cevabı karşılaştırınca 0.756 → 0.779."),
        ("Doğrulanmış public notebook'u erken göndermek", "Sürümü sabitle, değiştirmeden kopyala, eşitlikte erken olan kazanır."),
        ("Hesap disiplini", "CPU'da ele, Colab'da ağır iş, Kaggle sadece gönderim.")]
for i, (h, d) in enumerate(good):
    x, y = 0.6 + (i % 2) * 6.15, 1.5 + (i // 2) * 2.55
    card(s, x, y, 5.95, 2.3)
    badge(s, x + 0.25, y + 0.3, "✓", fill=GREEN)
    text(s, x + 1.05, y + 0.22, 4.7, 0.9, h, size=18, bold=True, color=TEAL)
    text(s, x + 1.05, y + 1.1, 4.7, 1.1, d, size=15)
repo_line(s, ["kernels/ntl-19-public-776/kernel-metadata.json", "ROADMAP.md"])

# ---------------------------------------------------------------- 16. sonraki adımlar
s = prs.slides.add_slide(BLANK)
bg(s, INK)
title(s, "Şu an ve sonraki adımlar", "Hedef: 0.781 ve üstü = gümüş madalya (~227. sıra)", dark=True)
steps = [("Şimdi", "NTL-24: hızlı public 0.780 · NTL-25: hızlı sürüm + okuyucu payı 0.8 (kendi deneyim)"),
         ("Sonra", "Payı 0.8–0.9 yönünde sürdür; sonra gruplama gücünü (group_sim 0.70) dene"),
         ("Final", "İki seçim: biri güvenli (doğrulanmış en iyi), biri en güçlü kendi eklemem")]
for i, (h, d) in enumerate(steps):
    y = 1.95 + i * 1.5
    badge(s, 0.8, y + 0.1, str(i + 1), fill=AMBER, d=0.75, size=22)
    text(s, 1.8, y, 2.2, 0.9, h, size=22, bold=True, color=AMBER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 4.0, y, 8.6, 0.95, d, size=17, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
repo_line(s, [REPO + "/tree/model-agents", "ROADMAP.md", "NTL-LOG.md"], y=6.6, dark=True)

prs.save(os.path.join(HERE, "NTL_Sunum_Esma.pptx"))
print("saved", len(prs.slides), "slides")
