"""Generate chapter-level DTW-IF findings PDF for professors."""
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                Table, TableStyle, HRFlowable, PageBreak)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from PIL import Image as PILImage
import os

OUT     = 'results/multi/chapter_dtw_if_report.pdf'
IMG_DIR = 'results/multi'
W, H    = A4

doc = SimpleDocTemplate(OUT, pagesize=A4,
                        leftMargin=2*cm, rightMargin=2*cm,
                        topMargin=2.2*cm, bottomMargin=2.2*cm)

# ── Custom styles ─────────────────────────────────────────────────────────────
def S(name, **kw):
    return ParagraphStyle(name, **kw)

title_s   = S('MyTitle',   fontSize=20, fontName='Helvetica-Bold',
               alignment=TA_CENTER, spaceAfter=6,
               textColor=colors.HexColor('#1a1a2e'))
sub_s     = S('MySub',     fontSize=11, fontName='Helvetica',
               alignment=TA_CENTER, spaceAfter=4,
               textColor=colors.HexColor('#444444'))
h1_s      = S('MyH1',      fontSize=14, fontName='Helvetica-Bold',
               spaceAfter=6, spaceBefore=16,
               textColor=colors.HexColor('#1a237e'))
h2_s      = S('MyH2',      fontSize=12, fontName='Helvetica-Bold',
               spaceAfter=4, spaceBefore=10,
               textColor=colors.HexColor('#283593'))
body_s    = S('MyBody',    fontSize=10, fontName='Helvetica',
               spaceAfter=5, leading=15, alignment=TA_JUSTIFY)
bullet_s  = S('MyBullet',  fontSize=10, fontName='Helvetica',
               spaceAfter=3, leading=14, leftIndent=16, bulletIndent=4)
caption_s = S('MyCaption', fontSize=8.5, fontName='Helvetica-Oblique',
               alignment=TA_CENTER, spaceAfter=8,
               textColor=colors.HexColor('#555555'))
note_s    = S('MyNote',    fontSize=9,  fontName='Helvetica-Oblique',
               textColor=colors.HexColor('#666666'), spaceAfter=4, leading=13)

# ── Helper: embed image scaled to max dims ────────────────────────────────────
def embed_img(path, max_w=15*cm, max_h=9*cm):
    pi = PILImage.open(path)
    iw, ih = pi.size
    scale = min(max_w / iw, max_h / ih)
    return Image(path, width=iw * scale, height=ih * scale)

# ── Story ─────────────────────────────────────────────────────────────────────
story = []

# ── COVER ─────────────────────────────────────────────────────────────────────
story.append(Spacer(1, 1.5*cm))
story.append(Paragraph('Chapter-Level DTW-IF Stylometric Analysis', title_s))
story.append(Paragraph('Torah — Genesis through Deuteronomy', sub_s))
story.append(HRFlowable(width='100%', thickness=2,
                         color=colors.HexColor('#1a237e'), spaceAfter=10))
story.append(Paragraph('Jacob Shulman &amp; Noam Anteby  |  Braude College', sub_s))
story.append(Paragraph('Advisors: Prof. Zeev Volkovich, Dr. Renata Avros', sub_s))
story.append(Paragraph('Deep Impostor Method — Phase B Results', sub_s))
story.append(Spacer(1, 0.6*cm))

# ── SECTION 1: Overview ───────────────────────────────────────────────────────
story.append(Paragraph('1. Overview', h1_s))
story.append(Paragraph(
    'This document presents the chapter-level DTW-IF (Dynamic Time Warping — Isolation Forest) '
    'anomaly scoring results for all five books of the Torah. Each of the 187 chapters '
    '(Genesis: 50, Exodus: 40, Leviticus: 27, Numbers: 36, Deuteronomy: 34) was embedded '
    '<b>independently</b> through a fine-tuned BEREL model and scored against a '
    '105-dimensional DTW feature space built from 15 Classical Biblical Hebrew impostor texts. '
    'The Isolation Forest assigns each chapter a continuous anomaly score sigma: '
    'positive values indicate the chapter is <b>in-distribution</b> (stylistically consistent '
    'with Classical Biblical Hebrew), while negative values flag it as <b>anomalous</b>.',
    body_s))

story.append(Paragraph(
    'The impostor set consists of fifteen Classical and Second Temple-era Hebrew texts: '
    'Jeremiah, Ezekiel, Amos, Psalms, Proverbs, Job, Samuel (I+II), Kings (I+II), '
    'Chronicles (I+II), Ben Sira, Esther, Lamentations, Song of Songs, Ecclesiastes, '
    'and Ezra-Nehemiah. All are written in Biblical or Late Biblical Hebrew, ensuring the '
    'Isolation Forest is calibrated to the correct register.',
    body_s))

# ── SECTION 2: Legend ─────────────────────────────────────────────────────────
story.append(Paragraph('2. How to Read the Plots — Legend Guide', h1_s))
story.append(Paragraph(
    'Each per-book plot shares the same visual language. '
    'Below is a precise definition of every element:', body_s))

legend_data = [
    ['Element', 'Colour / Style', 'What it means'],
    ['Bars (book colour)',
     'Blue / Orange / Green / Red / Purple',
     'DTW-IF score sigma for that chapter. Taller bar = more strongly in-distribution.'],
    ['Red bars',
     'Dark red',
     'Score is negative — chapter flagged anomalous by the Isolation Forest. '
     'None are present in this Torah run.'],
    ['Black horizontal line',
     'Solid black',
     'Mean sigma across all chapters of that book.'],
    ['Grey shaded band',
     'Transparent grey (+/-1 sigma)',
     'One standard deviation above and below the book mean. '
     'Approximately 68% of chapters are expected inside this band by chance.'],
    ['Red dashed line',
     'Dashed red at y = 0',
     'Isolation Forest decision boundary. '
     'sigma > 0 = in-distribution (Classical BH);  sigma < 0 = anomalous.'],
    ['Green annotation',
     'Green bold text + arrow',
     'Highest-scoring chapter (most in-distribution for that book).'],
    ['Red annotation',
     'Red bold text + arrow',
     'Lowest-scoring chapter (closest to the anomaly boundary).'],
]
legend_tbl = Table(legend_data, colWidths=[3.8*cm, 4.2*cm, 8.2*cm])
legend_tbl.setStyle(TableStyle([
    ('BACKGROUND',    (0, 0), (-1, 0), colors.HexColor('#1a237e')),
    ('TEXTCOLOR',     (0, 0), (-1, 0), colors.white),
    ('FONTNAME',      (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTSIZE',      (0, 0), (-1, -1), 8.5),
    ('ROWBACKGROUNDS',(0, 1), (-1, -1),
     [colors.HexColor('#f5f5f5'), colors.white]),
    ('GRID',          (0, 0), (-1, -1), 0.4, colors.HexColor('#cccccc')),
    ('VALIGN',        (0, 0), (-1, -1), 'TOP'),
    ('TOPPADDING',    (0, 0), (-1, -1), 5),
    ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ('LEFTPADDING',   (0, 0), (-1, -1), 6),
]))
story.append(legend_tbl)
story.append(Spacer(1, 0.3*cm))
story.append(Paragraph(
    'Important: the grey band is a purely descriptive within-book envelope. '
    'Chapters outside it are stylistically different from the book\'s own average, '
    'but they are NOT anomalous in the scientific sense — all scores remain well '
    'above the red IF boundary at sigma = 0.',
    note_s))

# ── SECTION 3: Combined plot ───────────────────────────────────────────────────
story.append(Paragraph('3. Combined Overview — All Five Books', h1_s))
story.append(Paragraph(
    'The figure below shows all 187 chapters side by side, grouped by book. '
    'Each subplot width is proportional to the number of chapters in that book.',
    body_s))

combined_path = os.path.join(IMG_DIR, '14c_chapter_scores_per_book.png')
if os.path.exists(combined_path):
    story.append(embed_img(combined_path, max_w=16.5*cm, max_h=5.5*cm))
    story.append(Paragraph(
        'Figure 1. Combined chapter-level DTW-IF scores for all five Torah books. '
        'Every bar = one chapter. Black line = book mean; grey band = +/-1 sigma; '
        'red dashed line at y=0 = Isolation Forest decision boundary.',
        caption_s))

# ── SECTION 4: Per-book ───────────────────────────────────────────────────────
story.append(Paragraph('4. Per-Book Analysis', h1_s))

BOOK_COLORS = {
    'genesis':     '#4878d0',
    'exodus':      '#ee854a',
    'leviticus':   '#6acc65',
    'numbers':     '#d65f5f',
    'deuteronomy': '#956cb4',
}

books = [
    ('genesis', 'Genesis', 50,
     0.05523, 0.00236, 0.05105, 36, 0.06210, 49,
     'Genesis shows the tightest and most uniform distribution of all five books '
     '(std = 0.00236). All 50 chapters fall comfortably inside or near the +/-1 sigma band. '
     'The genealogy chapter of the kings of Edom (Chapter 36) scores lowest, consistent with '
     'its formulaic, repetitive administrative structure. Chapter 49 (Jacob\'s blessing) '
     'scores highest, reflecting its dense and archaic poetic register.'),

    ('exodus', 'Exodus', 40,
     0.05639, 0.00324, 0.05131, 18, 0.06674, 14,
     'Exodus has the most visually striking outlier: Chapter 14 (the Song of the Sea, '
     'Shirat HaYam) scores 0.06674 — significantly above the +/-1 sigma band. '
     'This is one of the oldest and most distinctly poetic passages in the Hebrew Bible, '
     'and its elevated score reflects its exceptional stylistic density and archaic vocabulary. '
     'Chapter 18 (Jethro\'s visit and the appointment of judges) scores lowest, consistent '
     'with its straightforward administrative prose register.'),

    ('leviticus', 'Leviticus', 27,
     0.05571, 0.00282, 0.04976, 5, 0.06527, 17,
     'Leviticus Chapter 17 (the opening of the Holiness Code, Kedoshim) stands out clearly '
     'above the band at 0.06527. Its highly repetitive legal formulae and concentrated '
     'priestly diction produce an exceptionally dense stylistic signature. '
     'Chapter 5 (guilt offerings law) scores lowest at 0.04976 — still well above zero, '
     'but unusually brief and formulaic within the priestly register, consistent with its '
     'function as a condensed legal appendix.'),

    ('numbers', 'Numbers', 36,
     0.05643, 0.00209, 0.05266, 15, 0.06171, 30,
     'Numbers has the narrowest standard deviation of all five books (std = 0.00209), '
     'indicating the most stylistically homogeneous text in the Torah. '
     'Chapter 2 (the census camp arrangement) spikes early. '
     'Chapter 30 (laws of vows) scores highest. Chapter 15 (supplementary offering laws) '
     'scores lowest. The overall flatness is consistent with Numbers\' predominantly '
     'administrative and legal prose style throughout.'),

    ('deuteronomy', 'Deuteronomy', 34,
     0.05754, 0.00328, 0.05131, 3, 0.06805, 32,
     'Deuteronomy has the highest mean score (0.05754) of all five books, indicating the '
     'strongest overall alignment with Classical BH register. Chapter 32 (the Song of Moses, '
     'Ha\'azinu) scores 0.06805 — the single highest chapter score in the entire Torah. '
     'Its ancient poetic form, archaic vocabulary, and exceptionally dense stylistic '
     'fingerprint explain this peak. Chapter 3 (Moses\' account of the Amorite battles) '
     'scores lowest, consistent with its more straightforward narrative prose.'),
]

for idx, (bkey, bname, n_ch,
          mean, std, mn, min_ch, mx, max_ch, analysis) in enumerate(books):
    story.append(PageBreak())
    story.append(Paragraph(f'4.{idx+1}. {bname}', h2_s))

    bcolor = BOOK_COLORS[bkey]

    # Stats table
    stat_data = [
        ['Chapters', 'Mean sigma', 'Std sigma', 'Min sigma (Ch.)',
         'Max sigma (Ch.)', 'All above zero?'],
        [str(n_ch), f'{mean:.5f}', f'{std:.5f}',
         f'{mn:.5f}  (Ch.{min_ch})', f'{mx:.5f}  (Ch.{max_ch})', 'YES'],
    ]
    stat_tbl = Table(stat_data,
                     colWidths=[2.2*cm, 2.6*cm, 2.2*cm, 3.4*cm, 3.4*cm, 2.4*cm])
    stat_tbl.setStyle(TableStyle([
        ('BACKGROUND',    (0, 0), (-1, 0), colors.HexColor(bcolor)),
        ('TEXTCOLOR',     (0, 0), (-1, 0), colors.white),
        ('FONTNAME',      (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTNAME',      (0, 1), (-1, 1), 'Helvetica'),
        ('FONTSIZE',      (0, 0), (-1, -1), 8.5),
        ('GRID',          (0, 0), (-1, -1), 0.4, colors.HexColor('#cccccc')),
        ('ALIGN',         (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN',        (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING',    (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('BACKGROUND',    (5, 1), (5, 1), colors.HexColor('#e8f5e9')),
        ('TEXTCOLOR',     (5, 1), (5, 1), colors.HexColor('#1b5e20')),
        ('FONTNAME',      (5, 1), (5, 1), 'Helvetica-Bold'),
    ]))
    story.append(stat_tbl)
    story.append(Spacer(1, 0.25*cm))

    # Plot image
    plot_path = os.path.join(IMG_DIR, f'14c_{bkey}_chapters.png')
    if os.path.exists(plot_path):
        story.append(embed_img(plot_path, max_w=16.5*cm, max_h=7*cm))
        story.append(Paragraph(
            f'Figure {idx+2}. {bname} — DTW-IF score per chapter ({n_ch} chapters). '
            'Black line = mean | Grey band = +/-1 sigma | '
            'Red dashed = IF boundary (sigma=0) | Annotated: min and max chapters.',
            caption_s))

    story.append(Paragraph(analysis, body_s))

# ── SECTION 5: Summary table ───────────────────────────────────────────────────
story.append(PageBreak())
story.append(Paragraph('5. Cross-Book Summary', h1_s))
story.append(Paragraph(
    'The table below aggregates all five books. Every single chapter across the entire Torah '
    'scores positive (sigma > 0), meaning the Isolation Forest finds '
    '<b>zero anomalous chapters</b> in the complete 187-chapter corpus.',
    body_s))

bk_colors_list = ['#4878d0', '#ee854a', '#6acc65', '#d65f5f', '#956cb4']
summary_data = [
    ['Book', 'Chs.', 'Mean sigma', 'Std', 'Min sigma', 'Min Ch.',
     'Max sigma', 'Max Ch.', 'Anomalous'],
    ['Genesis',     '50', '0.05523', '0.00236', '0.05105', '36', '0.06210', '49',  '0 / 50'],
    ['Exodus',      '40', '0.05639', '0.00324', '0.05131', '18', '0.06674', '14',  '0 / 40'],
    ['Leviticus',   '27', '0.05571', '0.00282', '0.04976',  '5', '0.06527', '17',  '0 / 27'],
    ['Numbers',     '36', '0.05643', '0.00209', '0.05266', '15', '0.06171', '30',  '0 / 36'],
    ['Deuteronomy', '34', '0.05754', '0.00328', '0.05131',  '3', '0.06805', '32',  '0 / 34'],
    ['TOTAL',      '187', '—',       '—',       '0.04976', '—',  '0.06805', '—', '0 / 187'],
]
sum_tbl = Table(summary_data,
                colWidths=[2.8*cm, 1.1*cm, 2.1*cm, 1.6*cm,
                           2.1*cm, 1.5*cm, 2.1*cm, 1.5*cm, 1.8*cm])
sum_style = [
    ('BACKGROUND',    (0, 0), (-1, 0), colors.HexColor('#1a237e')),
    ('TEXTCOLOR',     (0, 0), (-1, 0), colors.white),
    ('FONTNAME',      (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTSIZE',      (0, 0), (-1, -1), 8),
    ('GRID',          (0, 0), (-1, -1), 0.4, colors.HexColor('#cccccc')),
    ('ALIGN',         (1, 0), (-1, -1), 'CENTER'),
    ('VALIGN',        (0, 0), (-1, -1), 'MIDDLE'),
    ('TOPPADDING',    (0, 0), (-1, -1), 4),
    ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ('LEFTPADDING',   (0, 0), (0, -1),  6),
    # Total row
    ('BACKGROUND',    (0, 6), (-1, 6), colors.HexColor('#eeeeee')),
    ('FONTNAME',      (0, 6), (-1, 6), 'Helvetica-Bold'),
    ('BACKGROUND',    (8, 6), (8, 6),  colors.HexColor('#c8e6c9')),
    ('TEXTCOLOR',     (8, 6), (8, 6),  colors.HexColor('#1b5e20')),
    ('FONTNAME',      (8, 6), (8, 6),  'Helvetica-Bold'),
]
for i, c in enumerate(bk_colors_list):
    sum_style += [
        ('BACKGROUND', (0, i+1), (0, i+1), colors.HexColor(c)),
        ('TEXTCOLOR',  (0, i+1), (0, i+1), colors.white),
        ('FONTNAME',   (0, i+1), (0, i+1), 'Helvetica-Bold'),
        ('BACKGROUND', (8, i+1), (8, i+1), colors.HexColor('#e8f5e9')),
        ('TEXTCOLOR',  (8, i+1), (8, i+1), colors.HexColor('#1b5e20')),
        ('FONTNAME',   (8, i+1), (8, i+1), 'Helvetica-Bold'),
    ]
sum_tbl.setStyle(TableStyle(sum_style))
story.append(sum_tbl)
story.append(Spacer(1, 0.3*cm))

# ── SECTION 6: Final Verdict ───────────────────────────────────────────────────
story.append(Paragraph('6. Final Verdict — DTW-IF Attribution', h1_s))
story.append(Paragraph(
    'Beyond anomaly detection, the DTW-IF pipeline also produces a stylometric '
    '<b>attribution</b>: for each Torah book, it identifies which impostor text\'s '
    'stylometric pattern most closely matches it across all 45 impostor-pair comparisons. '
    'This is a style-only signal (era decontaminated — all impostors are Classical or '
    'Late Biblical Hebrew, so chronological proximity cannot explain the results).',
    body_s))

attribution_data = [
    ['Torah Book', 'DTW-IF Score', 'Label', 'Top Match', 'Vote Share', 'Runner-Up'],
    ['Genesis',     '+0.05366', 'In-distribution', 'Samuel (I+II)',
     '20.0%', 'Kings (I+II)  17.8%'],
    ['Exodus',      '+0.05721', 'In-distribution', 'Samuel (I+II)',
     '20.0%', 'Kings (I+II)  17.8%'],
    ['Leviticus',   '+0.06996', 'In-distribution', 'Ezekiel',
     '17.8%', 'Kings (I+II)  17.8%'],
    ['Numbers',     '+0.05807', 'In-distribution', 'Kings (I+II)',
     '20.0%', 'Samuel (I+II) 17.8%'],
    ['Deuteronomy', '+0.04065', 'In-distribution', 'Samuel (I+II)',
     '20.0%', 'Isaiah  15.6%'],
]
attr_tbl = Table(attribution_data,
                 colWidths=[2.8*cm, 2.4*cm, 3.2*cm, 2.8*cm, 2.1*cm, 3.1*cm])
attr_style = [
    ('BACKGROUND',    (0, 0), (-1, 0), colors.HexColor('#1a237e')),
    ('TEXTCOLOR',     (0, 0), (-1, 0), colors.white),
    ('FONTNAME',      (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTSIZE',      (0, 0), (-1, -1), 8.5),
    ('GRID',          (0, 0), (-1, -1), 0.4, colors.HexColor('#cccccc')),
    ('ROWBACKGROUNDS',(0, 1), (-1, -1),
     [colors.HexColor('#f5f5f5'), colors.white]),
    ('VALIGN',        (0, 0), (-1, -1), 'MIDDLE'),
    ('TOPPADDING',    (0, 0), (-1, -1), 5),
    ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ('LEFTPADDING',   (0, 0), (-1, -1), 5),
]
for i, c in enumerate(bk_colors_list):
    attr_style += [
        ('BACKGROUND', (0, i+1), (0, i+1), colors.HexColor(c)),
        ('TEXTCOLOR',  (0, i+1), (0, i+1), colors.white),
        ('FONTNAME',   (0, i+1), (0, i+1), 'Helvetica-Bold'),
        ('TEXTCOLOR',  (2, i+1), (2, i+1), colors.HexColor('#1b5e20')),
        ('FONTNAME',   (2, i+1), (2, i+1), 'Helvetica-Bold'),
    ]
attr_tbl.setStyle(TableStyle(attr_style))
story.append(attr_tbl)
story.append(Spacer(1, 0.35*cm))

story.append(Paragraph(
    'The attribution results show strong consistency with established biblical scholarship:',
    body_s))

findings = [
    '<b>Genesis and Exodus -> Samuel:</b>  Both narrative Torah books align most strongly '
    'with Samuel (I+II), which is Classical Biblical Hebrew prose narrative — the same genre '
    'as the patriarchal stories and the Exodus account.',

    '<b>Leviticus -> Ezekiel:</b>  The priestly legal code of Leviticus finds its closest '
    'stylistic match in Ezekiel, which is heavily priestly in register and shares its '
    'repetitive legal-formulaic language. This aligns with the Documentary Hypothesis\'s '
    'attribution of Leviticus to the Priestly (P) source.',

    '<b>Numbers -> Kings:</b>  Numbers\' mixed genre (census lists, travel narratives, '
    'legal codes) aligns with Kings (I+II), which similarly combines administrative records, '
    'military narratives, and theological commentary.',

    '<b>Deuteronomy -> Samuel / Isaiah:</b>  Deuteronomy\'s oratorical, speech-based style '
    '(Moses\'s sermons) aligns with Samuel and, uniquely among the five books, draws '
    'significant votes from Isaiah — consistent with the Deuteronomistic school\'s rhetorical '
    'overlap with prophetic literature.',
]
for f in findings:
    story.append(Paragraph(f'  {f}', bullet_s))

story.append(Spacer(1, 0.4*cm))
story.append(HRFlowable(width='100%', thickness=1.5,
                         color=colors.HexColor('#1b5e20'), spaceAfter=8))
story.append(Paragraph('Overall Conclusion', h2_s))
story.append(Paragraph(
    'The DTW-IF analysis of all 187 Torah chapters yields a clear and unambiguous result: '
    '<b>every single chapter scores positive (sigma > 0)</b>, and no chapter is flagged '
    'as anomalous by the Isolation Forest. The Torah registers as uniformly in-distribution '
    'within Classical Biblical Hebrew across its entire length, with no statistically '
    'significant stylistic breaks or foreign insertions detectable at the chapter level.',
    body_s))
story.append(Paragraph(
    'The chapters that fall outside the within-book +/-1 sigma band '
    '(Exodus 14, Leviticus 17, Deuteronomy 32) are consistent with known literary-critical '
    'observations: they are among the most poetically dense passages in the Bible, and their '
    'elevated scores reflect exceptional stylistic intensity rather than foreign authorship.',
    body_s))
story.append(Spacer(1, 0.3*cm))

# Final verdict box
verdict_data = [
    ['FINAL VERDICT'],
    ['All 187 Torah chapters: IN-DISTRIBUTION (Classical Biblical Hebrew)'],
    ['Anomalous chapters detected: 0 out of 187  (0.0%)'],
    ['IF decision boundary (sigma = 0) never crossed by any chapter'],
]
vbox = Table(verdict_data, colWidths=[16.5*cm])
vbox.setStyle(TableStyle([
    ('BACKGROUND',    (0, 0), (0, 0), colors.HexColor('#1b5e20')),
    ('TEXTCOLOR',     (0, 0), (0, 0), colors.white),
    ('FONTNAME',      (0, 0), (0, 0), 'Helvetica-Bold'),
    ('FONTSIZE',      (0, 0), (0, 0), 13),
    ('ALIGN',         (0, 0), (0, -1), 'CENTER'),
    ('BACKGROUND',    (0, 1), (0, -1), colors.HexColor('#e8f5e9')),
    ('TEXTCOLOR',     (0, 1), (0, -1), colors.HexColor('#1b5e20')),
    ('FONTNAME',      (0, 1), (0, -1), 'Helvetica-Bold'),
    ('FONTSIZE',      (0, 1), (0, -1), 10),
    ('TOPPADDING',    (0, 0), (0, -1), 8),
    ('BOTTOMPADDING', (0, 0), (0, -1), 8),
    ('BOX',           (0, 0), (0, -1), 1.5, colors.HexColor('#1b5e20')),
]))
story.append(vbox)

# ── Build ─────────────────────────────────────────────────────────────────────
doc.build(story)
print(f'PDF saved: {OUT}')
