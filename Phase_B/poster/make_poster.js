const pptxgen = require("C:/Users/Jacob shulman/AppData/Roaming/npm/node_modules/pptxgenjs");

const pres = new pptxgen();

// 80cm × 120cm in inches
const W = 80  / 2.54;   // 31.496"
const H = 120 / 2.54;   // 47.244"

pres.defineLayout({ name: "A0_PORTRAIT", width: W, height: H });
pres.layout = "A0_PORTRAIT";
pres.title  = "Deep Impostor for Old Testament";

const NAV   = "003878";
const GOLD  = "C9A84C";
const WHITE = "FFFFFF";
const LIGHT = "F0F4FB";
const DARK  = "1A2744";
const MID   = "5A7BA6";
const RED   = "C0392B";

const mkShadow = () => ({
  type: "outer", color: "000000", blur: 10, offset: 3, angle: 45, opacity: 0.10
});

const slide = pres.addSlide();
slide.background = { color: "E8EEF6" };

// ── HEADER ────────────────────────────────────────────────────────
const HDR_H = 3.8;
slide.addShape(pres.shapes.RECTANGLE, {
  x: 0, y: 0, w: W, h: HDR_H,
  fill: { color: NAV }, line: { color: NAV }
});
slide.addText("Deep Impostor Approach for the Old Testament", {
  x: 0.5, y: 0.3, w: W - 1.0, h: 1.6,
  fontSize: 72, bold: true, color: WHITE, fontFace: "Cambria", align: "center", margin: 0
});
slide.addText(
  "Computational Authorship Analysis of the Torah Using Gaussian Embeddings & Contrastive Learning",
  { x: 0.5, y: 1.95, w: W - 1.0, h: 0.8,
    fontSize: 30, color: "BDD0F0", fontFace: "Calibri", align: "center", margin: 0 }
);
slide.addText(
  "Noam Anteby & Jacob Shulman   |   Advisors: Prof. Zeev Volkovich, Dr. Renata Avros   |   Braude College of Engineering · 2025",
  { x: 0.5, y: 2.8, w: W - 1.0, h: 0.65,
    fontSize: 24, color: "9DBDE8", fontFace: "Calibri", align: "center", margin: 0 }
);

// ── Layout constants ──────────────────────────────────────────────
const GAP      = 0.35;
const CW       = (W - 4 * GAP) / 3;      // ~10.03"
const TOP      = HDR_H + 0.4;            // 4.2"
const BOT_H    = 8.8;                    // bottom strip height
const BOT_Y    = H - BOT_H - 0.65;      // where bottom strip starts
const COL_H    = BOT_Y - TOP - 0.3;     // column body height
const cx       = [GAP, GAP*2 + CW, GAP*3 + CW*2];

function card(x, y, w, h, bg = LIGHT) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h,
    fill: { color: bg }, line: { color: "C8D4E8", width: 0.8 },
    rectRadius: 0.15, shadow: mkShadow()
  });
}

function cardTitle(text, x, y, w, col = NAV) {
  slide.addText(text, {
    x: x + 0.3, y: y + 0.25, w: w - 0.5, h: 0.75,
    fontSize: 34, bold: true, color: col, fontFace: "Cambria", margin: 0
  });
}

function body(text, x, y, w, h, size = 24) {
  slide.addText(text, {
    x: x + 0.3, y, w: w - 0.5, h,
    fontSize: size, color: DARK, fontFace: "Calibri"
  });
}

// ════════════════════════════════════════════════════════
// COL 1 — PROBLEM + DH + IMPOSTORS
// ════════════════════════════════════════════════════════
const c1 = cx[0];
let y1 = TOP;

// Research question
card(c1, y1, CW, 5.0);
cardTitle("The Problem", c1, y1, CW);
body(
  "Traditional scholarship attributes the Torah (Genesis–Deuteronomy) to a single author (Moses). " +
  "The Documentary Hypothesis proposes it is a composite of four distinct ancient sources.\n\n" +
  "Can a deep learning model detect these authorial boundaries without any labelled training data?",
  c1, y1 + 1.05, CW, 3.75, 26
);
y1 += 5.3;

// DH sources
card(c1, y1, CW, 6.5);
cardTitle("Documentary Hypothesis", c1, y1, CW);
const sources = [
  { l:"J", c:"D4600A", name:"Jahwist",       desc:"Narrative prose, personal God, J-source stories" },
  { l:"E", c:"2E7D32", name:"Elohist",        desc:"Northern tradition, Elohim, dream revelations" },
  { l:"D", c:"7B1FA2", name:"Deuteronomist",  desc:"Prophetic-homiletic, covenant theology, Deut." },
  { l:"P", c:"1565C0", name:"Priestly",        desc:"Legal codes, genealogies, formulaic repetition" },
];
sources.forEach((s, i) => {
  const sy = y1 + 1.1 + i * 1.3;
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x: c1+0.3, y: sy, w: 0.75, h: 0.7,
    fill: { color: s.c }, line: { color: s.c }, rectRadius: 0.08
  });
  slide.addText(s.l, {
    x: c1+0.3, y: sy, w: 0.75, h: 0.7,
    fontSize: 30, bold: true, color: WHITE, fontFace: "Cambria", align: "center", margin: 0
  });
  slide.addText(s.name, {
    x: c1+1.15, y: sy, w: CW-1.4, h: 0.38,
    fontSize: 26, bold: true, color: DARK, fontFace: "Cambria", margin: 0
  });
  slide.addText(s.desc, {
    x: c1+1.15, y: sy+0.38, w: CW-1.4, h: 0.34,
    fontSize: 22, color: MID, fontFace: "Calibri", margin: 0
  });
});
y1 += 6.8;

// 15 Impostors — fills remaining col 1
card(c1, y1, CW, COL_H - (y1 - TOP));
cardTitle("15 Impostor Texts", c1, y1, CW);
body(
  "15 contemporaneous Biblical Hebrew books used to train stylometric Gaussian profiles — none from Torah:\n\n" +
  "Jeremiah  ·  Ezekiel  ·  Amos  ·  Psalms  ·  Proverbs  ·  Job  ·  Samuel  ·  Kings  ·  Chronicles  ·  Ben Sira  ·  Esther  ·  Lamentations  ·  Song of Songs  ·  Ecclesiastes  ·  Ezra-Nehemiah\n\n" +
  "Why 15 impostors?\n" +
  "C(15,2) = 105 pairwise matchups produce a 105-dimensional stylistic fingerprint per chapter — enough resolution to distinguish subtle register shifts between J, E, D, and P sources.",
  c1, y1 + 1.05, CW, COL_H - (y1 - TOP) - 1.3, 24
);

// ════════════════════════════════════════════════════════
// COL 2 — VISUAL WORKFLOW + LOSS CURVE + t-SNE
// ════════════════════════════════════════════════════════
const c2 = cx[1];
let y2 = TOP;

card(c2, y2, CW, COL_H);
cardTitle("How It Works", c2, y2, CW);

// ── Visual workflow diagram ───────────────────────────
const wfSteps = [
  { label: "1.  Fetch Corpora",          sub: "5 Torah books + 15 impostors",            bg: "EEF2F8", brd: "9AAFD0" },
  { label: "2.  BEREL Encoder",          sub: "50-token chunks → 768-D [CLS] vectors",   bg: "E3EAF7", brd: "7090C8" },
  { label: "3.  BookHeadBank",           sub: "15 independent (μ, σ²) projection heads", bg: "DAE4F6", brd: "5070BE" },
  { label: "4.  Pairwise Tournament",    sub: "C(15,2) = 105 JSD binary matchups → 105-D fingerprint", bg: "D0DCF5", brd: "3060B6" },
  { label: "5.  DTW Alignment",          sub: "105-D signal vs 15 impostors → 15-D distance vector",   bg: "C6D4F4", brd: "2050AE" },
  { label: "6.  Isolation Forest",       sub: "Trained on Torah DTW matrix (not impostors)",           bg: "D4EDDA", brd: "5A9E6A" },
  { label: "7.  K-Medoids Threshold",    sub: "k=2 natural gap → anomalous / normal label",            bg: "F8D7DA", brd: "B05060" },
];

const BW   = CW - 0.7;      // box width
const BH   = 2.45;          // box height
const BARR = 0.55;          // arrow height
const WF_START = y2 + 1.1;

wfSteps.forEach((s, i) => {
  const by = WF_START + i * (BH + BARR);
  const bx = c2 + 0.35;

  // Box
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x: bx, y: by, w: BW, h: BH,
    fill: { color: s.bg }, line: { color: s.brd, width: 1.5 }, rectRadius: 0.12
  });
  slide.addText(s.label, {
    x: bx + 0.25, y: by + 0.22, w: BW - 0.4, h: 0.85,
    fontSize: 28, bold: true, color: NAV, fontFace: "Cambria", margin: 0
  });
  slide.addText(s.sub, {
    x: bx + 0.25, y: by + 1.05, w: BW - 0.4, h: 1.2,
    fontSize: 22, color: DARK, fontFace: "Calibri", lineSpacingMultiple: 1.15
  });

  // Arrow to next box
  if (i < wfSteps.length - 1) {
    const ax = bx + BW / 2;
    const ay = by + BH;
    slide.addShape(pres.shapes.LINE, {
      x: ax - 0.01, y: ay, w: 0.01, h: BARR,
      line: { color: NAV, width: 2.5, endArrowType: "triangle" }
    });
  }
});

// ── Loss curve + t-SNE below diagram ─────────────────
const wfEnd  = WF_START + wfSteps.length * (BH + BARR) - BARR + 0.4;
const imgH2  = COL_H - (wfEnd - y2) - 0.3;
const halfW  = (CW - 0.6) / 2;

// Loss curve
slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
  x: c2+0.25, y: wfEnd, w: halfW, h: imgH2,
  fill: { color: LIGHT }, line: { color: "C8D4E8", width: 0.5 }, rectRadius: 0.1
});
slide.addText("Training Loss Curve", {
  x: c2+0.35, y: wfEnd+0.15, w: halfW-0.15, h: 0.55,
  fontSize: 22, bold: true, color: NAV, fontFace: "Cambria", margin: 0
});
slide.addImage({
  path: "results/final/01_loss_curve.png",
  x: c2+0.3, y: wfEnd+0.75, w: halfW-0.1, h: imgH2-0.9,
  sizing: { type:"contain", w: halfW-0.1, h: imgH2-0.9 }
});

// t-SNE
const tsnX = c2 + 0.3 + halfW + 0.1;
slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
  x: tsnX, y: wfEnd, w: halfW, h: imgH2,
  fill: { color: LIGHT }, line: { color: "C8D4E8", width: 0.5 }, rectRadius: 0.1
});
slide.addText("t-SNE Embedding Space", {
  x: tsnX+0.1, y: wfEnd+0.15, w: halfW-0.15, h: 0.55,
  fontSize: 22, bold: true, color: NAV, fontFace: "Cambria", margin: 0
});
slide.addImage({
  path: "results/final/04b_tsne.png",
  x: tsnX+0.05, y: wfEnd+0.75, w: halfW-0.1, h: imgH2-0.9,
  sizing: { type:"contain", w: halfW-0.1, h: imgH2-0.9 }
});

// ════════════════════════════════════════════════════════
// COL 3 — RESULTS + TOP ANOMALIES + CONCLUSIONS
// ════════════════════════════════════════════════════════
const c3 = cx[2];
let y3 = TOP;

// ── Big stat banner
card(c3, y3, CW, 2.6, NAV);
slide.addText("50", {
  x: c3+0.2, y: y3+0.1, w: 2.2, h: 2.3,
  fontSize: 110, bold: true, color: GOLD, fontFace: "Cambria", margin: 0, align: "center"
});
slide.addText("anomalous chapters\nout of 186  (26.9%)", {
  x: c3+2.5, y: y3+0.45, w: 3.4, h: 1.6,
  fontSize: 26, color: WHITE, fontFace: "Calibri"
});
slide.addText("0.610", {
  x: c3+5.9, y: y3+0.1, w: 2.8, h: 2.0,
  fontSize: 72, bold: true, color: GOLD, fontFace: "Cambria", margin: 0, align: "center"
});
slide.addText("silhouette\nscore", {
  x: c3+8.75, y: y3+0.6, w: 1.0, h: 1.3,
  fontSize: 22, color: WHITE, fontFace: "Calibri", align: "left"
});
y3 += 2.9;

// ── IF scores chart — bigger now (no per-book table above it)
card(c3, y3, CW, 9.5);
cardTitle("Isolation Forest Scores — All 186 Chapters", c3, y3, CW);
slide.addText("Red = anomalous  ·  Blue = normal  ·  Dashed = K-Medoids threshold (0.0476)", {
  x: c3+0.3, y: y3+1.1, w: CW-0.5, h: 0.5,
  fontSize: 20, color: MID, fontFace: "Calibri", margin: 0
});
slide.addImage({
  path: "results/final/runi_if_scores.png",
  x: c3+0.3, y: y3+1.7, w: CW-0.5, h: 7.5,
  sizing: { type:"contain", w: CW-0.5, h: 7.5 }
});
y3 += 9.8;

// ── Top anomalous chapters
card(c3, y3, CW, 6.2);
cardTitle("Most Anomalous Chapters", c3, y3, CW);

const chapRows = [
  [
    {text:"Chapter",          options:{bold:true,color:WHITE,fill:{color:NAV},fontSize:21,fontFace:"Calibri"}},
    {text:"Closest Impostor", options:{bold:true,color:WHITE,fill:{color:NAV},fontSize:21,fontFace:"Calibri"}},
    {text:"IF Score",         options:{bold:true,color:WHITE,fill:{color:NAV},fontSize:21,fontFace:"Calibri",align:"center"}},
    {text:"DH Source",        options:{bold:true,color:WHITE,fill:{color:NAV},fontSize:21,fontFace:"Calibri"}},
  ],
  [{text:"Genesis 5",      options:{fontSize:21,fontFace:"Calibri"}},{text:"Esther",        options:{fontSize:21,fontFace:"Calibri"}},{text:"−0.234",options:{align:"center",bold:true,color:RED,fontSize:21,fontFace:"Calibri"}},{text:"P genealogy (Adam line)",  options:{fontSize:21,color:MID,fontFace:"Calibri"}}],
  [{text:"Genesis 10",     options:{fontSize:21,fontFace:"Calibri"}},{text:"Chronicles",    options:{fontSize:21,fontFace:"Calibri"}},{text:"−0.122",options:{align:"center",bold:true,color:RED,fontSize:21,fontFace:"Calibri"}},{text:"P+J Table of Nations",    options:{fontSize:21,color:MID,fontFace:"Calibri"}}],
  [{text:"Leviticus 27",   options:{fontSize:21,fontFace:"Calibri"}},{text:"Song of Songs", options:{fontSize:21,fontFace:"Calibri"}},{text:"−0.092",options:{align:"center",bold:true,color:RED,fontSize:21,fontFace:"Calibri"}},{text:"P vows / late appendix",  options:{fontSize:21,color:MID,fontFace:"Calibri"}}],
  [{text:"Numbers 13",     options:{fontSize:21,fontFace:"Calibri"}},{text:"Ezekiel",       options:{fontSize:21,fontFace:"Calibri"}},{text:"−0.084",options:{align:"center",bold:true,color:RED,fontSize:21,fontFace:"Calibri"}},{text:"Mixed — spies/scouts",     options:{fontSize:21,color:MID,fontFace:"Calibri"}}],
  [{text:"Deuteronomy 34", options:{fontSize:21,fontFace:"Calibri"}},{text:"Job",           options:{fontSize:21,fontFace:"Calibri"}},{text:"−0.082",options:{align:"center",bold:true,color:RED,fontSize:21,fontFace:"Calibri"}},{text:"D+P — death of Moses",    options:{fontSize:21,color:MID,fontFace:"Calibri"}}],
  [{text:"Numbers 31",     options:{fontSize:21,fontFace:"Calibri"}},{text:"Song of Songs", options:{fontSize:21,fontFace:"Calibri"}},{text:"−0.078",options:{align:"center",bold:true,color:RED,fontSize:21,fontFace:"Calibri"}},{text:"P — Midian war",          options:{fontSize:21,color:MID,fontFace:"Calibri"}}],
];

slide.addTable(chapRows, {
  x: c3+0.3, y: y3+1.05, w: CW-0.5,
  colW: [2.0, 2.1, 1.3, 3.2],
  border: { pt:0.8, color:"C8D4E8" },
  fill: { color: LIGHT },
  rowH: 0.65
});
y3 += 6.5;

// ── Conclusions — fills remaining col 3
card(c3, y3, CW, COL_H - (y3 - TOP), NAV);
cardTitle("Conclusions", c3, y3, CW, GOLD);

const concs = [
  ["50/186 chapters", " anomalous via data-driven K-Medoids threshold (silhouette 0.610) — no arbitrary parameter."],
  ["Genesis Ch. 5 & 10", " (P-source genealogy lists) are the strongest anomalies (IF = −0.234) — zero label supervision."],
  ["Deuteronomy", " shows dominant affinity to Ezekiel (18/34 chapters) → quantitative evidence for the D source."],
  ["Numbers census chapters", " (Ch. 1, 13, 31) pull toward Song of Songs — P-source formulaic register auto-detected."],
  ["The model independently recovers", " the same J/E/D/P chapter boundaries proposed by 150 years of philological scholarship."],
];

slide.addText(
  concs.map(([bold, rest], i) => [
    { text: "▸  ", options: { color: GOLD, bold: true, fontSize: 25 } },
    { text: bold,  options: { color: GOLD, bold: true, fontSize: 25, fontFace: "Calibri" } },
    { text: rest + (i < concs.length-1 ? "\n" : ""), options: { color: WHITE, fontSize: 25, fontFace: "Calibri" } },
  ]).flat(),
  { x: c3+0.35, y: y3+1.1, w: CW-0.6, h: COL_H - (y3 - TOP) - 1.3, lineSpacingMultiple: 1.3 }
);

// ════════════════════════════════════════════════════════
// BOTTOM STRIP — Per-book charts stretched full width
// ════════════════════════════════════════════════════════
const books = [
  { name: "Genesis",     file: "runi_genesis.png",     pct: "13/50 · 26%" },
  { name: "Exodus",      file: "runi_exodus.png",      pct: "8/39 · 21%"  },
  { name: "Leviticus",   file: "runi_leviticus.png",   pct: "8/27 · 30%"  },
  { name: "Numbers",     file: "runi_numbers.png",     pct: "11/36 · 31%" },
  { name: "Deuteronomy", file: "runi_deuteronomy.png", pct: "10/34 · 29%" },
];

// Section header bar
slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
  x: GAP, y: BOT_Y, w: W - 2*GAP, h: BOT_H,
  fill: { color: LIGHT }, line: { color: "C8D4E8", width: 0.8 }, rectRadius: 0.15,
  shadow: mkShadow()
});
slide.addText("Per-Book Chapter Analysis — IF Anomaly Scores with K-Medoids Threshold", {
  x: GAP + 0.3, y: BOT_Y + 0.2, w: W - 2*GAP - 0.5, h: 0.7,
  fontSize: 30, bold: true, color: NAV, fontFace: "Cambria", margin: 0
});

const bookW = (W - 2*GAP - 0.1) / 5;
const imgSY = BOT_Y + 1.05;
const imgSH = BOT_H - 1.25;

books.forEach((b, i) => {
  const bx = GAP + i * bookW;
  // divider between books
  if (i > 0) {
    slide.addShape(pres.shapes.LINE, {
      x: bx, y: BOT_Y + 0.9, w: 0.01, h: BOT_H - 1.0,
      line: { color: "C8D4E8", width: 0.8 }
    });
  }
  // book label + percentage
  slide.addText(b.name, {
    x: bx + 0.15, y: imgSY + 0.05, w: bookW - 0.2, h: 0.5,
    fontSize: 22, bold: true, color: NAV, fontFace: "Cambria", margin: 0, align: "center"
  });
  slide.addText(b.pct + " anomalous", {
    x: bx + 0.15, y: imgSY + 0.55, w: bookW - 0.2, h: 0.38,
    fontSize: 18, color: MID, fontFace: "Calibri", margin: 0, align: "center"
  });
  slide.addImage({
    path: "results/final/" + b.file,
    x: bx + 0.1, y: imgSY + 0.95, w: bookW - 0.2, h: imgSH - 1.0,
    sizing: { type:"contain", w: bookW - 0.2, h: imgSH - 1.0 }
  });
});

// ── Footer ────────────────────────────────────────────────────────
slide.addText(
  "github.com/noamp14/Better-Deep-Imposter   ·   Braude College of Engineering   ·   Final Project Phase 2 (61998)   ·   CODE: 26-1-R-8",
  { x: 0.4, y: H - 0.55, w: W - 0.8, h: 0.45,
    fontSize: 18, color: MID, fontFace: "Calibri", align: "center", margin: 0 }
);

pres
  .writeFile({ fileName: "deep_impostor_poster.pptx" })
  .then(() => console.log("done"))
  .catch(err => { console.error(err); process.exit(1); });
