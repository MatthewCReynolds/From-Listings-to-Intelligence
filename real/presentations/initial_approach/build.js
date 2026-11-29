// Team 24 initial approach deck. Run: node build.js
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const { FiCheck, FiAlertTriangle, FiArrowRight } = require("react-icons/fi");
const { applyTheme } = require("/Users/vivianaseleniahanampa/.claude/skills/synced/23451367-6353-4432-a43b-7956fdb4bf13_7fd05277-701c-47a2-ad3b-69a610e1315b/pptx/scripts/apply_theme.js");

const OUT = "team24_initial_approach.pptx";
const NAVY = "16243A", INK = "16243A", BODY = "4A5563", MUTED = "7B8794", RED = "C8102E",
  SKY = "8FC9EA", PANEL = "F1F3F6", GRID = "E3E7EC", GRAY = "B8C1CB", WHITE = "FFFFFF";
const HEAD = "Georgia", TEXT = "Arial";

const THEME = {
  name: "Team 24 Chicago", headFontFace: HEAD, bodyFontFace: TEXT,
  colors: { dk1: NAVY, lt1: WHITE, dk2: BODY, lt2: PANEL, accent1: RED, accent2: NAVY, accent3: "2B7FB8",
    accent4: GRAY, accent5: SKY, accent6: "D9DEE4", hlink: "2B7FB8", folHlink: MUTED },
};

async function icon(Comp, color) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: 256, strokeWidth: 2.5 }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

// pptxgenjs writes chart categories as multi-level strings and caches values as "General".
// Google Slides cannot read either (categories become 1, 2, 3; 0.36 instead of 36%), so
// rewrite categories as plain string references and give the value cache the label format.
// The waterfall's spacer series ("base") gets no fill and no outline.
async function fixCharts(file) {
  const JSZip = require("jszip");
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  for (const name of Object.keys(zip.files).filter((n) => /^ppt\/charts\/chart\d+\.xml$/.test(n))) {
    let x = await zip.file(name).async("string");
    x = x.replace(/<c:multiLvlStrRef>\s*(<c:f>[^<]*<\/c:f>)\s*<c:multiLvlStrCache>\s*(<c:ptCount val="\d+"\/>)<c:lvl>([\s\S]*?)<\/c:lvl>\s*<\/c:multiLvlStrCache>\s*<\/c:multiLvlStrRef>/g,
      (_, f, cnt, pts) => `<c:strRef>${f}<c:strCache>${cnt}${pts}</c:strCache></c:strRef>`);
    const m = x.match(/<c:dLbls><c:numFmt formatCode="([^"]+)"/);
    if (m) x = x.replace(/<c:formatCode>General<\/c:formatCode>/g, `<c:formatCode>${m[1]}</c:formatCode>`);
    x = x.replace(/(<c:v>base<\/c:v>[\s\S]*?<c:spPr>)<a:solidFill><a:srgbClr val="FFFFFF"\/><\/a:solidFill>/, "$1<a:noFill/><a:ln><a:noFill/></a:ln>");
    zip.file(name, x);
  }
  fs.writeFileSync(file, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
  pres.theme = { headFontFace: HEAD, bodyFontFace: TEXT };
  pres.title = "From Listings to Intelligence: Initial Approach";
  pres.author = "Team 24";

  // ---------- layouts ----------
  const footer = { text: { text: "From Listings to Intelligence  ·  Team 24", options: { x: 0.6, y: 7.0, w: 6, h: 0.3, fontFace: TEXT, fontSize: 9, color: MUTED, margin: 0 } } };
  pres.defineSlideMaster({
    title: "CONTENT", background: { color: WHITE },
    objects: [footer, { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.42, w: 12.1, h: 1.0, fontFace: HEAD, fontSize: 26, bold: true, color: INK, valign: "top", align: "left", margin: 0 }, text: "" } }],
    slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontFace: TEXT, fontSize: 9, color: MUTED, align: "right" },
  });
  pres.defineSlideMaster({
    title: "SPLIT", background: { color: WHITE },
    objects: [{ text: { text: "From Listings to Intelligence  ·  Team 24", options: { x: 5.55, y: 7.0, w: 5, h: 0.3, fontFace: TEXT, fontSize: 9, color: MUTED, margin: 0 } } },
      { placeholder: { options: { name: "title", type: "title", x: 5.55, y: 0.42, w: 7.15, h: 1.05, fontFace: HEAD, fontSize: 26, bold: true, color: INK, valign: "top", align: "left", margin: 0 }, text: "" } }],
    slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontFace: TEXT, fontSize: 9, color: MUTED, align: "right" },
  });
  pres.defineSlideMaster({
    title: "DARK", background: { color: NAVY },
    objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.2, w: 11.6, h: 1.5, fontFace: HEAD, fontSize: 50, bold: true, color: WHITE, valign: "top", align: "left", margin: 0 }, text: "" } }],
  });

  // ---------- helpers ----------
  const T = (s, text, o) => s.addText(text, Object.assign({ isTextBox: true, fontFace: TEXT, fontSize: 15, color: BODY, margin: 0, valign: "top" }, o));
  const title = (s, text) => s.addText(text, { placeholder: "title" });
  const source = (s, text, x) => T(s, text, { x: x || 0.6, y: 6.5, w: 12.7 - (x || 0.6), h: 0.4, fontSize: 10, color: MUTED, valign: "bottom" });
  const label = (s, text, x, y, w) => T(s, text, { x, y, w, h: 0.3, fontSize: 13, bold: true, color: INK });
  const stat = (s, x, y, w, num, text, color, size) => {
    T(s, num, { x, y, w, h: 0.75, fontFace: HEAD, fontSize: size || 40, bold: true, color: color || INK });
    T(s, text, { x, y: y + (size && size > 44 ? 0.9 : 0.72), w, h: 0.7, fontSize: 13, color: BODY });
  };
  const star = (s, x, y, d, color) => s.addShape(pres.shapes.STAR_6_POINT, { x, y, w: d, h: d, fill: { color: color || RED }, line: { color: color || RED, width: 0 } });
  const takeaway = (s, text, x, y, w, h) => { star(s, x, y + 0.04, 0.2); T(s, text, { x: x + 0.32, y, w: w - 0.32, h: h || 0.7, fontSize: 15, bold: true, color: INK }); };
  const numDot = (s, n, x, y) => {
    s.addShape(pres.shapes.OVAL, { x, y, w: 0.46, h: 0.46, fill: { color: NAVY }, line: { color: NAVY, width: 0 } });
    T(s, String(n), { x, y, w: 0.46, h: 0.46, fontSize: 15, bold: true, color: WHITE, align: "center", valign: "middle" });
  };
  const chartBase = (o) => Object.assign({
    catAxisLabelColor: MUTED, valAxisLabelColor: MUTED, catAxisLabelFontFace: TEXT, valAxisLabelFontFace: TEXT,
    catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, valGridLine: { color: GRID, size: 0.75 }, catGridLine: { style: "none" },
    valAxisLineShow: false, catAxisLineShow: true, catAxisLineColor: GRAY,
    dataLabelFontFace: TEXT, dataLabelFontSize: 12, dataLabelColor: INK,
    legendFontFace: TEXT, legendFontSize: 12, legendColor: BODY, showTitle: false,
  }, o);
  const pct = (a) => a.map((v) => v / 100);
  const img = (s, name, x, y, w, h, alt) => s.addImage({ path: "img/" + name, x, y, w, h, altText: alt });
  const credit = (s, text, x, y, w, color, align) => T(s, text, { x, y, w, h: 0.25, fontSize: 8, color: color || "C9D3E3", align: align || "left" });

  // ================= 1. Title =================
  let s = pres.addSlide({ masterName: "DARK" });
  s.background = { path: "img/bg_title.jpg" };
  for (let i = 0; i < 4; i++) star(s, 0.8 + i * 0.34, 1.25, 0.22);
  T(s, "DATA SCIENCE CAPSTONE  ·  INITIAL APPROACH", { x: 0.8, y: 1.65, w: 11, h: 0.35, fontSize: 13, bold: true, color: SKY, charSpacing: 2 });
  title(s, "From Listings to Intelligence");
  T(s, "Estimating market rent for Chicago apartments from public rental listings", { x: 0.8, y: 3.55, w: 10.5, h: 0.9, fontSize: 22, color: "C9D3E3" });
  T(s, "Team 24  ·  Maria Gonzalez Llama  ·  Viviana Hanampa Castillo  ·  Shikha Mehta  ·  Matthew Reynolds  ·  Lady Infante Acosta", { x: 0.8, y: 5.75, w: 11.8, h: 0.4, fontSize: 14, color: "C9D3E3" });
  T(s, "Sponsor: Accolade  ·  Fall 2026", { x: 0.8, y: 6.2, w: 11.8, h: 0.4, fontSize: 14, color: SKY });
  credit(s, "Photo: Bohao Zhao, CC BY 3.0, via Wikimedia Commons", 8.5, 7.1, 4.6, "C9D3E3", "right");
  s.addNotes("Suggested speaker: Shikha. (0:00–0:15) Hi, we are Team 24. Our sponsor is Accolade, a property management platform. Today: how we estimate market rent for Chicago apartments from public listings, what we tried, and what we found.");

  // ================= 2. Problem =================
  s = pres.addSlide({ masterName: "SPLIT" });
  img(s, "greystone_panel.jpg", 0, 0, 5.0, 7.5, "A greystone two-flat on Emerald Avenue in Bridgeport, Chicago, with a red-leafed tree in front.");
  title(s, "Accolade needs a market rent it can defend, for every unit type");
  T(s, [{ text: "Accolade is building a revenue management product that helps owners set rents. " },
    { text: "Too low, ", options: { bold: true, color: INK } }, { text: "the owner loses revenue; " },
    { text: "too high, ", options: { bold: true, color: INK } }, { text: "the unit sits vacant." }],
    { x: 5.55, y: 1.6, w: 7.15, h: 0.9, fontSize: 16 });
  T(s, [
    { text: "Phase 1: this semester", options: { bold: true, color: INK, fontSize: 16, breakLine: true } },
    { text: "A market rent for every unit type, each month, with a range, its comparable buildings and its reasons.", options: { breakLine: true } },
    { text: " ", options: { fontSize: 10, breakLine: true } },
    { text: "Phase 2", options: { bold: true, color: INK, fontSize: 16, breakLine: true } },
    { text: "A recommended asking price, anchored on Phase 1." },
  ], { x: 5.55, y: 2.75, w: 3.1, h: 3.4, fontSize: 14 });
  s.addShape(pres.shapes.RECTANGLE, { x: 8.95, y: 2.7, w: 3.75, h: 3.85, fill: { color: PANEL }, line: { color: PANEL, width: 0 } });
  T(s, "ONE ROW OF OUR OUTPUT", { x: 9.2, y: 2.9, w: 3.3, h: 0.25, fontSize: 10, bold: true, color: MUTED, charSpacing: 1.5 });
  T(s, "Midpointe Apartments, 1 bed, 750 sq ft, Oct 2026", { x: 9.2, y: 3.18, w: 3.3, h: 0.5, fontSize: 12, bold: true, color: INK });
  T(s, "$1,483", { x: 9.2, y: 3.66, w: 3.3, h: 0.7, fontFace: HEAD, fontSize: 38, bold: true, color: INK });
  T(s, [{ text: "80% range  ", options: { color: MUTED } }, { text: "$1,221 – $1,756", options: { bold: true, color: INK } }], { x: 9.2, y: 4.45, w: 3.3, h: 0.28, fontSize: 12 });
  T(s, [{ text: "Comps’ price  ", options: { color: MUTED } }, { text: "$1,376 (10 buildings)", options: { bold: true, color: INK } }], { x: 9.2, y: 4.75, w: 3.3, h: 0.28, fontSize: 12 });
  T(s, "Top reasons", { x: 9.2, y: 5.15, w: 3.3, h: 0.25, fontSize: 11, color: MUTED });
  [["Restaurants within 1 km", "−$129"], ["Full baths (1)", "−$114"], ["ZIP code 60655", "−$89"]].forEach(([a, b], i) => {
    T(s, a, { x: 9.2, y: 5.42 + i * 0.3, w: 2.5, h: 0.28, fontSize: 12, color: INK });
    T(s, b, { x: 11.6, y: 5.42 + i * 0.3, w: 0.9, h: 0.28, fontSize: 12, bold: true, color: RED, align: "right" });
  });
  credit(s, "Photo: a Bridgeport two-flat. Warren LeMay, CC BY-SA 4.0, via Wikimedia Commons.", 5.55, 6.7, 7.15, MUTED);
  s.addNotes("Suggested speaker: Shikha. (0:15–1:05) A quick reminder of the problem. Accolade is building a revenue management product: price a unit too low and the owner loses money, too high and it sits empty. Phase 1, our focus, is a market rent for every unit type, every month. Accolade’s plan is strict about what each estimate needs: a range, the comparable buildings behind it, and the reasons. In the grey box is one real row of our output for Midpointe Apartments in south-west Chicago: $1,483 for a one-bedroom, with its range, its comps and its top reasons. Phase 2 turns this into a recommended price.");

  // ================= 3. Data =================
  s = pres.addSlide({ masterName: "SPLIT" });
  img(s, "rent_map.png", 0, 0, 5.0, 7.5, "Hexagon map of Chicago: median asking rent per square foot of 2025–26 listings, highest along the lake from the Loop north, lower on the south and west sides; Midpointe marked in the far south-west.");
  title(s, "Six years of Chicago listings, but recent quarters are thinner");
  label(s, "Dwellsy listings created per quarter", 5.55, 1.6, 7.0);
  img(s, "quarters.png", 5.45, 1.95, 7.2, 2.75, "Listings per quarter fell from about 43,000 in 2021 to about 16,000 since 2024.");
  [["545K", "listings, Sep 2020 – Oct 2026"], ["41.9K", "buildings"], ["97%", "have a written description"], ["17%", "are repeat posts of the same unit"]]
    .forEach(([n, t], i) => stat(s, 5.55 + i * 1.8, 4.95, 1.7, n, t, INK, 30));
  source(s, "Source: Dwellsy listings for Chicago after cleaning. Asking rents only: no leases, occupancy or interior-quality scores.", 5.55);
  s.addNotes("Suggested speaker: Maria. (1:05–1:55) Our data is Dwellsy rental listings for Chicago: about 545,000 listings in almost 42,000 buildings, from September 2020 to October 2026. The map shows where rent per square foot is highest: along the lake, from the Loop north. Volume fell sharply after 2021, from about 43,000 listings a quarter to about 16,000, so recent months, the ones that matter most for pricing today, have the least data. 97% of listings have a description, which we will use for concessions. About 17% are repeat posts of the same unit, which we still need to remove. And the data only has asking rents: no leases, no occupancy and no quality scores.");

  // ================= 4. Models x feature sets =================
  s = pres.addSlide({ masterName: "CONTENT" });
  title(s, "Tree models beat linear regression on every feature set");
  label(s, "Median error by model and feature set (validation units, default settings)", 0.6, 1.55, 8.0);
  const fs = ["Unit basics\n(8)", "+ Amenities\n(257)", "+ Location\n(48)", "All combined\n(297)"];
  const models = [["Linear regression", [13.6, 12.4, 14.6, 12.3]], ["Decision tree", [14.3, 12.1, 11.6, 11.1]], ["Random forest", [11.5, 9.0, 7.5, 7.1]], ["Gradient boosting", [8.5, 7.5, 7.6, 7.1]]];
  const shade = (v) => { const t = Math.max(0, Math.min(1, (15 - v) / 8)); const a = [0xEE, 0xF2, 0xF6], b = [0x16, 0x24, 0x3A];
    return a.map((c, i) => Math.round(c + (b[i] - c) * t).toString(16).padStart(2, "0")).join("").toUpperCase(); };
  const rows = [[{ text: "", options: { fill: { color: WHITE } } }].concat(fs.map((f) => ({ text: f, options: { bold: true, color: INK, fill: { color: WHITE }, align: "center", fontSize: 13 } })))];
  models.forEach(([m, vals]) => rows.push([{ text: m, options: { bold: true, color: INK, fill: { color: WHITE }, fontSize: 14 } }].concat(vals.map((v) => {
    const t = (15 - v) / 8; return { text: v.toFixed(1) + "%", options: { fill: { color: shade(v) }, color: t > 0.45 ? WHITE : INK, align: "center", bold: v <= 7.1, fontSize: 16 } }; }))));
  s.addTable(rows, { x: 0.6, y: 1.95, w: 7.9, colW: [2.3, 1.4, 1.4, 1.4, 1.4], rowH: [0.72, 0.78, 0.78, 0.78, 0.78], fontFace: TEXT, valign: "middle", border: { type: "solid", pt: 2, color: WHITE }, margin: 0.06 });
  T(s, "Darker cell = lower error", { x: 0.6, y: 5.85, w: 4, h: 0.3, fontSize: 11, color: MUTED });
  T(s, [
    { text: "Why these four", options: { bold: true, color: INK, fontSize: 16, breakLine: true } },
    { text: " ", options: { fontSize: 6, breakLine: true } },
    { text: "Linear regression: ", options: { bold: true, color: INK } }, { text: "the classic hedonic model, rent as a sum of features.", options: { breakLine: true } },
    { text: " ", options: { fontSize: 6, breakLine: true } },
    { text: "Decision tree: ", options: { bold: true, color: INK } }, { text: "simple, readable splits.", options: { breakLine: true } },
    { text: " ", options: { fontSize: 6, breakLine: true } },
    { text: "Random forest and gradient boosting: ", options: { bold: true, color: INK } }, { text: "capture interactions such as size × location; boosted trees beat hedonic models in property-valuation studies." },
  ], { x: 9.0, y: 1.6, w: 3.7, h: 3.5, fontSize: 14 });
  takeaway(s, "Amenities and location each help. Combined, trees reach 7.1%.", 9.0, 5.25, 3.7, 0.75);
  source(s, "Error = median absolute percentage error: half of the estimates are closer to the asking rent than this. Units held out at random (notebook 07).");
  s.addNotes("Suggested speaker: Maria. (1:55–2:45) We tried four model families, from simple to flexible. Linear regression is the classic hedonic model from the literature: rent as a sum of the unit’s features. A decision tree gives readable rules. Random forest and gradient boosting capture interactions, for example that an extra bedroom is worth more downtown, and in the literature boosted trees beat hedonic models for property valuation. We fed each model four feature sets: unit basics, then amenities, then location features such as distance to restaurants and parks, then everything. Error here is the median absolute percentage error. Trees win on every feature set, and with all features random forest and gradient boosting reach about 7%.");

  // ================= 5. Income =================
  s = pres.addSlide({ masterName: "CONTENT" });
  title(s, "Income helps most in ZIP codes the model has never seen");
  label(s, "Median error on held-out ZIP codes", 0.6, 1.55, 7.6);
  img(s, "income.png", 0.5, 1.9, 7.9, 4.45, "Median error on held-out ZIP codes, without and with ZIP income: linear regression 36% to 18%, decision tree 20% to 18%, random forest 20% to 20%, gradient boosting 29% to 27%.");
  stat(s, 8.85, 1.6, 3.85, "−40%", "dollar error of linear regression on new ZIP codes ($738 → $445)", RED);
  stat(s, 8.85, 3.15, 3.85, "7.1% → 6.8%", "random forest on the usual split: a small gain, since ZIP already carries location");
  takeaway(s, "New neighborhoods stay hard: 18–27% error even with income.", 8.85, 4.85, 3.85, 0.8);
  source(s, "Income: 2024 American Community Survey median household income by ZIP (Census API). Held-out ZIP test on 8 basic features, with and without income.");
  s.addNotes("Suggested speaker: Shikha. (2:45–3:35) Next we asked whether neighborhood income adds information. We pulled 2024 median household income by ZIP code from the Census API and joined it to every listing. On the usual split it helps the tree models a little, random forest goes from 7.1 to 6.8%, because the ZIP code already tells the model where the unit is. The real test is a ZIP code the model has never seen. There, income helps every model, and linear regression’s dollar error falls by 40%. But new neighborhoods remain hard, 18 to 27% error, which is one reason we also use comparable buildings.");

  // ================= 6. Tuning =================
  s = pres.addSlide({ masterName: "CONTENT" });
  title(s, "Tuning cut random forest error from 7.1% to 5.7%");
  label(s, "Median error with all 297 variables (validation units)", 0.6, 1.55, 7.6);
  img(s, "tuning.png", 0.5, 1.9, 7.9, 4.45, "Median error before and after tuning: linear regression 12.3% to 12.3%, decision tree 11.1% to 6.2%, random forest 7.1% to 5.7%, gradient boosting 7.1% to 6.3%.");
  stat(s, 8.85, 1.6, 3.85, "5.6%", "tuned random forest on the untouched test set", RED, 48);
  T(s, [{ text: "$173", options: { fontFace: HEAD, fontSize: 22, bold: true, color: INK, breakLine: true } }, { text: "mean dollar error", options: { fontSize: 12 } }], { x: 8.85, y: 3.25, w: 1.25, h: 0.8 });
  T(s, [{ text: "0.887", options: { fontFace: HEAD, fontSize: 22, bold: true, color: INK, breakLine: true } }, { text: "R²", options: { fontSize: 12 } }], { x: 10.15, y: 3.25, w: 1.2, h: 0.8 });
  T(s, [{ text: "16", options: { fontFace: HEAD, fontSize: 22, bold: true, color: INK, breakLine: true } }, { text: "searches", options: { fontSize: 12 } }], { x: 11.4, y: 3.25, w: 1.3, h: 0.8 });
  T(s, "Randomized search over 4 models × 4 feature sets, with cross-validation grouped by unit so no unit sits in both training and validation. The test set was used once, after choosing the model.", { x: 8.85, y: 4.35, w: 3.85, h: 1.7, fontSize: 14 });
  source(s, "Notebook 08_hyperparameter_optimization. Units held out at random, as in the earlier slides.");
  s.addNotes("Suggested speaker: Lady. (3:35–4:25) Then we tuned every model on every feature set: 16 randomized searches, with cross-validation grouped by unit so the same apartment never appears in both training and validation. Tuning helps the tree models most. The decision tree drops from 11 to 6%, and random forest, our best model, from 7.1 to 5.7%. We then checked that model once on the untouched test set: 5.6% median error, $173 mean error, R² of 0.89. Linear regression barely moves, as expected.");

  // ================= 7. Testing =================
  s = pres.addSlide({ masterName: "CONTENT" });
  title(s, "How we split the data moves the error more than the model does");
  label(s, "Gradient boosting: median error by how the test set is chosen", 0.6, 1.55, 7.8);
  img(s, "split.png", 0.5, 1.95, 8.0, 4.35, "Gradient boosting median error by test design: random units 7.2%, later listings 8.1%, unseen buildings 10.3%, later listings in unseen buildings 12.0%, unseen ZIP codes 29.3%.");
  T(s, [
    { text: "Why the gap", options: { bold: true, color: INK, fontSize: 16, breakLine: true } },
    { text: "A random split leaves other units of the same building in training, so the model has already seen the building.", options: { breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "What we report", options: { bold: true, color: INK, fontSize: 16, breakLine: true } },
    { text: "Accolade’s plan asks for unseen buildings and later months (in red). With all 34 selected variables our model reaches 9.7% there." },
  ], { x: 9.0, y: 1.6, w: 3.7, h: 3.4, fontSize: 14 });
  takeaway(s, "Changing the model moves error by about a point; changing the test, by up to 22.", 9.0, 5.1, 3.7, 0.9);
  source(s, "Rows 1–4: gradient boosting on 11 basic variables including latitude and longitude. Row 5: held-out ZIP test on 8 basic variables (income study).");
  s.addNotes("Suggested speaker: Lady. (4:25–5:15) Here is the most important lesson so far. With the same model, gradient boosting, the error depends far more on how we test than on which model we use. With random units it is 7%. But a random split leaves other units of the same building in training, so the model has effectively seen the building. Hide whole buildings and the error rises to 10%; hide buildings and test on later months and it is 12%; new ZIP codes reach 29%. Accolade’s plan asks for unseen buildings and later months, because that is a new client’s property. So from here on we report that test. With all our selected variables, the model gets 9.7% there.");

  // ================= 8. Comps =================
  s = pres.addSlide({ masterName: "CONTENT" });
  title(s, "Each estimate is anchored on the 10 most similar buildings");
  s.addImage({ path: "comps_map.png", x: 0.6, y: 1.5, w: 4.9, h: 4.9, altText: "Map of Midpointe Apartments (red star) and its 10 comparable buildings, numbered by similarity, all within about 2.3 miles; rings at 1 and 2 miles." });
  const steps = [["Filter", "Another building within 5 miles, of the same unit category."],
    ["Match the floor plan", "It listed the same bedrooms and full baths, within ±125 sq ft, in the last 12 months."],
    ["Score similarity", "Location 47%, size 20%, amenities 20%, age 13%. No quality data, so the plan’s quality weight is spread over the others."],
    ["Price", "Similarity-weighted rent per sq ft of the top 10 × the unit’s sq ft."]];
  steps.forEach(([h, d], i) => { const y = 1.6 + i * 0.92; numDot(s, i + 1, 6.0, y);
    T(s, [{ text: h, options: { bold: true, color: INK, fontSize: 15, breakLine: true } }, { text: d }], { x: 6.65, y: y - 0.03, w: 6.05, h: 0.85, fontSize: 14 }); });
  s.addShape(pres.shapes.RECTANGLE, { x: 6.0, y: 5.35, w: 6.7, h: 1.0, fill: { color: PANEL }, line: { color: PANEL, width: 0 } });
  T(s, "Midpointe Apartments, 1 bed, 750 sq ft", { x: 6.25, y: 5.45, w: 6.3, h: 0.3, fontSize: 12, color: MUTED });
  T(s, "$1.835 per sq ft × 750 sq ft = $1,376", { x: 6.25, y: 5.75, w: 6.3, h: 0.5, fontFace: HEAD, fontSize: 22, bold: true, color: INK });
  source(s, "Red star: Midpointe Apartments. Numbers: comps by similarity rank. Rings: 1 and 2 miles. Rules from Accolade’s project plan, steps 1.1–1.2.");
  s.addNotes("Suggested speaker: Viviana. (5:15–6:05) Analysts price with comparable buildings, so Accolade wants comps behind every estimate. We follow the rules in their plan. A comp is another building within five miles of the same kind, that listed the same floor plan in the past year. We score how similar it is on location, size, amenities and age; the plan also weights interior quality, which our data does not have, so we spread that weight over the other four. The top ten give the comps’ price: their similarity-weighted rent per square foot times the unit’s size. For Midpointe’s one-bedroom, $1.835 times 750 square feet, so $1,376. This is also the baseline every model must beat.");

  // ================= 9. Results =================
  s = pres.addSlide({ masterName: "CONTENT" });
  title(s, "On hidden buildings, the model beats pricing from comps alone");
  label(s, "Median error by bedrooms, hidden buildings, April – September 2026", 0.6, 1.55, 7.8);
  img(s, "bedrooms.png", 0.5, 1.9, 7.9, 4.45, "Median error by bedrooms, comps alone vs our model: studio 11.3 vs 10.5, 1 bed 10.4 vs 8.7, 2 beds 9.4 vs 9.4, 3 beds 11.8 vs 12.0, 4+ beds 12.2 vs 9.3 percent.");
  stat(s, 8.85, 1.6, 3.85, "9.7%", "model median error; comps alone 10.4% on the same listings", RED);
  stat(s, 8.85, 3.05, 3.85, "79%", "of real rents fall inside our 80% range");
  stat(s, 8.85, 4.5, 3.85, "9.1%", "a 50/50 mix of model and comps: next, comps become model inputs");
  source(s, "Trained before April 2026 on 60% of buildings; range sized on 20%; tested on 6,048 listings in 1,831 hidden buildings (notebook 08_market_rent_output).");
  s.addNotes("Suggested speaker: Viviana. (6:05–6:55) So does the model beat the comps? We pretend it is April 1, 2026, train on earlier listings from 60% of buildings, use 20% to size the range, and test on the last 20%: about 6,000 listings in 1,800 buildings the model never saw. Half of the model’s estimates are within 9.7% of the real asking rent; the comps alone give 10.4% on the same listings. The model wins clearly for one-beds and large units, and ties for two and three bedrooms. Our 80% range holds 79% of real rents, so it is honest. And a simple 50/50 mix of the two reaches 9.1%: they make different mistakes, so next we feed the comps into the model.");

  // ================= 10. Reasons (waterfall) =================
  s = pres.addSlide({ masterName: "CONTENT" });
  title(s, "Every estimate comes with its reasons, in dollars");
  label(s, "Midpointe Apartments, 1 bed: from the model’s average to its estimate (SHAP)", 0.6, 1.55, 8.4);
  img(s, "waterfall.png", 0.5, 1.9, 8.5, 4.5, "SHAP waterfall for Midpointe 1 bed: model average $1,914; year +$221; restaurants −$129; full baths −$114; ZIP −$89; bedrooms −$73; size −$67; dishwasher +$54; no in-unit washer/dryer −$48; built 1970 −$41; 25 others −$145; estimate $1,483.");
  T(s, [
    { text: "How to read it", options: { bold: true, color: INK, fontSize: 16, breakLine: true } },
    { text: "Start from the model’s average estimate. Each variable raises (navy) or lowers (red) it; together they add up to the estimate.", options: { breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "Against its own comps", options: { bold: true, color: INK, fontSize: 16, breakLine: true } },
    { text: "Comps 1.2 mi away on average: −$55", options: { breakLine: true } },
    { text: "More amenities (20 vs 12 listed): +$46" },
  ], { x: 9.35, y: 1.6, w: 3.35, h: 3.6, fontSize: 14 });
  takeaway(s, "The reasons explain the model, not cause and effect.", 9.35, 5.3, 3.35, 0.8);
  source(s, "SHAP values from the gradient boosting model; base plus all effects equals each estimate within $1. The year is the same for every October 2026 row.");
  s.addNotes("Suggested speaker: Viviana. (6:55–7:45) Accolade needs every price to be explainable, so each estimate comes with reasons in dollars, using SHAP. Read it top to bottom. The model’s average estimate is $1,914. The year adds $221, because rents have risen since 2021. Few restaurants nearby take away $129, a single bathroom $114, the ZIP code $89, and so on down to $1,483. The four biggest become the reasons column of our table. We add a second kind of reason, against the unit’s own comps: its comps sit in slightly better locations, minus $55, but it lists more amenities, plus $46. These explain what the model does; they are not cause and effect.");

  // ================= 11. Phase 2 =================
  s = pres.addSlide({ masterName: "CONTENT" });
  title(s, "Listings support part of Phase 2, but demand data is missing");
  label(s, "Vacancies with a later price cut, by asking rent vs our estimate", 0.6, 1.55, 7.0);
  img(s, "pricecut.png", 0.5, 1.9, 7.0, 4.45, "Share of vacancies with a later price cut by asking rent vs our estimate: 10%+ below 3%, 3–10% below 5%, within 3% 6%, 3–10% above 6%, 10%+ above 9%.");
  T(s, [
    { text: "What listings give us", options: { bold: true, color: INK, fontSize: 16, breakLine: true } },
    { text: "Lease cycles: units return after 11–12 months", options: { bullet: true, breakLine: true } },
    { text: "Time on market, reposts and price cuts", options: { bullet: true, breakLine: true } },
    { text: "Concessions in descriptions: 2.9% offer free weeks or months, 7.0% waive fees", options: { bullet: true, breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "What is missing", options: { bold: true, color: INK, fontSize: 16, breakLine: true } },
    { text: "Leads, applications and signed leases", options: { bullet: true, breakLine: true } },
    { text: "Occupancy targets", options: { bullet: true } },
  ], { x: 7.95, y: 1.6, w: 4.75, h: 3.4, fontSize: 14, paraSpaceAfter: 3 });
  s.addShape(pres.shapes.RECTANGLE, { x: 7.95, y: 5.15, w: 4.75, h: 1.15, fill: { color: PANEL }, line: { color: PANEL, width: 0 } });
  T(s, "Agreed with our sponsor: Phase 2 becomes a roadmap for demand-based pricing, backed by what the listings show.", { x: 8.15, y: 5.27, w: 4.4, h: 0.95, fontSize: 14, bold: true, color: INK, valign: "middle" });
  source(s, "Price cuts: hidden buildings, listings Jul 2025 – Mar 2026, 1,900–3,400 vacancies per group. Lease cycles: Phase 2 feasibility study.");
  s.addNotes("Suggested speaker: Matthew. (7:45–8:45) Phase 2 is a recommended price, which in Accolade’s plan depends on demand: leads, applications and signed leases. We checked what the listings can support. They do show lease cycles, since units come back to market after 11 to 12 months, and they show time on market and price cuts: units listed 10% or more above our estimate cut their price three times as often as units listed well below it. Descriptions also show concessions such as a free month. But leads, applications, leases and occupancy targets are not in the data. So, agreed with our sponsor, Phase 2 becomes a roadmap for demand-based pricing, backed by what the listings show.");

  // ================= 12. Working / not / next =================
  s = pres.addSlide({ masterName: "CONTENT" });
  title(s, "What is working, what is not yet, and what comes next");
  const ic = { ok: await icon(FiCheck, WHITE), warn: await icon(FiAlertTriangle, WHITE), next: await icon(FiArrowRight, WHITE) };
  const cols = [
    ["Working", NAVY, ic.ok, ["Tuned random forest: 5.6% median error", "Model on hidden buildings: 9.7%, better than comps alone", "An honest 80% range: 79% coverage", "Reasons in dollars for every estimate"]],
    ["Not yet", RED, ic.warn, ["New ZIP codes: 18–27% error", "17% repeat posts still in the data", "Studios: the range covers 74%, short of 80%", "No leads or leases for demand pricing"]],
    ["Next", "2B7FB8", ic.next, ["Neural network (Maria)", "Tabular foundation models (Matthew)", "Tuning on the hidden-building test", "Comps as model inputs; remove repeat posts", "Report Dec 13, poster Dec 14"]],
  ];
  cols.forEach(([h, color, img, items], i) => {
    const x = 0.6 + i * 4.15;
    s.addShape(pres.shapes.OVAL, { x, y: 1.6, w: 0.62, h: 0.62, fill: { color }, line: { color, width: 0 } });
    s.addImage({ data: img, x: x + 0.16, y: 1.76, w: 0.3, h: 0.3, altText: h });
    T(s, h, { x: x + 0.8, y: 1.66, w: 3.0, h: 0.5, fontFace: HEAD, fontSize: 22, bold: true, color: INK, valign: "middle" });
    T(s, items.map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < items.length - 1 } })), { x, y: 2.55, w: 3.75, h: 3.9, fontSize: 16, color: BODY, paraSpaceAfter: 16 });
  });
  s.addNotes("Suggested speaker: Matthew. (8:45–9:45) To sum up. Working: tree models with all our features, 5.6% error after tuning on random units; on hidden buildings our model reaches 9.7% and beats pricing from comps alone; the 80% range is honest; and every estimate comes with reasons. Not yet: new ZIP codes are still hard, 17% of listings are repeat posts we need to remove, the studio range is a bit narrow, and there is no demand data for pricing. Next: Maria is building a neural network, Matthew is testing tabular foundation models, we will tune on the hidden-building test and add the comps as model inputs. Final report on December 13 and the poster session on December 14.");

  // ================= 13. Close =================
  s = pres.addSlide({ masterName: "DARK" });
  s.background = { path: "img/bg_close.jpg" };
  for (let i = 0; i < 4; i++) star(s, 0.8 + i * 0.34, 1.25, 0.22);
  title(s, "Thank you");
  credit(s, "Photo: Tony Webster, CC BY-SA 3.0, via Wikimedia Commons", 8.5, 7.1, 4.6, "C9D3E3", "right");
  T(s, "Questions and feedback are welcome", { x: 0.8, y: 3.55, w: 10.5, h: 0.6, fontSize: 22, color: "C9D3E3" });
  const close = [["5.6%", "error, tuned random forest, random units"], ["9.7%", "error on hidden buildings (comps alone 10.4%)"], ["79%", "of rents inside our 80% range"]];
  close.forEach(([n, t], i) => { const x = 0.8 + i * 4.0;
    T(s, n, { x, y: 5.3, w: 3.6, h: 0.7, fontFace: HEAD, fontSize: 34, bold: true, color: WHITE });
    T(s, t, { x, y: 6.05, w: 3.5, h: 0.7, fontSize: 13, color: "C9D3E3" }); });
  s.addNotes("Suggested speaker: Viviana. (9:45–10:00) Thank you. We are happy to take questions.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
