// The lite J-space viewer: precomputed runs (blog/data/viewer.json, shape in blog/viewer_export.py) shown as
// a position x layer grid of top-1 J-lens tokens, final layer on top, with model / condition buttons, a
// hover tooltip (top tokens of a cell), a click-to-select panel, rank heatmaps for the tracked tokens and the
// translation box (window.JBGloss, viz/static/gloss_box.js). Plain DOM, textContent only; the model buttons'
// math is then rendered by window.renderMath (blog/static/math.js). Styles: viewer.css.
(function () {
  "use strict";

  var DATA_ID = "jb-viewer-data";
  var CELL_CHARS = 8;                    // cell / header text longer than this is cut with CUT_MARK
  var CHIP_CHARS = 14;
  var LIST_TOP = 10;                     // tokens listed in the tooltip and the selection panel
  var TOOLTIP_GAP = 14;                  // px between the pointer and the tooltip
  var NEWLINE_MARK = "⏎", EMPTY_MARK = "·", CUT_MARK = "…", SPACE_MARK = "␣";
  var CORRECT_MARK = "✓ correct", INCORRECT_MARK = "✗ incorrect";
  var LEGEND_TICKS = [1, 10, 100, 1000, 10000, 100000];   // display ranks (1 = top)
  var DARK_TEXT = "#1f2328", LIGHT_TEXT = "#ffffff";
  // matplotlib's viridis at 17 even stops (0 = dark purple, 1 = yellow); rank 1 maps to the yellow end.
  var VIRIDIS = ["#440154", "#48186a", "#472d7b", "#424086", "#3b528b", "#33638d", "#2c728e", "#26828e",
    "#21918c", "#1fa088", "#28ae80", "#3fbc73", "#5ec962", "#84d44b", "#addc30", "#d8e219", "#fde725"];

  var dataEl = document.getElementById(DATA_ID);
  var app = document.querySelector(".jb-viewer-app");
  if (!dataEl || !app) return;
  var D = JSON.parse(dataEl.textContent);
  var gloss = window.JBGloss.create(D.glosses, document.body);
  var examples = unique(D.runs.map(function (r) { return r.example; }));
  var state = {example: examples[0], model: D.models[0].key, condition: D.conditions[0].key,
               heat: bridgeToken(D.runs[0]), sel: null};
  var ui = {};

  // ---------- small helpers ----------

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
  }

  function unique(values) {
    return values.filter(function (v, i) { return values.indexOf(v) === i; });
  }

  function tokenText(id) {
    return Object.prototype.hasOwnProperty.call(D.vocab, id) ? D.vocab[id] : "[" + id + "]";
  }

  // As jlens shows a token: newline as a mark, surrounding whitespace stripped, empty as a dot.
  function cleanToken(id) {
    var t = tokenText(id).replace(/\n/g, NEWLINE_MARK).replace(/^\s+|\s+$/g, "");
    return t || EMPTY_MARK;
  }

  function cut(text, max) {
    return text.length > max ? text.slice(0, max - 1) + CUT_MARK : text;
  }

  // Chip text keeps a visible mark for leading spaces, so "Italy" and " Italy" differ.
  function chipToken(id) {
    var t = tokenText(id).replace(/\n/g, NEWLINE_MARK);
    var lead = t.match(/^ */)[0].length;
    return SPACE_MARK.repeat(lead) + t.slice(lead).replace(/\s+$/, "");
  }

  function currentRun() {
    return D.runs.find(function (r) {
      return r.example === state.example && r.model === state.model && r.condition === state.condition;
    });
  }

  function topIds(run, pos, li) {
    var n = D.meta.top_n, start = (pos * run.layers.length + li) * n;
    return run.top.slice(start, start + n);
  }

  function trackedRank(run, id, pos, li) {
    var t = run.tracked.find(function (x) { return x.id === id; });
    return t ? t.ranks[pos * run.layers.length + li] : -1;
  }

  function isTracked(run, id) {
    return run.tracked.some(function (t) { return t.id === id; });
  }

  // ---------- colour scale (viridis over log(rank + 1), rank 0-based as stored) ----------

  function hexRgb(hex) {
    return [1, 3, 5].map(function (i) { return parseInt(hex.slice(i, i + 2), 16); });
  }

  function viridis(t) {
    var x = Math.min(1, Math.max(0, t)) * (VIRIDIS.length - 1);
    var i = Math.min(VIRIDIS.length - 2, Math.floor(x)), f = x - i;
    var a = hexRgb(VIRIDIS[i]), b = hexRgb(VIRIDIS[i + 1]);
    return a.map(function (v, k) { return Math.round(v + (b[k] - v) * f); });
  }

  function rankFraction(rank) {           // 0 at rank 0 (display 1), 1 at the vocabulary size
    return Math.log(rank + 1) / Math.log(D.meta.vocab_size);
  }

  function rankRgb(rank) {
    return viridis(1 - rankFraction(rank));
  }

  function luminance(rgb) {
    var lin = rgb.map(function (v) { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); });
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
  }

  // Whichever of the dark and light text inks has the higher contrast ratio on `rgb`.
  function textOn(rgb) {
    var l = luminance(rgb), dark = luminance(hexRgb(DARK_TEXT));
    return (l + 0.05) / (dark + 0.05) >= 1.05 / (l + 0.05) ? DARK_TEXT : LIGHT_TEXT;
  }

  function css(rgb) { return "rgb(" + rgb.join(",") + ")"; }

  function tickLabel(rank) {
    return rank >= 1000 ? rank / 1000 + "k" : String(rank);
  }

  // ---------- controls and summary ----------

  function buttonGroup(label, options, key) {
    var group = el("div", "jb-v-group");
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", label);
    group.appendChild(el("span", "jb-v-group-label", label));
    options.forEach(function (opt) {
      var b = el("button", "jb-v-btn", opt.label);
      b.type = "button";
      b.setAttribute("data-value", opt.key);
      b.addEventListener("click", function () { state[key] = opt.key; render(); });
      group.appendChild(b);
    });
    return group;
  }

  function exampleSelect() {
    var group = el("label", "jb-v-group");
    group.appendChild(el("span", "jb-v-group-label", "Question"));
    var select = el("select", "jb-v-select");
    examples.forEach(function (name) {
      var opt = el("option", null, name);
      opt.value = name;
      select.appendChild(opt);
    });
    select.addEventListener("change", function () { state.example = select.value; render(); });
    group.appendChild(select);
    return group;
  }

  function syncPressed(group, value) {
    group.querySelectorAll("button").forEach(function (b) {
      b.setAttribute("aria-pressed", String(b.getAttribute("data-value") === value));
    });
  }

  function summaryItem(label, value, cls) {
    var span = el("span", "jb-v-sum-item" + (cls ? " " + cls : ""));
    span.appendChild(el("span", "jb-v-sum-label", label));
    span.appendChild(el("span", "jb-v-sum-value", value));
    return span;
  }

  function renderSummary(run) {
    var bridge = run.bridge + (run.bridge_zh.length ? " (" + run.bridge_zh.join(", ") + ")" : "");
    var response = run.response.replace(/\n/g, NEWLINE_MARK).trim();
    var items = [summaryItem("Prompt", run.prompt), summaryItem("Bridge", bridge)];
    if (run.swap_to) items.push(summaryItem("Wrong bridge", run.swap_to));
    items.push(summaryItem("Expected", run.answers.join(" / ")));
    items.push(summaryItem("Response", "“" + response + "”"));
    items.push(el("span", "jb-v-verdict " + (run.correct ? "is-correct" : "is-incorrect"),
                  run.correct ? CORRECT_MARK : INCORRECT_MARK));
    ui.summary.replaceChildren.apply(ui.summary, items);
  }

  // ---------- heatmap chips and legend ----------

  // The default heatmap token: the run's bridge as a mid-sentence word (" Japan"), else as written
  // ("Japan"), else none. Function declaration, so `state` can use it above.
  function bridgeToken(run) {
    var wanted = [" " + run.bridge, run.bridge];
    for (var i = 0; i < wanted.length; i++) {
      var hit = run.tracked.filter(function (t) { return tokenText(t.id) === wanted[i]; })[0];
      if (hit) return hit.id;
    }
    return null;
  }

  function renderChips(run) {
    if (state.heat !== null && !isTracked(run, state.heat)) state.heat = null;
    var chips = [chip("off", null, "Heatmap off")];
    run.tracked.forEach(function (t) {
      chips.push(chip(cut(chipToken(t.id), CHIP_CHARS), t.id, "Colour cells by the rank of " + chipToken(t.id)));
    });
    ui.chips.replaceChildren.apply(ui.chips, [el("span", "jb-v-group-label", "Rank heatmap")].concat(chips));
  }

  function chip(text, id, title) {
    var b = el("button", "jb-v-chip", text);
    b.type = "button";
    b.title = title;
    b.setAttribute("aria-pressed", String(state.heat === id));
    b.addEventListener("click", function () { state.heat = id; render(); });
    return b;
  }

  function renderLegend() {
    ui.legend.hidden = state.heat === null;
    if (state.heat === null) return;
    var stops = VIRIDIS.slice().reverse().join(", ");
    ui.legendBar.style.background = "linear-gradient(to right, " + stops + ")";
    ui.legendTicks.replaceChildren.apply(ui.legendTicks, LEGEND_TICKS.filter(function (r) {
      return r <= D.meta.vocab_size;
    }).map(function (r) {
      var tick = el("span", "jb-v-tick", tickLabel(r));
      tick.style.left = (100 * rankFraction(r - 1)) + "%";
      return tick;
    }));
    ui.legendTitle.textContent = "Rank of " + chipToken(state.heat) + " (log scale; 1 = top token)";
  }

  // ---------- grid ----------

  function isBand(layer) {
    return layer >= D.meta.band[0] && layer <= D.meta.band[1];
  }

  function headRows(run) {
    var T = run.tokens.length;
    var group = el("tr", "jb-v-parts");
    group.appendChild(el("th", "jb-v-corner"));
    group.appendChild(partCell("prompt", run.n_prompt, "jb-v-part-prompt"));
    if (T > run.n_prompt) group.appendChild(partCell("response", T - run.n_prompt, "jb-v-part-response"));
    var tokens = el("tr", "jb-v-tokens");
    tokens.appendChild(el("th", "jb-v-corner", "layer"));
    run.tokens.forEach(function (id, pos) {
      var th = el("th", "jb-v-col" + positionClass(run, pos));
      th.scope = "col";
      th.title = "position " + pos + ": " + JSON.stringify(tokenText(id));
      th.appendChild(el("span", "jb-v-col-tok", cut(cleanToken(id), CELL_CHARS)));
      th.appendChild(el("span", "jb-v-col-pos", String(pos)));
      tokens.appendChild(th);
    });
    var thead = el("thead");
    thead.append(group, tokens);
    return thead;
  }

  function positionClass(run, pos) {
    if (pos < run.n_prompt) return "";
    return pos === run.n_prompt ? " is-response is-split" : " is-response";
  }

  function partCell(text, span, cls) {
    var th = el("th", "jb-v-part " + cls, text);
    th.colSpan = span;
    return th;
  }

  function bodyRow(run, li) {
    var layer = run.layers[li];
    var tr = el("tr", isBand(layer) ? "is-band" : null);
    if (layer === D.meta.band[1]) tr.classList.add("is-band-top");
    if (layer === D.meta.band[0]) tr.classList.add("is-band-bottom");
    var th = el("th", "jb-v-layer", String(layer));
    th.scope = "row";
    tr.appendChild(th);
    run.tokens.forEach(function (_, pos) {
      var td = el("td", "jb-v-cell" + positionClass(run, pos),
                  cut(cleanToken(topIds(run, pos, li)[0]), CELL_CHARS));
      td.setAttribute("data-pos", pos);
      td.setAttribute("data-li", li);
      tr.appendChild(td);
    });
    return tr;
  }

  // Fixed layout: the column widths come from the <col>s (the first row has a colspan, so it cannot set them).
  function colGroup(run) {
    var cols = el("colgroup");
    cols.appendChild(el("col", "jb-v-axis-col"));
    run.tokens.forEach(function () { cols.appendChild(el("col", "jb-v-pos-col")); });
    return cols;
  }

  function renderGrid(run) {
    var table = el("table", "jb-v-grid");
    table.style.setProperty("--v-n-pos", run.tokens.length);
    table.append(colGroup(run), headRows(run));
    var tbody = el("tbody");
    for (var li = run.layers.length - 1; li >= 0; li--) tbody.appendChild(bodyRow(run, li));
    table.appendChild(tbody);
    ui.scroll.replaceChildren(table);
    ui.table = table;
    paintCells(run);
  }

  function cellAt(pos, li) {
    return ui.table.querySelector('td[data-pos="' + pos + '"][data-li="' + li + '"]');
  }

  function paintCells(run) {
    ui.table.querySelectorAll("td.jb-v-cell").forEach(function (td) {
      var pos = +td.getAttribute("data-pos"), li = +td.getAttribute("data-li");
      var top1 = topIds(run, pos, li)[0];
      td.classList.toggle("is-tracked", state.heat === null && isTracked(run, top1));
      if (state.heat === null) { td.style.background = ""; td.style.color = ""; return; }
      var rgb = rankRgb(trackedRank(run, state.heat, pos, li));
      td.style.background = css(rgb);
      td.style.color = textOn(rgb);
    });
  }

  // ---------- tooltip, selection, translation ----------

  function tokenRows(run, pos, li, asButtons) {
    return topIds(run, pos, li).slice(0, LIST_TOP).map(function (id, k) {
      var row = el(asButtons ? "button" : "li", "jb-v-tok" + (isTracked(run, id) ? " is-tracked" : ""));
      if (asButtons) { row.type = "button"; row.setAttribute("data-id", id); }
      if (D.glosses[String(id)]) row.classList.add("has-gloss");
      row.appendChild(el("span", "jb-v-tok-rank", String(k + 1)));
      row.appendChild(el("span", "jb-v-tok-text", cleanToken(id)));
      return row;
    });
  }

  function rankText(run, pos, li) {         // the heatmap token's display rank (1 = top) at a cell
    return (trackedRank(run, state.heat, pos, li) + 1).toLocaleString("en-US");
  }

  function cellHeading(run, pos, li) {
    return "position " + pos + " (" + cleanToken(run.tokens[pos]) + "), layer " + run.layers[li];
  }

  function showTooltip(run, td, event) {
    var pos = +td.getAttribute("data-pos"), li = +td.getAttribute("data-li");
    var parts = [];
    if (state.heat !== null) {
      parts.push(el("div", "jb-v-tt-rank", chipToken(state.heat) + ": rank " + rankText(run, pos, li)));
    }
    parts.push(el("div", "jb-v-tt-head", cellHeading(run, pos, li)));
    var list = el("ol", "jb-v-tt-list");
    list.append.apply(list, tokenRows(run, pos, li, false));
    parts.push(list);
    ui.tooltip.replaceChildren.apply(ui.tooltip, parts);
    ui.tooltip.hidden = false;
    placeTooltip(event.clientX, event.clientY);
  }

  function placeTooltip(x, y) {
    var w = ui.tooltip.offsetWidth, h = ui.tooltip.offsetHeight;
    var left = x + TOOLTIP_GAP + w > window.innerWidth ? x - TOOLTIP_GAP - w : x + TOOLTIP_GAP;
    var top = Math.min(y + TOOLTIP_GAP, window.innerHeight - h - 4);
    ui.tooltip.style.left = Math.max(4, left) + "px";
    ui.tooltip.style.top = Math.max(4, top) + "px";
  }

  function select(pos, li) {
    state.sel = {pos: pos, li: li};
    renderSelection(currentRun());
    gloss.show(topIds(currentRun(), pos, li)[0]);
  }

  function renderSelection(run) {
    ui.table.querySelectorAll("td.is-selected").forEach(function (td) { td.classList.remove("is-selected"); });
    ui.panel.hidden = state.sel === null;
    if (state.sel === null) return;
    var pos = state.sel.pos, li = state.sel.li;
    cellAt(pos, li).classList.add("is-selected");
    var list = el("div", "jb-v-panel-list");
    list.append.apply(list, tokenRows(run, pos, li, true));
    var head = "Selected: " + cellHeading(run, pos, li);
    if (state.heat !== null) head += "; " + chipToken(state.heat) + " at rank " + rankText(run, pos, li);
    ui.panel.replaceChildren(el("div", "jb-v-panel-head", head), list);
  }

  function onKey(event) {
    var run = currentRun(), sel = state.sel || {pos: 0, li: run.layers.length - 1};
    var moves = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1]};
    if (event.key === "Escape") { state.sel = null; renderSelection(run); gloss.hide(); return; }
    if (!moves[event.key]) return;
    event.preventDefault();
    var pos = Math.min(run.tokens.length - 1, Math.max(0, sel.pos + (state.sel ? moves[event.key][0] : 0)));
    var li = Math.min(run.layers.length - 1, Math.max(0, sel.li + (state.sel ? moves[event.key][1] : 0)));
    select(pos, li);
    cellAt(pos, li).scrollIntoView({block: "nearest", inline: "nearest"});
  }

  function wireGrid() {
    ui.scroll.addEventListener("pointerover", function (e) {
      var td = e.target.closest("td.jb-v-cell");
      if (td) showTooltip(currentRun(), td, e);
    });
    ui.scroll.addEventListener("pointermove", function (e) {
      if (!ui.tooltip.hidden) placeTooltip(e.clientX, e.clientY);
    });
    ui.scroll.addEventListener("pointerout", function (e) {
      if (!e.relatedTarget || !e.relatedTarget.closest || !e.relatedTarget.closest("td.jb-v-cell")) ui.tooltip.hidden = true;
    });
    ui.scroll.addEventListener("click", function (e) {
      var td = e.target.closest("td.jb-v-cell");
      if (td) select(+td.getAttribute("data-pos"), +td.getAttribute("data-li"));
    });
    ui.scroll.addEventListener("keydown", onKey);
    ui.panel.addEventListener("click", function (e) {
      var b = e.target.closest("button[data-id]");
      if (b) gloss.show(+b.getAttribute("data-id"));
    });
  }

  // ---------- layout ----------

  function buildLegend() {
    ui.legend = el("div", "jb-v-legend");
    ui.legendTitle = el("div", "jb-v-legend-title");
    ui.legendBar = el("div", "jb-v-legend-bar");
    ui.legendTicks = el("div", "jb-v-legend-ticks");
    ui.legend.append(ui.legendTitle, ui.legendBar, ui.legendTicks);
  }

  function build() {
    var controls = el("div", "jb-v-controls");
    if (examples.length > 1) controls.appendChild(exampleSelect());
    ui.models = buttonGroup("Model", D.models, "model");
    window.renderMath(ui.models);   // blog/static/math.js: model labels name the model as math (not tokens)
    ui.conditions = buttonGroup("Ablation", D.conditions, "condition");
    controls.append(ui.models, ui.conditions);
    ui.summary = el("div", "jb-v-summary");
    ui.chips = el("div", "jb-v-group jb-v-chips");
    buildLegend();
    ui.scroll = el("div", "jb-v-scroll");
    ui.scroll.tabIndex = 0;
    ui.scroll.setAttribute("aria-label", "J-lens grid; arrow keys move the selected cell");
    var band = el("div", "jb-v-band-key", "Ablation band: layers " + D.meta.band[0] + "–" + D.meta.band[1]);
    ui.panel = el("div", "jb-v-panel");
    ui.tooltip = el("div", "jb-v-tooltip");
    ui.tooltip.hidden = true;
    ui.tooltip.setAttribute("role", "tooltip");
    document.body.appendChild(ui.tooltip);   // fixed-position, outside any transformed ancestor
    app.append(controls, ui.summary, ui.chips, ui.legend, ui.scroll, band, ui.panel);
    wireGrid();
  }

  // The selected cell stays across runs (to compare them) while the new run has that position.
  function keepSelection(run) {
    if (state.sel && (state.sel.pos >= run.tokens.length || state.sel.li >= run.layers.length)) state.sel = null;
  }

  function render() {
    var run = currentRun();
    keepSelection(run);
    syncPressed(ui.models, state.model);
    syncPressed(ui.conditions, state.condition);
    renderSummary(run);
    renderChips(run);
    renderLegend();
    renderGrid(run);
    renderSelection(run);
    ui.tooltip.hidden = true;
  }

  build();
  render();
})();
