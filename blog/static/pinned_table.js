// The pinned results table: a fixed bar at the top of the viewport that shows the state of the section
// being read (rows, series, caption, key, boxes) and colours that state's citations in the text. Without
// this script the table stays in normal flow and citations stay plain.
(function () {
  "use strict";

  var TRIGGER_FRACTION = 0.45;           // a state starts when its element's top passes this viewport fraction
  var STATE_ATTR = "data-table-state";
  var STATES_ID = "jb-table-states";
  var JS_CLASS = "jb-js";                // on <html>: turns the table into the fixed bar
  var BAR_HEIGHT_VAR = "--jb-bar-h";     // CSS variable read by scroll-margin-top
  var SERIES_COUNT_ATTR = "data-series-count";  // lets CSS colour the series when there are several
  var TOGGLE_TEXT = {expanded: "Hide table", collapsed: "Show table"};
  var CITE_SELECTOR = ":is(.jb-cite, .jb-mark)[data-state]";   // numbers / phrases in the text tied to a pinned-table box
  var CITE_ACTIVE = "is-active";                 // on a citation whose state is shown: CSS colours it

  var bar = document.querySelector(".jb-pinned");
  if (!bar) return;
  var states = {};
  var data = JSON.parse(document.getElementById(STATES_ID).textContent);
  data.states.forEach(function (s) { states[s.id] = s; });
  var scroller = bar.querySelector(".jb-scroll");
  var caption = bar.querySelector(".jb-pinned-caption");
  var legend = bar.querySelector(".jb-legend");
  var toggle = bar.querySelector(".jb-pinned-toggle");
  var markers = Array.prototype.slice.call(document.querySelectorAll("[" + STATE_ATTR + "]"));
  var cites = Array.prototype.slice.call(document.querySelectorAll(CITE_SELECTOR));
  var current = null;                    // id of the applied state, or null = bar hidden
  var frame = 0;

  document.documentElement.classList.add(JS_CLASS);
  toggle.hidden = false;

  // The state of the last marker (document order) whose top is above the trigger line; null before the first.
  function activeStateId() {
    var line = window.innerHeight * TRIGGER_FRACTION;
    var id = null;
    markers.forEach(function (el) {
      if (el.getBoundingClientRect().top <= line) id = el.getAttribute(STATE_ATTR);
    });
    return id;
  }

  function showRows(state) {
    bar.querySelectorAll("tbody tr[data-row]").forEach(function (tr) {
      tr.hidden = state.rows.indexOf(tr.getAttribute("data-row")) < 0;
    });
  }

  // Values of the shown series are visible; a separator shows before every shown value but the first.
  function showSeries(state) {
    bar.querySelectorAll("tbody td").forEach(function (td) {
      var seen = false;
      Array.prototype.forEach.call(td.children, function (span) {
        var shown = state.series.indexOf(span.getAttribute("data-series")) >= 0;
        if (span.classList.contains("jb-sep")) { span.hidden = !(shown && seen); return; }
        span.hidden = !shown;
        seen = seen || shown;
      });
    });
  }

  function boxGroups(state) {
    return state.boxes.map(function (box) {
      var elements = [];
      box.rows.forEach(function (row) {
        box.cols.forEach(function (col) {
          box.series.forEach(function (series) {
            var sel = 'tr[data-row="' + row + '"] td[data-col="' + col + '"] .jb-val[data-series="' + series + '"]';
            elements.push(bar.querySelector(sel));
          });
        });
      });
      return {color: box.color, elements: elements};
    });
  }

  // The key on the caption line: the prefix, then each series' name in its colour class, in cell order.
  function showLegend(state) {
    legend.textContent = "";
    legend.hidden = state.legend.length === 0;
    if (legend.hidden) return;
    legend.appendChild(document.createTextNode(data.legend_prefix));
    state.legend.forEach(function (item, i) {
      if (i) legend.appendChild(document.createTextNode(data.legend_separator));
      var key = document.createElement("span");
      key.className = "jb-key jb-series-" + item.color;
      key.textContent = item.label;
      legend.appendChild(key);
    });
  }

  // Colour the citations of the shown state (id null = none).
  function markCitations(id) {
    cites.forEach(function (el) { el.classList.toggle(CITE_ACTIVE, el.getAttribute("data-state") === id); });
  }

  function setBarVisible(visible) {
    bar.classList.toggle("is-active", visible);
    bar.setAttribute("aria-hidden", visible ? "false" : "true");
    bar.inert = !visible;
  }

  function applyState(id) {
    current = id;
    markCitations(id);
    if (id === null) { setBarVisible(false); updateBarHeight(); return; }
    var state = states[id];
    showRows(state);
    showSeries(state);
    bar.setAttribute(SERIES_COUNT_ATTR, String(state.series.length));
    caption.textContent = state.caption;
    window.renderMath(caption);            // blog/static/math.js: the caption may name a model as math
    caption.title = state.caption_plain;   // a tooltip holds no markup: the plain-text twin from the build
    showLegend(state);
    setBarVisible(true);
    redrawBoxes();
    updateBarHeight();
  }

  function redrawBoxes() {
    if (current === null) return;
    window.drawBoxes(scroller, bar.classList.contains("is-collapsed") ? [] : boxGroups(states[current]));
  }

  function updateBarHeight() {
    var height = current === null ? 0 : bar.offsetHeight;
    document.documentElement.style.setProperty(BAR_HEIGHT_VAR, height + "px");
  }

  function update() {
    var id = activeStateId();
    if (id !== current) applyState(id);
  }

  function onScroll() {
    if (frame) return;
    frame = window.requestAnimationFrame(function () { frame = 0; update(); });
  }

  // Re-measure everything (layout changed), then put an anchor target below the bar.
  function refresh(alignHash) {
    update();
    redrawBoxes();
    updateBarHeight();
    if (alignHash && location.hash.length > 1) alignToHash();
  }

  // Jump to the target, let the state (and so the bar height) follow, then jump again so
  // scroll-margin-top uses the new height.
  function alignToHash() {
    var target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
    if (!target) return;
    target.scrollIntoView();
    update();
    target.scrollIntoView();
    update();
  }

  toggle.addEventListener("click", function () {
    var collapsed = bar.classList.toggle("is-collapsed");
    toggle.setAttribute("aria-expanded", collapsed ? "false" : "true");
    toggle.textContent = collapsed ? TOGGLE_TEXT.collapsed : TOGGLE_TEXT.expanded;
    redrawBoxes();
    updateBarHeight();
  });
  window.addEventListener("scroll", onScroll, {passive: true});
  window.addEventListener("resize", function () { refresh(false); });
  window.addEventListener("load", function () { refresh(true); });
  window.addEventListener("hashchange", function () { refresh(true); });
  document.addEventListener("jb:math-rendered", function () { refresh(false); });
  if (document.fonts) document.fonts.ready.then(function () { refresh(true); });
  setBarVisible(false);
  update();
})();
