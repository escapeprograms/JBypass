// Outline boxes around groups of table cells. One mechanism for the pinned table (redrawn per state by
// pinned_table.js) and the static tables (drawn here from their data-boxes attribute).
(function () {
  "use strict";

  var PAD_X = 1;                         // px between the outlined elements and the box edge, sideways
  var PAD_Y = 2;                         // and above / below
  var STATIC_TABLES = "table[data-boxes]";

  // Remove `container`'s old boxes, then add one absolutely positioned, pointer-events-none outline per
  // group ({color, elements}) around the union rect of its elements, in the container's coordinates.
  function drawBoxes(container, groups) {
    container.querySelectorAll(":scope > .jb-box").forEach(function (box) { box.remove(); });
    var origin = container.getBoundingClientRect();
    var dx = container.scrollLeft - origin.left - container.clientLeft;
    var dy = container.scrollTop - origin.top - container.clientTop;
    groups.forEach(function (group) {
      var rect = unionRect(group.elements);
      var box = document.createElement("div");
      box.className = "jb-box jb-box-" + group.color;
      box.style.left = (rect.left + dx - PAD_X) + "px";
      box.style.top = (rect.top + dy - PAD_Y) + "px";
      box.style.width = (rect.right - rect.left + 2 * PAD_X) + "px";
      box.style.height = (rect.bottom - rect.top + 2 * PAD_Y) + "px";
      container.appendChild(box);
    });
  }

  function unionRect(elements) {
    var rects = elements.map(function (el) { return el.getBoundingClientRect(); });
    return {
      left: Math.min.apply(null, rects.map(function (r) { return r.left; })),
      top: Math.min.apply(null, rects.map(function (r) { return r.top; })),
      right: Math.max.apply(null, rects.map(function (r) { return r.right; })),
      bottom: Math.max.apply(null, rects.map(function (r) { return r.bottom; }))
    };
  }

  // Static tables: data-boxes = [{color, rows: [first, last], cols: [first, last]}] over the body.
  function drawStaticTable(table) {
    var body = table.tBodies[0];
    var groups = JSON.parse(table.getAttribute("data-boxes")).map(function (spec) {
      var elements = [];
      for (var r = spec.rows[0]; r <= spec.rows[1]; r++) {
        for (var c = spec.cols[0]; c <= spec.cols[1]; c++) elements.push(body.rows[r].cells[c]);
      }
      return {color: spec.color, elements: elements};
    });
    drawBoxes(table.parentElement, groups);
  }

  function drawStaticTables() {
    document.querySelectorAll(STATIC_TABLES).forEach(drawStaticTable);
  }

  window.drawBoxes = drawBoxes;
  window.addEventListener("load", drawStaticTables);
  window.addEventListener("resize", drawStaticTables);
  document.addEventListener("jb:math-rendered", drawStaticTables);
  if (document.fonts) document.fonts.ready.then(drawStaticTables);
})();
