// window.renderMath(element): render the \( \) / \[ \] math inside `element` with KaTeX's auto-render, with
// the page's one set of options. Called on the article once (page.html) and wherever a script sets text
// that may hold math: the pinned table's caption (pinned_table.js) and the viewer's model buttons (viewer.js).
(function () {
  "use strict";

  var OPTIONS = {
    delimiters: [
      {left: "\\[", right: "\\]", display: true},
      {left: "\\(", right: "\\)", display: false}
    ],
    ignoredClasses: ["jb-viewer"],   // token text in the viewer is data, never math
    throwOnError: true
  };

  window.renderMath = function (element) {
    window.renderMathInElement(element, OPTIONS);
  };
})();
