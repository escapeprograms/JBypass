// TODO(debt): depends on jlens page internals at the pinned commit (selectors below, and the synchronous render inside its grid click handler); tests/test_viz.py has a contract test.
// Click-to-translate wiring for the jlens slice page. Injected by viz.page.with_glosses after the
// page's own scripts and after gloss_box.js (which defines JBGloss, the box itself); reads its
// data from <script id="jb-gloss-data"> (shape: viz/gloss.py) and mounts the box in .jlens-page.
// It only listens: it never stops, cancels or re-dispatches a click, so jlens's pin toggling
// and selection behave exactly as before.
(() => {
  'use strict';
  const DATA = JSON.parse(document.getElementById('jb-gloss-data').textContent);
  const { show } = JBGloss.create(DATA.glosses, document.querySelector('.jlens-page'));

  // Token id of a clicked list cell, pinned chip or prompt-strip token; undefined otherwise.
  // A chip's x unpins (no translation). Prompt-strip spans have class "token"; the un-sliced
  // prefix spans are "token-prefix", so the index matches context_ids (sliced at ctx_offset).
  function listTokenId(target) {
    if (target.closest('.chip-x')) return undefined;
    const cell = target.closest('.token-cell, .pinned-chip');
    if (cell) return +cell.dataset.tid;
    const span = target.closest('#tokens span.token');
    if (!span) return undefined;
    return DATA.context_ids[[...document.querySelectorAll('#tokens span.token')].indexOf(span)];
  }

  // Capture phase: jlens stops propagation on list cells, so a bubbling listener never sees them.
  document.addEventListener('click', e => {
    if (!(e.target instanceof Element)) return;
    const tid = listTokenId(e.target);
    if (tid !== undefined) show(tid);
  }, true);

  // Grid (a canvas inside #hm-wrap), bubble phase: jlens's #hm-wrap handler has already run
  // synchronously (select the cell, pinToken -> render), so the active By Layer row now shows
  // that cell's top tokens and its first cell is the cell's top-1 (the token drawn in the grid).
  // jlens shows .hm-hover only while the pointer is over a cell, so axis/empty clicks (which
  // change nothing) are ignored instead of re-showing the previous selection.
  document.addEventListener('click', e => {
    if (!(e.target instanceof Element) || !e.target.closest('#hm-wrap')) return;
    const hover = document.querySelector('#hm-wrap .hm-hover');
    if (!hover || hover.style.display !== 'block') return;
    const cell = document.querySelector('#byLayer .token-row.active-row .token-cell');
    if (cell) show(+cell.dataset.tid);
  });
})();
