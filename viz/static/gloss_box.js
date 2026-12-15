// Click-to-translate box, independent of any particular page. Defines window.JBGloss:
//   JBGloss.create(glosses, mount) -> { show(tid), hide() }
// `glosses` is the {"<token id>": {text, segments}} map (shape: viz/gloss.py); `mount` is the
// element the box is appended to. Each create call owns its own box, built on the first show.
// show(tid) of an id with no gloss hides the box. The DOM is built with textContent only.
// Styles: viz/static/gloss.css.
(() => {
  'use strict';
  const NO_ENTRY = 'no dictionary entry';
  const NOT_CHINESE = 'no dictionary entry (CC-CEDICT covers Chinese only)';
  const CREDIT = 'CC-CEDICT · CC BY-SA 4.0';

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
  }

  function create(glosses, mount) {
    let box = null;

    function buildBox() {
      const root = el('div', 'jb-gloss');
      root.hidden = true;
      const close = el('button', 'jb-gloss-close', '×');
      close.type = 'button';
      close.title = 'close';
      close.addEventListener('click', hide);
      root.append(close, el('div', 'jb-gloss-body'), el('div', 'jb-gloss-foot', CREDIT));
      mount.appendChild(root);
      return root;
    }

    function hide() {
      if (box) box.hidden = true;
    }

    function show(tid) {
      const gloss = glosses[String(tid)];
      if (!gloss) { hide(); return; }   // English, punctuation, undecodable: nothing to translate
      box = box || buildBox();
      const body = box.querySelector('.jb-gloss-body');
      body.replaceChildren(el('div', 'jb-gloss-token', gloss.text), ...segmentNodes(gloss.segments));
      box.hidden = false;
      body.scrollTop = 0;
    }

    return { show, hide };
  }

  function segmentNodes(segments) {
    if (!segments.some(s => s.entries.length)) return [el('div', 'jb-gloss-none', NOT_CHINESE)];
    return segments.map(segmentNode);
  }

  function segmentNode(seg) {
    const node = el('div', 'jb-gloss-seg');
    node.appendChild(el('div', 'jb-gloss-word', seg.word));
    if (!seg.entries.length) node.appendChild(el('div', 'jb-gloss-none', NO_ENTRY));
    seg.entries.forEach(entry => node.appendChild(entryNode(entry)));
    return node;
  }

  function entryNode(entry) {
    const node = el('div', 'jb-gloss-entry');
    node.appendChild(el('div', 'jb-gloss-reading', entry.reading));
    const senses = el('ol', 'jb-gloss-senses');
    entry.senses.forEach(sense => senses.appendChild(el('li', null, sense)));
    node.appendChild(senses);
    return node;
  }

  window.JBGloss = { create };
})();
