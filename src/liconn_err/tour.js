// The tour, shared by the report and the index (report.py and index.py put this file and tour.css into each
// page): a dim page with one part cut out and outlined, and a card saying what that part does. `steps` are
// [selector, title, html]; a selector may name fallbacks, "a || b": the first that is on the page. Parts that are
// not on the page (hidden, or nothing to show) are skipped. `top()` is where the page's sticky header ends.
function makeTour(steps, button, {root = document.body, top = () => 8} = {}) {
  let shown = [], at = -1, els = null;
  const target = sel => {
    for (const one of sel.split(" || ")) {
      const el = document.querySelector(one);
      if (!el || el.closest("[hidden]")) continue;
      const r = el.getBoundingClientRect();
      if (r.width > 0 && r.height > 0) return el;
    }
    return null;
  };
  const start = () => {
    shown = steps.filter(s => target(s[0]));
    if (!shown.length) return;
    if (!els) {
      els = {shade: document.createElement("div"), spot: document.createElement("div"), card: document.createElement("div")};
      els.shade.className = "tour-shade";
      els.spot.className = "tour-spot";
      els.card.className = "tour-card";
      els.card.setAttribute("role", "dialog");
      els.card.setAttribute("aria-labelledby", "tour-title");
      els.shade.addEventListener("click", end);
      els.card.addEventListener("click", ev => {
        const b = ev.target.closest("button[data-tour]");
        if (b) b.dataset.tour === "end" ? end() : go(at + (b.dataset.tour === "next" ? 1 : -1));
      });
      root.append(els.shade, els.spot, els.card);
    }
    for (const el of Object.values(els)) el.hidden = false;
    go(0);
  };
  const go = i => {
    if (i < 0) return;
    if (i >= shown.length) return end();
    at = i;
    const [sel, title, text] = shown[i];
    const el = target(sel);
    if (!el) return go(i + 1);
    const r = el.getBoundingClientRect(), t = top();
    if (r.top < t || r.bottom > innerHeight - 8) {
      const tall = r.height > innerHeight - t - 220;
      el.scrollIntoView({block: tall ? "start" : "center"});
      if (tall) scrollBy(0, -t);
    }
    const last = i === shown.length - 1;
    els.card.innerHTML = `<div class="tour-n">${i + 1} of ${shown.length}</div><h3 id="tour-title">${title}</h3>` +
      `<p>${text}</p><div class="tour-nav"><button type="button" data-tour="back"${i ? "" : " disabled"}>back</button>` +
      `<button type="button" class="primary" data-tour="next">${last ? "done" : "next"}</button>` +
      `<button type="button" class="quiet" data-tour="end">close</button></div>` +
      (i ? "" : '<div class="keys">← → to move, Esc to close</div>');
    place();
    els.card.querySelector('[data-tour="next"]').focus({preventScroll: true});
  };
  const place = () => {
    if (at < 0) return;
    const el = target(shown[at][0]);
    if (!el) return;
    const r = el.getBoundingClientRect(), pad = 6, gap = 12;
    const y0 = Math.max(r.top - pad, 4), y1 = Math.min(r.bottom + pad, innerHeight - 4);
    const x0 = Math.max(r.left - pad, 4), x1 = Math.min(r.right + pad, innerWidth - 4);
    Object.assign(els.spot.style, {top: `${y0}px`, left: `${x0}px`,
      width: `${Math.max(x1 - x0, 0)}px`, height: `${Math.max(y1 - y0, 0)}px`});
    const card = els.card, cw = card.offsetWidth, ch = card.offsetHeight;
    let x = x0, y;
    if (innerHeight - y1 >= ch + gap + 8) y = y1 + gap;  // below
    else if (y0 >= ch + gap + 8) y = y0 - ch - gap;  // above
    else if (x0 >= cw + gap + 8) { x = x0 - cw - gap; y = y0; }  // left of it (the report's viewer, beside the page)
    else if (innerWidth - x1 >= cw + gap + 8) { x = x1 + gap; y = y0; }
    else { x = x0 + 16; y = y1 - ch - 16; }  // over its lower left: it fills the window
    card.style.left = `${Math.min(Math.max(x, 8), innerWidth - cw - 8)}px`;
    card.style.top = `${Math.min(Math.max(y, 8), innerHeight - ch - 8)}px`;
  };
  const end = () => {
    if (at < 0) return;
    at = -1;
    for (const el of Object.values(els)) el.hidden = true;
    button.focus({preventScroll: true});
  };
  button.addEventListener("click", start);
  addEventListener("scroll", place, {passive: true});
  addEventListener("resize", place);
  // While the tour is open its keys come first, and the page's own (n, p, Esc) wait.
  document.addEventListener("keydown", ev => {
    if (at < 0) return;
    if (ev.key === "Escape") { ev.preventDefault(); end(); }
    else if (ev.key === "ArrowRight") { ev.preventDefault(); go(at + 1); }
    else if (ev.key === "ArrowLeft") { ev.preventDefault(); go(at - 1); }
    ev.stopPropagation();
  }, true);
  return {start, end};
}
