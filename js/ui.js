/* Small DOM / formatting / tooltip helpers shared by every panel.
 *
 * Rule for this whole site: data values reach the DOM as text nodes, never as
 * interpolated HTML. Design ids, sequences, rationale strings and selection
 * reasons all come from a CSV the pipeline wrote, so they are treated as
 * untrusted input.
 */

const PipelineUI = (() => {
  /* ---------------- DOM ---------------- */

  function el(tag, opts, children) {
    const node = document.createElement(tag);
    const o = opts || {};
    if (o.class) node.className = o.class;
    if (o.text != null) node.textContent = String(o.text);
    if (o.style) node.setAttribute("style", o.style);
    if (o.attrs) {
      Object.keys(o.attrs).forEach((k) => {
        const v = o.attrs[k];
        if (v != null && v !== false) node.setAttribute(k, String(v));
      });
    }
    (children || []).forEach((c) => {
      if (c == null) return;
      node.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
    });
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
    return node;
  }

  function svg(tag, attrs) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.keys(attrs || {}).forEach((k) => node.setAttribute(k, String(attrs[k])));
    return node;
  }

  /**
   * One icon from the page's own line-drawn glyph set (the <symbol> sprite at
   * the top of index.html). No stock icon font, no second request: the whole
   * set is a few hundred bytes of inline SVG and inherits currentColor.
   */
  function glyph(id, cls) {
    const node = svg("svg", { class: cls ? `glyph ${cls}` : "glyph", "aria-hidden": "true", focusable: "false" });
    const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    use.setAttribute("href", `#g-${id}`);
    node.appendChild(use);
    return node;
  }

  function reducedMotion() {
    try {
      return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    } catch (_) {
      return false;
    }
  }

  /* ---------------- numbers ----------------
   * Formatting only. Nothing here derives a value that is not already in the
   * data; a missing value prints as an en dash rather than as a zero.
   */

  const MISSING = "–";

  function isMissing(v) {
    return v == null || v === "" || (typeof v === "number" && !isFinite(v));
  }

  function num(v, digits) {
    if (isMissing(v)) return MISSING;
    const f = typeof v === "number" ? v : parseFloat(v);
    if (!isFinite(f)) return MISSING;
    return f.toFixed(digits == null ? 3 : digits);
  }

  function int(v) {
    if (isMissing(v)) return MISSING;
    const f = typeof v === "number" ? v : parseFloat(v);
    if (!isFinite(f)) return MISSING;
    return Math.round(f).toLocaleString("en-GB");
  }

  function pct(v, digits) {
    if (isMissing(v)) return MISSING;
    const f = typeof v === "number" ? v : parseFloat(v);
    if (!isFinite(f)) return MISSING;
    return `${(f * 100).toFixed(digits == null ? 1 : digits)}%`;
  }

  function plural(n, one, many) {
    return n === 1 ? one : (many || one + "s");
  }

  /* ---------------- tooltip ----------------
   * One floating readout, shared by every chart. Shown on pointer hover and on
   * keyboard focus, and never the only route to a value: each chart also ships
   * a table view.
   */

  let tip = null;

  function ensureTip() {
    if (tip) return tip;
    tip = el("div", { class: "tooltip", attrs: { role: "status", "aria-live": "off", hidden: "hidden" } });
    document.body.appendChild(tip);
    return tip;
  }

  function renderTip(rows, title) {
    const t = ensureTip();
    clear(t);
    if (title) t.appendChild(el("div", { class: "tt-title", text: title }));
    rows.forEach((r) => {
      if (!r) return;
      const row = el("div", { class: "tt-row" });
      if (r.key) {
        row.appendChild(el("span", {
          class: "tt-key",
          style: `background:${r.key}`,
          attrs: { "aria-hidden": "true" },
        }));
      }
      row.appendChild(el("span", { class: "tt-value", text: r.value }));
      row.appendChild(el("span", { class: "tt-label", text: r.label }));
      t.appendChild(row);
    });
    return t;
  }

  function placeTip(anchorRect) {
    const t = ensureTip();
    t.hidden = false;
    const r = t.getBoundingClientRect();
    const margin = 10;
    let left = anchorRect.left + anchorRect.width / 2 - r.width / 2;
    left = Math.max(margin, Math.min(left, window.innerWidth - r.width - margin));
    let top = anchorRect.top - r.height - 8;
    if (top < margin) top = anchorRect.bottom + 8;
    t.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
  }

  function hideTip() {
    if (tip) tip.hidden = true;
  }

  /**
   * Attach the shared tooltip to a mark. `contentFn()` returns
   * `{ title, rows: [{label, value, key?}] }`. The same text is written to the
   * mark's aria-label so assistive tech and keyboard users get the readout
   * without hovering.
   */
  function attachTooltip(node, contentFn) {
    const show = () => {
      const c = contentFn();
      renderTip(c.rows || [], c.title);
      placeTip(node.getBoundingClientRect());
    };
    node.addEventListener("pointerenter", show);
    node.addEventListener("focus", show);
    node.addEventListener("pointerleave", hideTip);
    node.addEventListener("blur", hideTip);
    const c = contentFn();
    const label = [c.title]
      .concat((c.rows || []).map((r) => `${r.label}: ${r.value}`))
      .filter(Boolean)
      .join(". ");
    node.setAttribute("aria-label", label);
    return node;
  }

  /* ---------------- table view ----------------
   * The WCAG-clean twin of every chart on the page. Collapsed by default,
   * expanded by one click, and built from exactly the values the chart drew.
   */

  function tableView(summaryText, columns, rows, opts) {
    const o = opts || {};
    const details = el("details", { class: "table-view" });
    details.appendChild(el("summary", { text: summaryText }));
    const table = el("table", { class: "data-table" });
    if (o.caption) table.appendChild(el("caption", { text: o.caption }));
    const thead = el("thead");
    const htr = el("tr");
    columns.forEach((c) => {
      htr.appendChild(el("th", {
        text: c.label,
        class: c.numeric ? "cell-num" : null,
        attrs: { scope: "col" },
      }));
    });
    thead.appendChild(htr);
    table.appendChild(thead);
    const tbody = el("tbody");
    rows.forEach((r) => {
      const tr = el("tr");
      columns.forEach((c, i) => {
        const v = r[i];
        const cell = el(i === 0 && o.rowHeader ? "th" : "td", {
          text: v == null ? MISSING : String(v),
          class: c.numeric ? "cell-num" : null,
          attrs: i === 0 && o.rowHeader ? { scope: "row" } : null,
        });
        tr.appendChild(cell);
      });
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    const scroll = el("div", { class: "table-scroll" }, [table]);
    details.appendChild(scroll);
    return details;
  }

  /* ---------------- misc ---------------- */

  function cssVar(name, fallback) {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v || fallback;
  }

  /** Reveal elements once they scroll into view. Motion is opt-out-aware. */
  function revealOnScroll(nodes) {
    const list = Array.from(nodes);
    if (reducedMotion() || typeof IntersectionObserver === "undefined") {
      list.forEach((n) => n.classList.add("is-revealed"));
      return;
    }
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (e.isIntersecting) {
          e.target.classList.add("is-revealed");
          io.unobserve(e.target);
        }
      });
    }, { rootMargin: "0px 0px -8% 0px", threshold: 0.12 });
    list.forEach((n) => {
      n.classList.add("reveal");
      io.observe(n);
    });
  }

  return {
    el, clear, svg, glyph, reducedMotion, cssVar, revealOnScroll,
    num, int, pct, plural, isMissing, MISSING,
    attachTooltip, hideTip, tableView,
  };
})();

window.PipelineUI = PipelineUI;
