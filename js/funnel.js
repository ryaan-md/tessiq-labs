/* The narrowing, drawn as a survival curve.
 *
 * Thousands of candidates enter and a few dozen leave. The figure is one
 * line: how many candidates are still in play after each stage of the
 * cascade, on a linear scale from zero, with the area under it filled. The
 * line holds level across each stage and eases down between them, so its
 * height over a stage is exactly that stage's surviving count and nothing is
 * interpolated that the pipeline did not record.
 *
 * What each stage removed is drawn twice: as a vertical accent mark between
 * two stages whose length is the number removed on the same scale, and as the
 * number itself beside it. Late stages remove few candidates in absolute
 * terms, so their marks are short -- which is the honest picture -- and every
 * exact count is printed under the stage either way.
 */

const FunnelChart = (() => {
  const UI = window.PipelineUI;

  const LABELS = {
    generated: "Generated",
    spec_compliance: "Spec compliance",
    dedupe: "Deduplicate",
    sequence_qc: "Sequence QC",
    self_consistency: "Self-consistency",
    interface_confidence: "Interface confidence",
    ipsae_threshold: "ipSAE gate",
    diversity_select: "Diversity selection",
  };

  const HEIGHT = 360;            /* px, plot only */
  const TOP = 54;                /* room above the entry level for its label */
  const BOTTOM = 30;             /* room under the baseline for the stage index */
  const COMPACT_BELOW = 104;     /* px per stage under which the legend becomes a list */

  function label(name) {
    return LABELS[name] || String(name).replace(/_/g, " ");
  }

  const pad2 = (i) => String(i + 1).padStart(2, "0");

  function text(x, y, cls, content, anchor) {
    const node = UI.svg("text", { x: x.toFixed(1), y: y.toFixed(1), class: cls, "text-anchor": anchor || "middle" });
    node.textContent = content;
    return node;
  }

  /** The plot itself, at the pixel width it will be shown at, so type is never scaled. */
  function plot(stages, width, compact) {
    const n = stages.length;
    const entry = Math.max.apply(null, stages.map((s) => Math.max(s.n_in, s.n_out)).concat([1]));
    const cw = width / n;
    const base = HEIGHT - BOTTOM;
    const y = (count) => base - (count / entry) * (base - TOP);
    const x = (i) => (i + 0.5) * cw;
    const hold = cw * 0.2;         /* half the level stretch over each stage */

    const svg = UI.svg("svg", {
      class: compact ? "nw-svg is-compact" : "nw-svg",
      width: width.toFixed(0),
      height: HEIGHT,
      viewBox: `0 0 ${width.toFixed(0)} ${HEIGHT}`,
      "aria-hidden": "true",
      focusable: "false",
    });

    const defs = UI.svg("defs", {});
    const grad = UI.svg("linearGradient", { id: "nw-fill", x1: 0, y1: 0, x2: 0, y2: 1 });
    grad.appendChild(UI.svg("stop", { offset: "0%", class: "nw-stop-a" }));
    grad.appendChild(UI.svg("stop", { offset: "100%", class: "nw-stop-b" }));
    defs.appendChild(grad);
    svg.appendChild(defs);

    /* scale: zero, half and all of the entry count */
    [0, 0.5, 1].forEach((f) => {
      const gy = y(entry * f);
      svg.appendChild(UI.svg("line", { x1: 0, x2: width, y1: gy.toFixed(1), y2: gy.toFixed(1), class: f ? "nw-grid" : "nw-base" }));
      if (f) svg.appendChild(text(width - 2, gy - 6, "nw-scale", f === 1 ? `${UI.int(entry)} entered` : "half of them", "end"));
    });

    /* the line: level over each stage, eased between them */
    let d = `M0,${y(stages[0].n_in).toFixed(2)}`;
    stages.forEach((s, i) => {
      const level = y(s.n_out).toFixed(2);
      if (i === 0) {
        if (s.n_in !== s.n_out) {
          d += ` C${(x(0) - hold) * 0.5},${y(s.n_in).toFixed(2)} ${(x(0) - hold) * 0.5},${level} ${(x(0) - hold).toFixed(2)},${level}`;
        }
      } else {
        const from = x(i - 1) + hold, to = x(i) - hold, mid = (from + to) / 2;
        d += ` C${mid.toFixed(2)},${y(stages[i - 1].n_out).toFixed(2)} ${mid.toFixed(2)},${level} ${to.toFixed(2)},${level}`;
      }
      d += ` H${(i === n - 1 ? width : x(i) + hold).toFixed(2)}`;
    });
    const group = UI.svg("g", { class: "nw-plot" });
    group.appendChild(UI.svg("path", { d: `${d} V${base} H0 Z`, class: "nw-area", fill: "url(#nw-fill)" }));
    group.appendChild(UI.svg("path", { d, class: "nw-line", pathLength: 1 }));
    svg.appendChild(group);

    const marks = UI.svg("g", { class: "nw-marks" });
    stages.forEach((s, i) => {
      const px = x(i), py = y(s.n_out);
      marks.appendChild(UI.svg("line", { x1: px.toFixed(1), x2: px.toFixed(1), y1: py.toFixed(1), y2: base, class: "nw-stem" }));

      /* what this stage removed: a mark as long as the number, and the number */
      if (i > 0 && s.n_dropped > 0) {
        const mx = i * cw, top = y(stages[i - 1].n_out), bottom = py;
        marks.appendChild(UI.svg("line", { x1: mx.toFixed(1), x2: mx.toFixed(1), y1: top.toFixed(1), y2: bottom.toFixed(1), class: "nw-drop-mark" }));
        marks.appendChild(UI.svg("line", { x1: (mx - 4).toFixed(1), x2: (mx + 4).toFixed(1), y1: top.toFixed(1), y2: top.toFixed(1), class: "nw-drop-mark" }));
        marks.appendChild(UI.svg("line", { x1: (mx - 4).toFixed(1), x2: (mx + 4).toFixed(1), y1: bottom.toFixed(1), y2: bottom.toFixed(1), class: "nw-drop-mark" }));
        if (!compact) {
          /* beside the mark when it is long enough to hold a label, above it when not */
          const tall = bottom - top > 26;
          marks.appendChild(text(mx + (tall ? 8 : 0), tall ? (top + bottom) / 2 + 4 : top - 9,
            "nw-drop-label", `\u2212${UI.int(s.n_dropped)}`, tall ? "start" : "middle"));
        }
      }

      marks.appendChild(UI.svg("circle", { cx: px.toFixed(1), cy: py.toFixed(1), r: 4.5, class: "nw-dot" }));
      marks.appendChild(text(px, py - 14, "nw-count", UI.int(s.n_out)));
      marks.appendChild(text(px, base + 20, "nw-index", pad2(i)));
    });
    svg.appendChild(marks);
    return svg;
  }

  function legend(stages, compact) {
    const entry = stages[0].n_in || 0;
    const list = UI.el("ol", { class: compact ? "nw-stages is-compact" : "nw-stages" });
    list.style.setProperty("--n", String(stages.length));
    stages.forEach((s, i) => {
      const li = UI.el("li", { class: "nw-stage", attrs: { tabindex: "0" } }, [
        UI.el("span", { class: "nw-idx", text: pad2(i), attrs: { "aria-hidden": "true" } }),
        UI.el("span", { class: "nw-name", text: label(s.name) }),
        UI.el("span", { class: "nw-why", text: s.rationale || "" }),
        UI.el("span", { class: "nw-nums" }, [
          UI.el("span", { class: "nw-left", text: `${UI.int(s.n_out)} left` }),
          s.n_dropped > 0
            ? UI.el("span", { class: "nw-removed", text: `\u2212${UI.int(s.n_dropped)} removed` })
            : UI.el("span", { class: "nw-removed is-none", text: "none removed" }),
        ]),
      ]);
      UI.attachTooltip(li, () => ({
        title: label(s.name),
        rows: [
          { label: "entered this stage", value: UI.int(s.n_in) },
          { label: "removed by it", value: UI.int(s.n_dropped) },
          { label: "still in play", value: UI.int(s.n_out) },
          { label: "of everything generated", value: entry > 0 ? UI.pct(s.n_out / entry) : UI.MISSING },
        ],
      }));
      list.appendChild(li);
    });
    return list;
  }

  /**
   * @param {HTMLElement} containerEl
   * @param {Array} stages funnel.json's `funnel` array, in pipeline order
   */
  function render(containerEl, stages) {
    UI.clear(containerEl);
    if (!stages || !stages.length) {
      containerEl.appendChild(UI.el("p", { class: "empty-note", text: "This campaign recorded no filter stages." }));
      return;
    }
    const figure = UI.el("div", { class: "nw" });
    containerEl.appendChild(figure);

    let drawn = -1;
    const draw = () => {
      const width = Math.floor(figure.getBoundingClientRect().width);
      if (width < 40 || width === drawn) return;
      drawn = width;
      const compact = width / stages.length < COMPACT_BELOW;
      UI.clear(figure);
      figure.appendChild(plot(stages, width, compact));
      figure.appendChild(legend(stages, compact));
    };
    draw();
    if (typeof ResizeObserver !== "undefined") new ResizeObserver(draw).observe(figure);
  }

  /** One sentence of arithmetic over the same stage counts. */
  function summarize(stages, finalCount) {
    if (!stages || !stages.length) return "";
    const entry = stages[0].n_in;
    const dropped = entry - finalCount;
    const share = entry > 0 ? UI.pct(finalCount / entry) : UI.MISSING;
    const nFilters = stages.length - 1;
    return `${UI.int(entry)} candidates entered this campaign and ${UI.int(finalCount)} came out (${share}). `
      + `${UI.int(dropped)} were removed across ${nFilters} ${UI.plural(nFilters, "filter stage")}.`;
  }

  /** The WCAG-clean twin of the curve. */
  function tableView(stages) {
    const entry = stages.length ? stages[0].n_in : 0;
    const columns = [
      { label: "Stage" },
      { label: "What it checks" },
      { label: "In", numeric: true },
      { label: "Out", numeric: true },
      { label: "Dropped", numeric: true },
      { label: "Share of entry", numeric: true },
    ];
    const rows = stages.map((s) => [
      label(s.name),
      s.rationale || UI.MISSING,
      UI.int(s.n_in),
      UI.int(s.n_out),
      UI.int(s.n_dropped),
      entry > 0 ? UI.pct(s.n_out / entry) : UI.MISSING,
    ]);
    return UI.tableView("Show the narrowing as a table", columns, rows, {
      rowHeader: true,
      caption: "Every stage of the filter cascade, exactly as recorded in funnel.json.",
    });
  }

  return { render, summarize, tableView, label };
})();

window.FunnelChart = FunnelChart;
