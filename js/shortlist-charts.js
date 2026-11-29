/* The shortlist at a glance: three figures that sit above the results table.
 *
 *   1. Against the gates. For every metric the cascade put a threshold on,
 *      where the selected designs landed: one dot per design, the range they
 *      span, their median, and the threshold itself with the side that would
 *      have been filtered hatched out. Thresholds are read from funnel.json
 *      (see PipelineData.gates) and a metric whose threshold cannot be read is
 *      drawn without one rather than with an assumed one.
 *   2. Length against score. Every selected design by binder length and the
 *      score it is ranked on, marked with its format's glyph.
 *   3. Who proposed what. Selected designs counted by generator and format.
 *
 * All three are built from campaign.csv as it stands: the metrics, formats and
 * generators shown are whichever ones the file contains, and each figure has a
 * table twin or is a table already.
 */

const ShortlistCharts = (() => {
  const UI = window.PipelineUI;
  const D = window.PipelineData;

  /* Metrics the cascade gates on, in the order the cascade applies them.
   * `unit` scales with the data (an upper bound is chosen from the values and
   * the gate); the others are fractions and run 0 to 1. */
  const METRICS = [
    { column: "scrmsd", label: "Self-consistency RMSD", unit: "Å", digits: 2 },
    { column: "iptm", label: "ipTM", digits: 3 },
    { column: "pae_interaction", label: "Interface PAE", unit: "Å", digits: 2 },
    { column: "ipsae_min", label: "ipSAE after refold", digits: 3 },
  ];

  function median(values) {
    const v = values.slice().sort((a, b) => a - b);
    if (!v.length) return null;
    const mid = Math.floor(v.length / 2);
    return v.length % 2 ? v[mid] : (v[mid - 1] + v[mid]) / 2;
  }

  /** The next round number at or above `v`, from a short ladder of round steps per decade. */
  const LADDER = [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10];
  function niceCeil(v) {
    if (!(v > 0)) return 1;
    const pow = Math.pow(10, Math.floor(Math.log10(v)));
    const f = v / pow - 1e-9;
    return LADDER.find((step) => step >= f) * pow;
  }

  const pctOf = (v, lo, hi) => `${(Math.max(0, Math.min(1, (v - lo) / (hi - lo))) * 100).toFixed(2)}%`;

  /* ---------------- 1. against the gates ---------------- */

  function gateRow(metric, values, gate) {
    const lo = 0;
    const max = Math.max.apply(null, values);
    const min = Math.min.apply(null, values);
    const hi = metric.unit ? niceCeil(Math.max(max, gate ? gate.value * 1.15 : 0) * 1.02) : 1;
    const med = median(values);
    const fmt = (v) => UI.num(v, metric.digits);
    const unit = metric.unit ? ` ${metric.unit}` : "";

    const track = UI.el("div", { class: "gm-track" });
    if (gate) {
      const above = gate.op === ">";
      track.appendChild(UI.el("span", {
        class: "gm-fail",
        style: above
          ? `left:0;width:${pctOf(gate.value, lo, hi)}`
          : `left:${pctOf(gate.value, lo, hi)};right:0`,
        attrs: { "aria-hidden": "true" },
      }));
      track.appendChild(UI.el("span", {
        class: "gm-gate",
        style: `left:${pctOf(gate.value, lo, hi)}`,
        attrs: { "aria-hidden": "true" },
      }, [UI.el("b", { text: `${fmt(gate.value)}${unit}` })]));
    }
    track.appendChild(UI.el("span", {
      class: "gm-range",
      style: `left:${pctOf(min, lo, hi)};width:calc(${pctOf(max, lo, hi)} - ${pctOf(min, lo, hi)})`,
      attrs: { "aria-hidden": "true" },
    }));
    values.forEach((v) => {
      track.appendChild(UI.el("span", { class: "gm-dot", style: `left:${pctOf(v, lo, hi)}`, attrs: { "aria-hidden": "true" } }));
    });
    track.appendChild(UI.el("span", {
      class: "gm-median",
      style: `left:${pctOf(med, lo, hi)}`,
      attrs: { "aria-hidden": "true" },
    }, [UI.el("b", { text: fmt(med) })]));
    track.appendChild(UI.el("span", { class: "gm-end gm-end-lo", text: "0", attrs: { "aria-hidden": "true" } }));
    track.appendChild(UI.el("span", { class: "gm-end gm-end-hi", text: `${hi}${unit}`, attrs: { "aria-hidden": "true" } }));

    /* How close the nearest design came to being filtered, on the passing side. */
    let margin = null, failing = 0;
    if (gate) {
      const slack = values.map((v) => (gate.op === ">" ? v - gate.value : gate.value - v));
      failing = slack.filter((s) => s <= 0).length;
      const inside = slack.filter((s) => s > 0);
      margin = inside.length ? Math.min.apply(null, inside) : null;
    }

    const rule = gate
      ? `must be ${gate.op === ">" ? "above" : "below"} ${fmt(gate.value)}${unit}`
      : "no threshold recorded";
    const id = UI.el("div", { class: "gm-id" }, [
      UI.el("span", { class: "gm-name", text: metric.label }),
      UI.el("span", { class: "gm-rule", text: rule }),
    ]);
    const read = UI.el("div", { class: "gm-read" }, [
      UI.el("span", { class: "gm-span", text: `${fmt(min)} – ${fmt(max)}${unit}` }),
      UI.el("span", {
        class: "gm-margin",
        text: margin == null ? "" : `nearest clears it by ${fmt(margin)}${unit}`,
      }),
    ]);

    const row = UI.el("div", { class: "gm-row", attrs: { tabindex: "0" } }, [id, track, read]);
    UI.attachTooltip(row, () => ({
      title: metric.label,
      rows: [
        { label: UI.plural(values.length, "design with a value", "designs with a value"), value: UI.int(values.length) },
        { label: "lowest", value: `${fmt(min)}${unit}` },
        { label: "median", value: `${fmt(med)}${unit}` },
        { label: "highest", value: `${fmt(max)}${unit}` },
        gate ? { label: `the gate: ${gate.source}`, value: `${gate.op} ${fmt(gate.value)}${unit}` } : null,
        gate && failing ? { label: "on the filtered side of it", value: UI.int(failing) } : null,
      ].filter(Boolean),
    }));
    return { row, table: [metric.label, gate ? `${gate.op} ${fmt(gate.value)}${unit}` : UI.MISSING,
      UI.int(values.length), `${fmt(min)}${unit}`, `${fmt(med)}${unit}`, `${fmt(max)}${unit}`,
      margin == null ? UI.MISSING : `${fmt(margin)}${unit}`] };
  }

  /**
   * @param {HTMLElement} containerEl
   * @param {Array} rows    campaign.csv rows
   * @param {Object} funnel funnel.json
   */
  function renderGates(containerEl, rows, funnel) {
    UI.clear(containerEl);
    const gates = D.gates(funnel);
    const built = [];
    METRICS.forEach((metric) => {
      const values = rows.map((r) => D.n(r, metric.column)).filter((v) => v != null);
      if (values.length) built.push(gateRow(metric, values, gates[metric.column] || null));
    });
    if (!built.length) {
      containerEl.appendChild(UI.el("p", {
        class: "empty-note",
        text: "This campaign's CSV carries none of the gated metrics, so there is nothing to place against the gates.",
      }));
      return;
    }

    const key = (cls, text) => UI.el("span", { class: "legend-item" }, [
      UI.el("span", { class: `legend-key ${cls}`, attrs: { "aria-hidden": "true" } }),
      UI.el("span", { text }),
    ]);
    containerEl.appendChild(UI.el("div", { class: "chart-legend" }, [
      key("key-gm-dot", "one selected design"),
      key("key-gm-range", "the range they span"),
      key("key-gm-median", "their median"),
      key("key-gate", "the gate"),
      key("key-gm-fail", "what the gate filters out"),
    ]));

    const chart = UI.el("div", { class: "gm" });
    built.forEach((b) => chart.appendChild(b.row));
    containerEl.appendChild(chart);
    containerEl.appendChild(UI.el("p", {
      class: "chart-caption",
      text: `Each row has its own scale. All ${UI.int(rows.length)} selected `
        + `${UI.plural(rows.length, "design")} cleared every gate; the figure shows by how much. `
        + "Thresholds are read from funnel.json.",
    }));
    containerEl.appendChild(UI.tableView(
      "Show the gated metrics as a table",
      [{ label: "Metric" }, { label: "Gate", numeric: true }, { label: "Designs", numeric: true },
        { label: "Lowest", numeric: true }, { label: "Median", numeric: true }, { label: "Highest", numeric: true },
        { label: "Nearest clears by", numeric: true }],
      built.map((b) => b.table),
      { rowHeader: true, caption: "The selected designs against each gate the cascade applied." }
    ));
  }

  /* ---------------- 2. length against score ---------------- */

  function renderLengthScore(containerEl, rows) {
    UI.clear(containerEl);
    const points = rows
      .map((r) => ({ row: r, x: D.n(r, "length"), y: D.n(r, "ipsae_consensus") }))
      .filter((p) => p.x != null && p.y != null);
    if (points.length < 2) {
      containerEl.appendChild(UI.el("p", {
        class: "empty-note",
        text: "Fewer than two designs carry both a length and a ranked score, so there is nothing to plot.",
      }));
      return;
    }
    const xs = points.map((p) => p.x), ys = points.map((p) => p.y);
    const xHi = niceCeil(Math.max.apply(null, xs) * 1.04);
    /* The score axis is cropped to the tenths around the data: these are
     * positions, not bars, so there is no length to distort. */
    const yLo = Math.floor(Math.min.apply(null, ys) * 10 - 0.5) / 10;
    const yHi = Math.min(1, Math.ceil(Math.max.apply(null, ys) * 10 + 0.5) / 10);

    const formats = Array.from(new Set(points.map((p) => p.row.binder_format || "unknown"))).sort();
    const legend = UI.el("div", { class: "chart-legend" });
    formats.forEach((fmt) => {
      const inFmt = points.filter((p) => (p.row.binder_format || "unknown") === fmt);
      const lens = inFmt.map((p) => p.x);
      legend.appendChild(UI.el("span", { class: "legend-item" }, [
        UI.glyph(ResultsTable.formatGlyph(fmt)),
        UI.el("span", {
          text: `${fmt}: ${UI.int(inFmt.length)} · ${UI.int(Math.min.apply(null, lens))}`
            + `–${UI.int(Math.max.apply(null, lens))} aa`,
        }),
      ]));
    });
    containerEl.appendChild(legend);

    const plot = UI.el("div", { class: "sc-plot" });
    const yTicks = [];
    for (let t = yLo; t <= yHi + 1e-9; t += 0.1) yTicks.push(Math.round(t * 10) / 10);
    yTicks.forEach((t) => {
      plot.appendChild(UI.el("span", {
        class: "sc-ytick",
        style: `bottom:${pctOf(t, yLo, yHi)}`,
        text: t.toFixed(1),
        attrs: { "aria-hidden": "true" },
      }));
    });
    const xStep = niceCeil(xHi / 6);
    for (let t = 0; t <= xHi + 1e-9; t += xStep) {
      plot.appendChild(UI.el("span", {
        class: "sc-xtick",
        style: `left:${pctOf(t, 0, xHi)}`,
        text: UI.int(t),
        attrs: { "aria-hidden": "true" },
      }));
    }
    const field = UI.el("div", { class: "sc-field" });
    points.forEach((p) => {
      const r = p.row;
      const mark = UI.el("span", {
        class: "sc-mark",
        style: `left:${pctOf(p.x, 0, xHi)};bottom:${pctOf(p.y, yLo, yHi)}`,
        attrs: { tabindex: "0" },
      }, [UI.glyph(ResultsTable.formatGlyph(r.binder_format))]);
      UI.attachTooltip(mark, () => ({
        title: r.design_id || "design",
        rows: [
          { label: "length (aa)", value: UI.int(p.x) },
          { label: "ipsae_consensus (the ranked number)", value: UI.num(p.y, 3) },
          { label: "format / generator", value: `${r.binder_format || UI.MISSING} / ${r.generator || UI.MISSING}` },
          { label: "rank", value: r.rank || UI.MISSING },
        ],
      }));
      field.appendChild(mark);
    });
    plot.appendChild(field);
    plot.appendChild(UI.el("span", { class: "sc-ylabel", text: "ipsae_consensus", attrs: { "aria-hidden": "true" } }));
    plot.appendChild(UI.el("span", { class: "sc-xlabel", text: "binder length, residues", attrs: { "aria-hidden": "true" } }));
    containerEl.appendChild(plot);

    containerEl.appendChild(UI.el("p", {
      class: "chart-caption",
      text: `The mark is the design's format. Lengths run ${UI.int(Math.min.apply(null, xs))} to `
        + `${UI.int(Math.max.apply(null, xs))} residues. Score axis cropped to ${yLo.toFixed(1)}–${yHi.toFixed(1)}.`,
    }));
  }

  /* ---------------- 3. who proposed what ---------------- */

  function renderComposition(containerEl, rows) {
    UI.clear(containerEl);
    const generators = Array.from(new Set(rows.map((r) => r.generator || "unknown"))).sort();
    const formats = Array.from(new Set(rows.map((r) => r.binder_format || "unknown"))).sort();
    if (!rows.length) {
      containerEl.appendChild(UI.el("p", {
        class: "empty-note",
        text: "No designs were selected in this campaign, so there is nothing to count.",
      }));
      return;
    }
    const count = (g, f) => rows.filter((r) => (r.generator || "unknown") === g && (r.binder_format || "unknown") === f).length;
    const max = Math.max.apply(null, generators.map((g) => Math.max.apply(null, formats.map((f) => count(g, f)))).concat([1]));

    const table = UI.el("table", { class: "mx" });
    table.appendChild(UI.el("caption", { class: "visually-hidden", text: "Selected designs by generator and binder format" }));
    const head = UI.el("tr", {}, [UI.el("td")]);
    formats.forEach((f) => head.appendChild(UI.el("th", { attrs: { scope: "col" } }, [ResultsTable.formatMark(f)])));
    head.appendChild(UI.el("th", { class: "mx-total", text: "all", attrs: { scope: "col" } }));
    table.appendChild(UI.el("thead", {}, [head]));

    const body = UI.el("tbody");
    generators.forEach((g) => {
      const tr = UI.el("tr", {}, [UI.el("th", { text: g, attrs: { scope: "row" } })]);
      let total = 0;
      formats.forEach((f) => {
        const c = count(g, f);
        total += c;
        /* area, not side, carries the count */
        const side = c ? Math.max(Math.sqrt(c / max) * 100, 12) : 0;
        tr.appendChild(UI.el("td", { class: c ? "mx-cell" : "mx-cell is-zero" }, [
          UI.el("span", { class: "mx-box", attrs: { "aria-hidden": "true" } }, [
            UI.el("span", { class: "mx-square", style: `width:${side.toFixed(1)}%;height:${side.toFixed(1)}%` }),
          ]),
          UI.el("span", { class: "mx-count", text: UI.int(c) }),
        ]));
      });
      tr.appendChild(UI.el("td", { class: "mx-total", text: UI.int(total) }));
      body.appendChild(tr);
    });
    const foot = UI.el("tr", { class: "mx-foot" }, [UI.el("th", { text: "all", attrs: { scope: "row" } })]);
    formats.forEach((f) => {
      foot.appendChild(UI.el("td", { class: "mx-total", text: UI.int(rows.filter((r) => (r.binder_format || "unknown") === f).length) }));
    });
    foot.appendChild(UI.el("td", { class: "mx-total", text: UI.int(rows.length) }));
    body.appendChild(foot);
    table.appendChild(body);
    containerEl.appendChild(table);

    containerEl.appendChild(UI.el("p", {
      class: "chart-caption",
      text: "Selected designs by generator and format. Each square's area is its count.",
    }));
  }

  return { renderGates, renderLengthScore, renderComposition };
})();

window.ShortlistCharts = ShortlistCharts;
