/* What the ranking actually rests on, shown rather than asserted.
 *
 * Every design is ranked on one number, ipsae_min: ipSAE recomputed after a
 * Boltz-2 refold. ipSAE is asymmetric -- it is read binder-to-target and
 * target-to-binder, and the two readings differ -- and ipsae_min is the lower
 * of them. Both readings are in the CSV on every real run
 * (ipsae_binder_to_target, ipsae_target_to_binder), so each design is drawn as
 * the number it is ranked on plus a bar out to its other reading: how much of
 * that score depends on which way the interface was read.
 *
 * That bar is NOT a second opinion. The CSV also has room for a second,
 * differently-trained predictor's score (esmfold2_ipsae_min), and this chart
 * once drew a bar to it. No RELEASED BoltzGen computes that column
 * (docs/TOOL_FACTS.md -- all 28 release artifacts of all 14 published versions
 * scanned for "esm", zero hits), so it is empty on every real row,
 * ipsae_consensus equals ipsae_min, and the ranking rests on one predictor.
 * If a campaign ever does carry that score it is drawn as its own dot and
 * counted in the tiles; while it is absent the chart says so once, in a tile,
 * and never fills one in or describes the ranking as two predictors agreeing.
 */

const SecondOpinion = (() => {
  const UI = window.PipelineUI;
  const D = window.PipelineData;

  const MAX_ROWS = 12;           /* the chart shows the top slice; the table has all of them */
  const RANKED = "ipsae_min — the ranked number";
  const OTHER = "its other direction";
  const NATIVE = "Second predictor — esmfold2_ipsae_min";
  const TICKS = [0, 0.2, 0.4, 0.6, 0.8, 1.0];

  function median(values) {
    const v = values.filter((x) => x != null && isFinite(x)).slice().sort((a, b) => a - b);
    if (!v.length) return null;
    const mid = Math.floor(v.length / 2);
    return v.length % 2 ? v[mid] : (v[mid - 1] + v[mid]) / 2;
  }

  function pair(row) {
    const held = D.n(row, "ipsae_min");
    const native = D.n(row, "esmfold2_ipsae_min");
    const consensus = D.n(row, "ipsae_consensus");
    const disagreement = D.n(row, "ipsae_disagreement");
    const b2t = D.n(row, "ipsae_binder_to_target");
    const t2b = D.n(row, "ipsae_target_to_binder");
    const both = b2t != null && t2b != null;
    return {
      row,
      held,
      native,
      consensus,
      disagreement,
      b2t,
      t2b,
      /* the two readings of the one score, low and high */
      dirLo: both ? Math.min(b2t, t2b) : null,
      dirHi: both ? Math.max(b2t, t2b) : null,
      gap: both ? Math.abs(b2t - t2b) : null,
      ranked: consensus != null ? consensus : held != null ? held : native,
      complete: held != null && native != null,
    };
  }

  /* ---------------- headline tiles ---------------- */

  function tiles(pairs) {
    const complete = pairs.filter((p) => p.complete);
    const gaps = pairs.map((p) => p.gap).filter((g) => g != null);
    const out = [
      {
        value: UI.int(pairs.filter((p) => p.held != null).length),
        label: "designs ranked on ipsae_min, the one predictor this ranking rests on",
      },
      complete.length
        ? {
            value: `${UI.int(complete.filter((p) => p.native < p.held).length)} of ${UI.int(complete.length)}`,
            label: "designs where a second predictor was the less convinced of the two",
          }
        : {
            value: `0 of ${UI.int(pairs.length)}`,
            label: "designs carrying a second predictor's score — no released BoltzGen computes one",
          },
    ];
    if (gaps.length) {
      out.push({
        value: UI.num(median(gaps), 3),
        label: "median gap between the score's two directions",
      });
    }
    const grid = UI.el("div", { class: "stat-grid" });
    out.forEach((t) => {
      grid.appendChild(UI.el("div", { class: "stat-tile" }, [
        UI.el("span", { class: "stat-value", text: t.value }),
        UI.el("span", { class: "stat-label", text: t.label }),
      ]));
    });
    return grid;
  }

  /* ---------------- the chart ---------------- */

  function legend(gate, hasBars, hasNative) {
    const items = [{ cls: "key-held", text: RANKED }];
    if (hasBars) items.push({ cls: "key-db-bar", text: `${OTHER} (ipSAE is read both ways)` });
    if (hasNative) items.push({ cls: "key-native", text: NATIVE });
    const box = UI.el("div", { class: "chart-legend" });
    items.forEach((it) => {
      box.appendChild(UI.el("span", { class: "legend-item" }, [
        UI.el("span", { class: `legend-key ${it.cls}`, attrs: { "aria-hidden": "true" } }),
        UI.el("span", { text: it.text }),
      ]));
    });
    if (gate) {
      box.appendChild(UI.el("span", { class: "legend-item" }, [
        UI.el("span", { class: "legend-key key-gate", attrs: { "aria-hidden": "true" } }),
        UI.el("span", { text: `ipSAE gate at ${UI.num(gate.value, 2)}` }),
      ]));
    }
    return box;
  }

  const at = (v) => `${(Math.max(0, Math.min(1, v)) * 100).toFixed(2)}%`;

  function dot(value, cls) {
    return UI.el("span", { class: `db-dot ${cls}`, style: `left:${at(value)}`, attrs: { "aria-hidden": "true" } });
  }

  function row(p) {
    const r = p.row;
    const track = UI.el("div", { class: "db-track" });

    /* the bar: from one reading of the score to the other, capped at both ends */
    if (p.dirHi != null && p.dirHi > p.dirLo) {
      track.appendChild(UI.el("span", {
        class: "db-link",
        style: `left:${at(p.dirLo)};width:calc(${at(p.dirHi)} - ${at(p.dirLo)})`,
        attrs: { "aria-hidden": "true" },
      }));
      track.appendChild(UI.el("span", { class: "db-cap", style: `left:${at(p.dirHi)}`, attrs: { "aria-hidden": "true" } }));
    }
    if (p.native != null) track.appendChild(dot(p.native, "db-native"));
    if (p.held != null) track.appendChild(dot(p.held, "db-held"));

    /* One direct label per row: the number the design is actually ranked on.
     * It sits just left of its dot, unless the value is so low that there is
     * no room there. */
    if (p.ranked != null) {
      const low = p.ranked < 0.2;
      track.appendChild(UI.el("span", {
        class: `db-value ${low ? "db-value-right" : "db-value-left"}`,
        style: low ? `left:${at(p.ranked)}` : `right:calc(100% - ${at(p.ranked)})`,
        text: UI.num(p.ranked, 3),
      }));
    }

    const id = UI.el("div", { class: "db-id" }, [
      UI.el("span", { class: "db-rank", text: `#${r.rank}` }),
      UI.el("span", { class: "db-name", text: r.design_id || UI.MISSING, attrs: { title: r.design_id || "" } }),
    ]);

    const node = UI.el("div", { class: "db-row", attrs: { tabindex: "0" } }, [id, track]);
    UI.attachTooltip(node, () => ({
      title: r.design_id || "design",
      rows: [
        { label: RANKED, value: UI.num(p.held, 3), key: "var(--db-held)" },
        { label: "binder → target", value: UI.num(p.b2t, 3) },
        { label: "target → binder", value: UI.num(p.t2b, 3) },
        p.native != null ? { label: NATIVE, value: UI.num(p.native, 3), key: "var(--db-native)" } : null,
        { label: "format / generator", value: `${r.binder_format || UI.MISSING} / ${r.generator || UI.MISSING}` },
      ].filter(Boolean),
    }));
    return node;
  }

  function axis(gate) {
    const ax = UI.el("div", { class: "db-axis" });
    TICKS.forEach((t) => {
      ax.appendChild(UI.el("span", {
        class: "db-tick",
        style: `left:${(t * 100).toFixed(2)}%`,
        text: t.toFixed(1),
      }));
    });
    if (gate) {
      ax.appendChild(UI.el("span", {
        class: "db-tick db-tick-gate",
        style: `left:${(gate.value * 100).toFixed(2)}%`,
        text: UI.num(gate.value, 2),
      }));
    }
    return ax;
  }

  /**
   * @param {HTMLElement} containerEl
   * @param {Array} rows   campaign.csv rows
   * @param {Object} funnel funnel.json
   */
  function render(containerEl, rows, funnel) {
    UI.clear(containerEl);
    const gate = D.ipsaeGate(funnel);
    const pairs = rows.map(pair);

    containerEl.appendChild(UI.el("h4", {
      class: "sub-head",
      text: "Each design's interface score (ipSAE_min), in rank order",
    }));

    const scored = pairs
      .filter((p) => p.ranked != null)
      .sort((a, b) => b.ranked - a.ranked);

    if (!scored.length) {
      containerEl.appendChild(UI.el("p", {
        class: "empty-note",
        text: "This campaign's CSV carries no interface-confidence scores, so there is nothing to draw.",
      }));
      return;
    }

    const shown = scored.slice(0, MAX_ROWS);
    const hasBars = shown.some((p) => p.dirHi != null && p.dirHi > p.dirLo);
    const hasNative = shown.some((p) => p.native != null);
    const plot = UI.el("div", { class: "dumbbell" });
    const grid = UI.el("div", { class: "db-grid", attrs: { "aria-hidden": "true" } });
    if (gate) {
      grid.appendChild(UI.el("span", {
        class: "db-gate",
        style: `left:${(gate.value * 100).toFixed(2)}%`,
      }));
    }
    plot.appendChild(grid);
    shown.forEach((p) => plot.appendChild(row(p)));
    plot.appendChild(axis(gate));

    containerEl.appendChild(legend(gate, hasBars, hasNative));
    containerEl.appendChild(plot);
    containerEl.appendChild(UI.el("p", {
      class: "chart-caption",
      text: (shown.length < scored.length
        ? `The ${shown.length} highest-ranked of ${scored.length} selected designs. `
        : `All ${shown.length} selected designs, in rank order. `)
        + (hasBars
          ? "Each bar runs from the ranked number to the same refold's ipSAE read the other way: "
            + "a spread within one predictor, not agreement between two. "
          : "")
        + (gate ? `Gate: "${gate.source}".` : "No ipSAE gate is recorded in a form this page can read."),
    }));

    const columns = [
      { label: "Design" },
      { label: "Rank", numeric: true },
      { label: "ipsae_min", numeric: true },
      { label: "ipsae_binder_to_target", numeric: true },
      { label: "ipsae_target_to_binder", numeric: true },
      { label: "esmfold2_ipsae_min", numeric: true },
      { label: "ipsae_consensus", numeric: true },
    ];
    const tableRows = scored.map((p) => [
      p.row.design_id || UI.MISSING,
      p.row.rank,
      UI.num(p.held, 4),
      UI.num(p.b2t, 4),
      UI.num(p.t2b, 4),
      UI.num(p.native, 4),
      UI.num(p.consensus, 4),
    ]);
    containerEl.appendChild(UI.tableView(
      "Show the score columns as a table",
      columns,
      tableRows,
      { rowHeader: true, caption: "Every selected design's interface-confidence columns, straight from campaign.csv. An empty esmfold2_ipsae_min is the real state of the column, not a gap in this page." }
    ));
  }

  return { render };
})();

window.SecondOpinion = SecondOpinion;
