/* Why the final set is clustered rather than top-ranked.
 *
 * The claim is easy to state and hard to feel: a straight top-50-by-score cut
 * tends to return one near-identical sequence family fifty times. This panel
 * makes it felt in three steps, and keeps the illustration and the
 * measurements strictly apart:
 *
 *   1. A diagram of the mechanism. No numbers in it, and it says so.
 *   2. What this campaign actually measured -- cluster counts and the pairwise
 *      identity distribution, read from funnel.json; the same distribution on
 *      both sides of the diversity stage; and the selected set family by
 *      family, from campaign.csv.
 *   3. The concrete instance: the closest pair of sequences that survived into
 *      the final set, with the positions at which they differ. The identity is
 *      recomputed in the browser from the two committed sequences and then
 *      cross-checked against the number the pipeline recorded, so the page
 *      cannot quietly disagree with its own data.
 */

const DiversityPanel = (() => {
  const UI = window.PipelineUI;
  const D = window.PipelineData;

  /* ---------------- 1. the mechanism, as a diagram ----------------
   * Fixed patterns, written out by hand. These are not data and carry no
   * numbers: each row stands for one design, each cell for one position in it.
   */
  const ILLUSTRATION = {
    collapsed: [
      "1011001110100110",
      "1011001110100110",
      "1011001110100111",
      "1011001110100110",
      "1011001010100110",
      "1011001110100110",
      "1011101110100110",
      "1011001110100110",
    ],
    diverse: [
      "1011001110100110",
      "0100110011011001",
      "1110010100011010",
      "0011101001100101",
      "1001011010110010",
      "0110100101001101",
      "1101001011010010",
      "0010110100101101",
    ],
  };

  function strips(pattern, kind) {
    const box = UI.el("div", { class: `strip-stack strip-${kind}`, attrs: { "aria-hidden": "true" } });
    pattern.forEach((line) => {
      const row = UI.el("div", { class: "strip-row" });
      line.split("").forEach((c) => {
        row.appendChild(UI.el("span", { class: c === "1" ? "strip-cell on" : "strip-cell" }));
      });
      box.appendChild(row);
    });
    return box;
  }

  function panel(title, blurb, pattern, kind) {
    return UI.el("figure", { class: "illus-panel" }, [
      UI.el("h4", { text: title }),
      strips(pattern, kind),
      UI.el("figcaption", { text: blurb }),
    ]);
  }

  function renderIllustration(containerEl) {
    UI.clear(containerEl);
    containerEl.appendChild(UI.el("p", { class: "illus-chip" }, [
      UI.el("span", { class: "chip", text: "Diagram" }),
      UI.el("span", {
        text: "Illustration of the mechanism, not this campaign's data. "
          + "Row: one design on a shortlist. Cell: one position in its sequence.",
      }),
    ]));
    const grid = UI.el("div", { class: "illus-grid" }, [
      panel(
        "Take the top N by score",
        "One family sweeps the ranking: variations on a single binding mode. The columns line up because the sequences barely differ.",
        ILLUSTRATION.collapsed,
        "collapsed"
      ),
      panel(
        "Cluster first, then take the best of each",
        "Each family collapses to its strongest member, so the same budget buys independent shots on goal.",
        ILLUSTRATION.diverse,
        "diverse"
      ),
    ]);
    containerEl.appendChild(grid);
  }

  /* ---------------- 2. what this campaign measured ---------------- */

  function renderStats(containerEl, funnel) {
    UI.clear(containerEl);
    const d = funnel.diversity_final;
    if (!d) {
      containerEl.appendChild(UI.el("p", {
        class: "empty-note",
        text: "This campaign recorded no diversity report, so there is nothing to show here.",
      }));
      return;
    }
    const tiles = [
      [UI.int(d.n_sequences), "designs in the final set"],
      [UI.int(d.n_clusters), "sequence families (clusters)"],
      [UI.int(d.largest_cluster), "designs in the largest family"],
      [UI.num(d.mean_pairwise_identity, 3), "mean pairwise identity"],
      [UI.num(d.max_pairwise_identity, 3), "closest pair in the set"],
      [
        d.length_range ? `${UI.int(d.length_range[0])}–${UI.int(d.length_range[1])}` : UI.MISSING,
        "length range (aa)",
      ],
    ];
    const grid = UI.el("div", { class: "stat-grid" });
    tiles.forEach(([value, label]) => {
      grid.appendChild(UI.el("div", { class: "stat-tile" }, [
        UI.el("span", { class: "stat-value", text: value }),
        UI.el("span", { class: "stat-label", text: label }),
      ]));
    });
    containerEl.appendChild(grid);

    if (d.per_format_counts) {
      const legend = UI.el("p", { class: "format-legend" });
      Object.keys(d.per_format_counts).forEach((fmt) => {
        legend.appendChild(UI.el("span", { class: "legend-item" }, [
          UI.glyph(ResultsTable.formatGlyph(fmt)),
          UI.el("span", { text: `${fmt}: ${UI.int(d.per_format_counts[fmt])}` }),
        ]));
      });
      containerEl.appendChild(legend);
    }
  }

  /* ---------------- the identity distribution ---------------- */

  function renderHistogram(containerEl, funnel) {
    UI.clear(containerEl);
    const d = funnel.diversity_final;
    if (!d || !d.identity_histogram) return;
    const entries = Object.keys(d.identity_histogram).map((k) => [k, d.identity_histogram[k]]);
    const counts = entries.map(([, v]) => v);
    const total = counts.reduce((a, b) => a + b, 0);
    const max = Math.max.apply(null, counts.concat([1]));

    /* Which buckets are the near-duplicates: those whose lower bound is at or
     * above 0.8. The bound comes from the bucket label itself, so a different
     * bucketing still works. */
    const nearIdx = [];
    entries.forEach(([bucket], i) => {
      const lower = parseFloat(String(bucket).split("-")[0]);
      if (isFinite(lower) && lower >= 0.8) nearIdx.push(i);
    });
    const nearCount = nearIdx.reduce((a, i) => a + entries[i][1], 0);

    const chart = UI.el("div", { class: "hist" });
    const axis = UI.el("div", { class: "hist-axis", attrs: { "aria-hidden": "true" } }, [
      UI.el("span", { text: UI.int(max) }),
      UI.el("span", { text: UI.int(Math.round(max / 2)) }),
      UI.el("span", { text: "0" }),
    ]);
    const plot = UI.el("div", { class: "hist-plot" });

    entries.forEach(([bucket, count], i) => {
      const col = UI.el("div", { class: "hist-col", attrs: { tabindex: "0" } });
      const bar = UI.el("span", {
        class: `hist-bar${nearIdx.indexOf(i) >= 0 ? " is-near" : ""}`,
        style: `height:${count > 0 ? Math.max((count / max) * 100, 2) : 0}%`,
        attrs: { "aria-hidden": "true" },
      });
      col.appendChild(bar);
      col.appendChild(UI.el("span", { class: "hist-tick", text: bucket }));
      UI.attachTooltip(col, () => ({
        title: `Identity ${bucket}`,
        rows: [
          { label: UI.plural(count, "pair of designs", "pairs of designs"), value: UI.int(count) },
          { label: "of all pairs in the final set", value: total ? UI.pct(count / total) : UI.MISSING },
        ],
      }));
      plot.appendChild(col);
    });

    chart.appendChild(axis);
    chart.appendChild(plot);
    containerEl.appendChild(chart);

    if (nearCount > 0 && nearIdx.length) {
      const first = nearIdx[0];
      const span = nearIdx.length;
      const n = entries.length;
      containerEl.appendChild(UI.el("p", {
        class: "hist-annotation",
        style: `--from:${((first / n) * 100).toFixed(2)}%;--span:${((span / n) * 100).toFixed(2)}%`,
      }, [
        UI.el("span", { class: "hist-bracket", attrs: { "aria-hidden": "true" } }),
        UI.el("span", {
          class: "hist-annotation-text",
          text: `${UI.int(nearCount)} ${UI.plural(nearCount, "pair", "pairs")} at 80% identity or above: `
            + "near-duplicates that the per-cluster cap limits rather than eliminates.",
        }),
      ]));
    }

    const columns = [
      { label: "Pairwise identity" },
      { label: "Pairs of designs", numeric: true },
      { label: "Share of all pairs", numeric: true },
    ];
    containerEl.appendChild(UI.tableView(
      "Show the identity distribution as a table",
      columns,
      entries.map(([bucket, count]) => [bucket, UI.int(count), total ? UI.pct(count / total) : UI.MISSING]),
      { rowHeader: true, caption: "Pairwise sequence identity across the final set, from funnel.json's diversity report." }
    ));
  }

  /* ---------------- before and after the diversity stage ----------------
   * funnel.json carries the same diversity report twice: for the pool that
   * reached the diversity stage and for the set that left it. Drawn as shares
   * of all pairs, the two can be laid over each other whatever their sizes.
   */

  function shares(report) {
    const hist = report && report.identity_histogram;
    if (!hist) return null;
    const buckets = Object.keys(hist);
    const total = buckets.reduce((a, k) => a + hist[k], 0);
    if (!total) return null;
    const lower = (k) => parseFloat(String(k).split("-")[0]);
    return {
      buckets,
      values: buckets.map((k) => hist[k] / total),
      near: buckets.reduce((a, k) => a + (lower(k) >= 0.8 ? hist[k] : 0), 0) / total,
      firstNear: buckets.findIndex((k) => lower(k) >= 0.8),
    };
  }

  function renderBeforeAfter(containerEl, funnel) {
    UI.clear(containerEl);
    const before = funnel.diversity_before, after = funnel.diversity_final;
    const sb = shares(before), sa = shares(after);
    if (!sb || !sa || sb.buckets.join("|") !== sa.buckets.join("|")) {
      containerEl.appendChild(UI.el("p", {
        class: "empty-note",
        text: "A before and after needs a diversity report with at least one pair of designs on each side of "
          + "the diversity stage, and this campaign does not have that, so there is nothing to compare.",
      }));
      return;
    }

    const arrow = (a, b) => `${a} \u2192 ${b}`;
    const tiles = [
      [arrow(UI.int(before.n_sequences), UI.int(after.n_sequences)), "designs, before and after"],
      [arrow(UI.int(before.largest_cluster), UI.int(after.largest_cluster)), "designs in the largest family"],
      [arrow(UI.num(before.mean_pairwise_identity, 3), UI.num(after.mean_pairwise_identity, 3)), "mean pairwise identity"],
      [arrow(UI.pct(sb.near, 1), UI.pct(sa.near, 1)), "of all pairs at 80% identity or above"],
    ];
    const grid = UI.el("div", { class: "stat-grid" });
    tiles.forEach(([value, label]) => {
      grid.appendChild(UI.el("div", { class: "stat-tile" }, [
        UI.el("span", { class: "stat-value", text: value }),
        UI.el("span", { class: "stat-label", text: label }),
      ]));
    });
    containerEl.appendChild(grid);

    const key = (cls, text) => UI.el("span", { class: "legend-item" }, [
      UI.el("span", { class: `legend-key ${cls}`, attrs: { "aria-hidden": "true" } }),
      UI.el("span", { text }),
    ]);
    containerEl.appendChild(UI.el("div", { class: "chart-legend" }, [
      key("key-ba-before", `reached the diversity stage (${UI.int(before.n_sequences)} designs)`),
      key("key-ba-after", `left it (${UI.int(after.n_sequences)} designs)`),
      sb.firstNear >= 0 ? key("key-ba-near", "near-duplicate pairs: 80% identity or above") : null,
    ]));

    const figure = UI.el("div", { class: "ba" });
    containerEl.appendChild(figure);
    const n = sb.buckets.length;
    /* Most pairs in any set are unrelated, so on a linear axis the first
     * bucket is the whole picture and the near-duplicates are a flat line.
     * The share axis is logarithmic, from the decade under the smallest share
     * present up to 100%; a bucket with no pairs at all has no place on a log
     * axis and sits in its own band underneath, marked "none". */
    const positive = sb.values.concat(sa.values).filter((v) => v > 0);
    const floor = Math.max(-5, Math.floor(Math.log10(Math.min.apply(null, positive)) - 1e-9));
    const decades = [];
    for (let e = floor; e <= 0; e++) decades.push(e);
    const H = 280, T = 16, B = 34, L = 46, NONE = 26;

    let drawn = -1;
    const draw = () => {
      const width = Math.floor(figure.getBoundingClientRect().width);
      if (width < 60 || width === drawn) return;
      drawn = width;
      UI.clear(figure);
      const svg = UI.svg("svg", { class: "ba-svg", width, height: H, viewBox: `0 0 ${width} ${H}`, "aria-hidden": "true", focusable: "false" });
      const cw = (width - L) / n;
      const x = (i) => L + (i + 0.5) * cw;
      const bottom = H - B - NONE;         /* where the log axis ends */
      const none = H - B - NONE / 2 + 4;   /* the middle of the "none" band */
      const y = (v) => (v > 0 ? T + ((0 - Math.log10(v)) / (0 - floor)) * (bottom - T) : none);
      const label = (px, py, cls, content, anchor) => {
        const t = UI.svg("text", { x: px.toFixed(1), y: py.toFixed(1), class: cls, "text-anchor": anchor || "middle" });
        t.textContent = content;
        svg.appendChild(t);
      };
      if (sb.firstNear >= 0) {
        svg.appendChild(UI.svg("rect", {
          x: (L + sb.firstNear * cw).toFixed(1), y: T, width: (width - L - sb.firstNear * cw).toFixed(1),
          height: H - B - T, class: "ba-near",
        }));
      }
      decades.forEach((e) => {
        const gy = y(Math.pow(10, e));
        svg.appendChild(UI.svg("line", { x1: L, x2: width, y1: gy.toFixed(1), y2: gy.toFixed(1), class: "nw-grid" }));
        label(L - 8, gy + 3, "ba-tick", e >= -2 ? `${Math.pow(10, e + 2)}%` : `${Math.pow(10, e + 2).toFixed(-e - 2)}%`, "end");
      });
      svg.appendChild(UI.svg("line", { x1: L, x2: width, y1: bottom + 5, y2: bottom + 5, class: "nw-base" }));
      svg.appendChild(UI.svg("line", { x1: L, x2: width, y1: H - B, y2: H - B, class: "nw-base" }));
      label(L - 8, none + 3, "ba-tick", "none", "end");
      sb.buckets.forEach((b, i) => label(x(i), H - B + 16, "ba-tick", String(b).split("-")[0]));
      label(L + (width - L) / 2, H - 2, "ba-axis", "pairwise sequence identity");
      /* the line only joins buckets that have pairs in them */
      const path = (values) => {
        let d = "", pen = false;
        values.forEach((v, i) => {
          if (v > 0) { d += `${pen ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)} `; pen = true; } else pen = false;
        });
        return d;
      };
      svg.appendChild(UI.svg("path", { d: path(sb.values), class: "ba-line ba-before" }));
      svg.appendChild(UI.svg("path", { d: path(sa.values), class: "ba-line ba-after" }));
      sb.values.forEach((v, i) => svg.appendChild(UI.svg("circle", { cx: (x(i) - (v > 0 ? 0 : 5)).toFixed(1), cy: y(v).toFixed(1), r: 3.5, class: "ba-dot ba-before" })));
      sa.values.forEach((v, i) => svg.appendChild(UI.svg("circle", { cx: (x(i) + (v > 0 ? 0 : 5)).toFixed(1), cy: y(v).toFixed(1), r: 3.5, class: "ba-dot ba-after" })));
      figure.appendChild(svg);
    };
    draw();
    if (typeof ResizeObserver !== "undefined") new ResizeObserver(draw).observe(figure);

    const same = before.n_sequences === after.n_sequences && sb.values.every((v, i) => Math.abs(v - sa.values[i]) < 1e-12);
    containerEl.appendChild(UI.el("p", {
      class: "chart-caption",
      text: "Share of all pairs of designs at each level of sequence identity, before and after the "
        + "diversity stage, on a logarithmic axis so the rare near-duplicate pairs stay legible. "
        + (same
          ? "In this campaign the stage removed nothing, so the two lines are the same line."
          : "Where the first line stands above the second, the stage took those pairs out."),
    }));
    containerEl.appendChild(UI.tableView(
      "Show both distributions as a table",
      [{ label: "Pairwise identity" }, { label: "Share of pairs before", numeric: true }, { label: "Share of pairs after", numeric: true }],
      sb.buckets.map((bucket, i) => [bucket, UI.pct(sb.values[i], 1), UI.pct(sa.values[i], 1)]),
      { rowHeader: true, caption: "Pairwise sequence identity before and after the diversity stage, from funnel.json." }
    ));
  }

  /* ---------------- family by family ----------------
   * The selected set grouped by cluster_id: each family's members on the
   * ranked score, with the member that was kept as the best of its family
   * told apart from the ones added afterwards.
   */

  const MAX_FAMILIES = 12;
  const BEST = "top_of_cluster";
  const TICKS = [0, 0.2, 0.4, 0.6, 0.8, 1.0];

  function renderFamilies(containerEl, rows, funnel) {
    UI.clear(containerEl);
    const families = [];
    D.clustersOf(rows).forEach((members, id) => {
      const scored = members
        .map((r) => ({ row: r, value: D.n(r, "ipsae_consensus") }))
        .filter((m) => m.value != null)
        .sort((a, b) => b.value - a.value);
      if (scored.length) families.push({ id, members: scored, best: scored[0].value, low: scored[scored.length - 1].value });
    });
    if (!families.length) {
      containerEl.appendChild(UI.el("p", {
        class: "empty-note",
        text: "No selected design carries both a cluster and a ranked score, so there are no families to draw.",
      }));
      return;
    }
    families.sort((a, b) => b.best - a.best);
    const gate = D.ipsaeGate(funnel);
    const others = Array.from(new Set(rows.map((r) => r.selection_reason).filter((v) => v && v !== BEST))).sort();
    const pct = (v) => `${(v * 100).toFixed(2)}%`;

    const key = (cls, text) => UI.el("span", { class: "legend-item" }, [
      UI.el("span", { class: `legend-key ${cls}`, attrs: { "aria-hidden": "true" } }),
      UI.el("span", { text }),
    ]);
    containerEl.appendChild(UI.el("div", { class: "chart-legend" }, [
      key("key-held", `kept as the best of its family (${BEST})`),
      others.length ? key("key-native", `kept afterwards (${others.join(", ")})`) : null,
      gate ? key("key-gate", `ipSAE gate at ${UI.num(gate.value, 2)}`) : null,
    ]));

    const shown = families.slice(0, MAX_FAMILIES);
    const plot = UI.el("div", { class: "dumbbell" });
    const grid = UI.el("div", { class: "db-grid", attrs: { "aria-hidden": "true" } });
    if (gate) grid.appendChild(UI.el("span", { class: "db-gate", style: `left:${pct(gate.value)}` }));
    plot.appendChild(grid);

    shown.forEach((f) => {
      const track = UI.el("div", { class: "db-track" });
      if (f.best > f.low) {
        track.appendChild(UI.el("span", {
          class: "db-link", style: `left:${pct(f.low)};width:${pct(f.best - f.low)}`, attrs: { "aria-hidden": "true" },
        }));
      }
      f.members.slice().reverse().forEach((m) => {
        track.appendChild(UI.el("span", {
          class: `db-dot ${m.row.selection_reason === BEST ? "db-held" : "db-native"}`,
          style: `left:${pct(m.value)}`,
          attrs: { "aria-hidden": "true" },
        }));
      });
      /* the family's best, printed beside its best -- on the far side of the
       * dot from the rest of the family, unless that would run off the track */
      const roomRight = f.best < 0.9;
      track.appendChild(UI.el("span", {
        class: `db-value ${roomRight ? "db-value-right" : "db-value-left"}`,
        style: roomRight ? `left:${pct(f.best)}` : `right:${pct(1 - f.low)}`,
        text: UI.num(f.best, 3),
      }));
      const fmts = Array.from(new Set(f.members.map((m) => m.row.binder_format).filter(Boolean)));
      const id = UI.el("div", { class: "db-id" }, [
        UI.el("span", { class: "db-rank", text: `\u00d7${f.members.length}` }),
        UI.el("span", { class: "db-name", text: `family ${f.id} \u00b7 ${fmts.join(", ") || UI.MISSING}` }),
      ]);
      const node = UI.el("div", { class: "db-row", attrs: { tabindex: "0" } }, [id, track]);
      UI.attachTooltip(node, () => ({
        title: `Family ${f.id}`,
        rows: f.members.map((m) => ({
          label: `${m.row.design_id || "design"} \u00b7 ${m.row.selection_reason || UI.MISSING}`,
          value: UI.num(m.value, 3),
          key: m.row.selection_reason === BEST ? "var(--db-held)" : "var(--db-native)",
        })),
      }));
      plot.appendChild(node);
    });

    const axis = UI.el("div", { class: "db-axis" });
    TICKS.forEach((t) => axis.appendChild(UI.el("span", { class: "db-tick", style: `left:${pct(t)}`, text: t.toFixed(1) })));
    if (gate) axis.appendChild(UI.el("span", { class: "db-tick db-tick-gate", style: `left:${pct(gate.value)}`, text: UI.num(gate.value, 2) }));
    plot.appendChild(axis);
    containerEl.appendChild(plot);

    const multi = families.filter((f) => f.members.length > 1).length;
    containerEl.appendChild(UI.el("p", {
      class: "chart-caption",
      text: (shown.length < families.length
        ? `The ${shown.length} highest-scoring of ${families.length} families in the selected set`
        : `All ${families.length} ${UI.plural(families.length, "family", "families")} in the selected set`)
        + ", on ipsae_consensus. The printed figure is the family's best. "
        + `${UI.int(multi)} of ${UI.int(families.length)} ${multi === 1 ? "has" : "have"} more than one design on the shortlist, `
        + "joined by a line.",
    }));
    containerEl.appendChild(UI.tableView(
      "Show every family as a table",
      [{ label: "Family" }, { label: "Designs", numeric: true }, { label: "Format" },
        { label: "Best ipsae_consensus", numeric: true }, { label: "Lowest", numeric: true }, { label: "Members" }],
      families.map((f) => [
        f.id, UI.int(f.members.length),
        Array.from(new Set(f.members.map((m) => m.row.binder_format).filter(Boolean))).join(", ") || UI.MISSING,
        UI.num(f.best, 4), UI.num(f.low, 4),
        f.members.map((m) => `${m.row.design_id} (${m.row.selection_reason || UI.MISSING})`).join("; "),
      ]),
      { rowHeader: true, caption: "The selected set grouped by cluster_id, from campaign.csv." }
    ));
  }

  /* ---------------- 3. the concrete instance ---------------- */

  function renderClosestPair(containerEl, rows, funnel) {
    UI.clear(containerEl);
    const recorded = funnel.diversity_final ? funnel.diversity_final.max_pairwise_identity : null;
    const best = D.closestEqualLengthPair(rows);

    if (!best) {
      containerEl.appendChild(UI.el("p", {
        class: "empty-note",
        text: "No two designs in this set share a length, so this page cannot reproduce a pairwise identity "
          + "without the pipeline's aligner. funnel.json records the set's closest pair as "
          + `${UI.num(recorded, 3)}.`,
      }));
      return;
    }

    const agrees = recorded != null && Math.abs(best.identity - recorded) < 1e-6;
    const a = best.a.sequence || "";
    const b = best.b.sequence || "";
    const diffs = D.differingPositions(a, b);

    const head = UI.el("div", { class: "pair-head" }, [
      UI.el("span", { class: "pair-figure", text: UI.pct(best.identity, 1) }),
      UI.el("span", {
        class: "pair-figure-label",
        text: `identical — ${UI.int(a.length - diffs.length)} of ${UI.int(a.length)} positions match, `
          + `and the two differ at ${UI.int(diffs.length)} ${UI.plural(diffs.length, "position")}.`,
      }),
    ]);
    containerEl.appendChild(head);

    function seqLine(row, other) {
      const meta = UI.el("div", { class: "pair-meta" }, [
        UI.el("span", { class: "pair-id", text: row.design_id || UI.MISSING }),
        UI.el("span", { class: "pair-tags", text:
          `cluster ${row.cluster_id} · ${row.binder_format} · ${row.generator} `
          + `· ipsae_consensus ${UI.num(D.n(row, "ipsae_consensus"), 3)} · ${row.selection_reason}` }),
      ]);
      const seq = UI.el("p", { class: "pair-seq" });
      const text = row.sequence || "";
      for (let i = 0; i < text.length; i++) {
        const differs = other && other[i] !== text[i];
        seq.appendChild(UI.el("span", {
          class: differs ? "res res-diff" : "res",
          text: text[i],
        }));
      }
      return UI.el("div", { class: "pair-block" }, [meta, seq]);
    }

    containerEl.appendChild(seqLine(best.a, b));
    containerEl.appendChild(seqLine(best.b, a));

    const caption = UI.el("p", { class: "chart-caption" });
    caption.appendChild(document.createTextNode(
      "Highlighted: positions where the two differ. Identity is recomputed here, position by position. "
    ));
    caption.appendChild(document.createTextNode(
      agrees
        ? `It reproduces the max_pairwise_identity of ${UI.num(recorded, 6)} recorded in funnel.json.`
        : `funnel.json records the set's closest pair at ${UI.num(recorded, 6)}, computed with the pipeline's `
          + "BLOSUM62 aligner over all pairs including ones of unequal length; the pair above is the closest "
          + `pair of equal length, at ${UI.num(best.identity, 6)}.`
    ));
    containerEl.appendChild(caption);
  }

  /* ---------------- what the selection stage did here ---------------- */

  function renderSelectionNote(containerEl, funnel) {
    UI.clear(containerEl);
    const stages = funnel.funnel || [];
    const stage = stages.find((s) => s.name === "diversity_select");
    if (!stage) return;
    const p = UI.el("p", { class: "method-note" });
    const bold = UI.el("strong", { text: "In this snapshot: " });
    p.appendChild(bold);
    if (stage.n_dropped > 0) {
      p.appendChild(document.createTextNode(
        `the diversity stage dropped ${UI.int(stage.n_dropped)} of ${UI.int(stage.n_in)} candidates `
        + `under the rule "${stage.rationale}" — those were near-duplicates of designs already on the `
        + "shortlist, and a score-ordered cut would have kept them."
      ));
    } else {
      p.appendChild(document.createTextNode(
        `the diversity stage dropped none of the ${UI.int(stage.n_in)} candidates that reached it. `
        + `The pool was smaller than its budget ("${stage.rationale}"), so the per-cluster cap never had to `
        + "bind: the collapse is a mechanism shown above, not an effect measured in these counts."
      ));
    }
    containerEl.appendChild(p);
  }

  return {
    renderIllustration, renderStats, renderHistogram, renderBeforeAfter, renderFamilies,
    renderClosestPair, renderSelectionNote,
  };
})();

window.DiversityPanel = DiversityPanel;
