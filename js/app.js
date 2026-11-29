/* Orchestrator: load the committed snapshot, then hand it to each panel.
 *
 * The only network traffic is same-origin fetches of web/data/ (plus the two
 * pinned CDN assets the page declares: NGL and its two typefaces). Nothing is
 * computed on a GPU, nothing is posted anywhere, and no credential exists to
 * be spent.
 */

(async function main() {
  const UI = window.PipelineUI;
  const D = window.PipelineData;

  initThemeToggle();

  let validation, funnelData, csvText, snapshot;
  try {
    [validation, funnelData, csvText, snapshot] = await Promise.all([
      D.fetchJSON("data/validation.json"),
      D.fetchJSON("data/funnel.json"),
      D.fetchText("data/campaign.csv"),
      D.fetchJSONOptional("data/snapshot.json"),
    ]);
  } catch (err) {
    document.documentElement.classList.remove("is-booting");
    showLoadError(err);
    return;
  }
  /* The snapshot is in: everything below can now be laid out once, in one go. */
  document.documentElement.classList.remove("is-booting");

  const parsed = D.parseCSV(csvText);
  const rows = parsed.rows;
  const prov = D.provenance(validation, rows, snapshot);

  renderIntegrity(prov, rows, parsed);
  renderHero(prov, funnelData, validation);
  renderHotspots(validation);
  renderIndexTable(validation);
  await initViewer(validation);

  renderPipeline(funnelData, validation, rows, parsed.columns);
  PipelineCarousel.init(document.getElementById("pipeline-flow"));
  renderFunnel(funnelData, prov);
  SecondOpinion.render(document.getElementById("second-opinion"), rows, funnelData);
  DiversityPanel.renderIllustration(document.getElementById("collapse-illustration"));
  DiversityPanel.renderStats(document.getElementById("diversity-stats"), funnelData);
  DiversityPanel.renderHistogram(document.getElementById("identity-hist"), funnelData);
  DiversityPanel.renderBeforeAfter(document.getElementById("before-after"), funnelData);
  DiversityPanel.renderFamilies(document.getElementById("families"), rows, funnelData);
  DiversityPanel.renderClosestPair(document.getElementById("closest-pair"), rows, funnelData);
  DiversityPanel.renderSelectionNote(document.getElementById("selection-note"), funnelData);
  ShortlistCharts.renderGates(document.getElementById("gate-margins"), rows, funnelData);
  ShortlistCharts.renderLengthScore(document.getElementById("length-score"), rows);
  ShortlistCharts.renderComposition(document.getElementById("composition"), rows);
  renderResults(prov, rows, parsed.columns);
  renderFooterReadout(prov, validation, parsed.columns);

  UI.revealOnScroll(document.querySelectorAll("[data-reveal]"));
  Scrolly.flagWhileOver(document.getElementById("target"), document.getElementById("site-header"), "on-stage");
  Scrolly.focusBeats(document.querySelectorAll(".beat"));
  Scrolly.spy(
    document.getElementById("site-nav"),
    Array.from(document.querySelectorAll("main > section[id]"))
  );

  /* ---------------- errors ---------------- */

  function showLoadError(err) {
    const main = document.getElementById("main");
    const box = UI.el("div", { class: "wrap" }, [
      UI.el("div", { class: "callout callout-critical" }, [
        UI.el("h3", { text: "Could not load the campaign snapshot" }),
        UI.el("p", { text: String(err) }),
        UI.el("p", {
          text: "This page reads data/campaign.csv, data/funnel.json and data/validation.json with fetch(). "
            + "Browsers block those requests for the file:// scheme, so the page needs a static file server: "
            + "run `python3 -m http.server` inside web/ and open the localhost URL.",
        }),
      ]),
    ]);
    main.classList.add("no-hero");
    document.getElementById("site-header").classList.remove("on-stage");
    document.getElementById("target").hidden = true;
    main.insertBefore(box, main.firstChild);
  }

  /* ---------------- integrity ----------------
   * The page re-checks what it was given and says so when it does not add
   * up. Silent when the snapshot is consistent, which is the normal case.
   */

  function renderIntegrity(prov, rows, parsed) {
    const host = document.getElementById("integrity");
    UI.clear(host);
    const snap = prov.snapshot;
    const warnings = [];
    if (parsed && parsed.skipped > 0) {
      warnings.push(`${UI.int(parsed.skipped)} ${UI.plural(parsed.skipped, "row")} of campaign.csv `
        + `${parsed.skipped === 1 ? "has" : "have"} a different number of fields from its header `
        + `(${UI.int(parsed.columns.length)} columns), so ${parsed.skipped === 1 ? "it is" : "they are"} `
        + "not shown. An unescaped comma in a text field is the usual cause. Nothing on this page guesses "
        + "at what those rows contained.");
    }
    /* A manifest that disagrees with the file beside it means the snapshot
     * was refreshed by hand and only partly. */
    if (snap && snap.rows != null && Number(snap.rows) !== rows.length) {
      warnings.push(`data/snapshot.json records ${UI.int(snap.rows)} rows but campaign.csv contains `
        + `${UI.int(rows.length)}. The snapshot files were not refreshed together.`);
    }
    if (warnings.length) host.appendChild(integrityBox(warnings));
  }

  function integrityBox(messages) {
    const box = UI.el("div", { class: "callout callout-warning integrity-callout" }, [
      UI.el("h3", {}, [
        UI.el("span", { class: "badge badge-warning", text: "Check" }),
        document.createTextNode("The committed snapshot is not self-consistent"),
      ]),
    ]);
    messages.forEach((m) => box.appendChild(UI.el("p", { text: m })));
    return box;
  }

  /* ---------------- hero ---------------- */

  function renderHero(prov, funnelData, validation) {
    const stages = funnelData.funnel || [];
    const entry = stages.length ? stages[0].n_in : null;
    const selected = funnelData.n_selected != null ? funnelData.n_selected : prov.nRows;
    const clusters = funnelData.diversity_final ? funnelData.diversity_final.n_clusters : null;
    const host = document.getElementById("hero-figures");
    UI.clear(host);
    const facts = [
      [UI.int(entry), "candidates generated"],
      [UI.int(selected), "designs selected"],
      [UI.int(clusters), `sequence ${UI.plural(clusters || 0, "family", "families")}`],
      [UI.int(validation.hotspots ? validation.hotspots.length : null), "hotspot residues targeted"],
    ];
    facts.forEach(([value, label]) => {
      host.appendChild(UI.el("div", { class: "hero-fact" }, [
        UI.el("span", { class: "hero-fact-value", text: value }),
        UI.el("span", { class: "hero-fact-label", text: label }),
      ]));
    });
  }

  /* ---------------- target ---------------- */

  function exposureLabel(rsa) {
    if (rsa == null) return "unknown exposure";
    if (rsa < 0.15) return "buried";
    if (rsa < 0.25) return "marginally exposed";
    return "exposed";
  }

  function renderHotspots(validation) {
    const list = document.getElementById("hotspot-list");
    UI.clear(list);
    (validation.hotspots || []).forEach((h) => {
      const li = UI.el("li", { class: "hotspot-row" }, [
        UI.el("span", { class: "hotspot-swatch", attrs: { "aria-hidden": "true" } }),
        UI.el("span", { class: "hotspot-label", text: h.label }),
        UI.el("span", { class: "hotspot-sub", text: `residue ${h.author}` }),
        UI.el("span", { class: "hotspot-rsa" }, [
          UI.el("span", {
            class: "rsa-meter",
            attrs: { "aria-hidden": "true" },
            style: `--rsa:${Math.max(0, Math.min(1, h.rsa == null ? 0 : h.rsa)) * 100}%`,
          }),
          UI.el("span", { text: `RSA ${UI.num(h.rsa, 2)} · ${exposureLabel(h.rsa)}` }),
        ]),
      ]);
      list.appendChild(li);
    });

    const spread = document.getElementById("hotspot-spread");
    UI.clear(spread);
    if (validation.max_pairwise_ca_A != null) {
      spread.appendChild(UI.el("p", {
        text: `The ${UI.int((validation.hotspots || []).length)} residues are at most `
          + `${UI.num(validation.max_pairwise_ca_A, 1)} Å apart (furthest CA–CA pair): one contiguous patch, `
          + "not a scatter.",
      }));
    }
  }

  /** The same residues as each generator indexes them, as a table rather than prose. */
  function renderIndexTable(validation) {
    const host = document.getElementById("index-table");
    UI.clear(host);
    const hotspots = validation.hotspots || [];
    if (!hotspots.length) return;

    const table = UI.el("table", { class: "index-table" });
    table.appendChild(UI.el("caption", { class: "visually-hidden", text: "Hotspot residues in each numbering scheme" }));
    const head = UI.el("tr");
    [
      ["Residue", false], ["Structure", true], ["BoltzGen", true], ["Mosaic", true], ["RSA", true],
    ].forEach(([label]) => head.appendChild(UI.el("th", { text: label, attrs: { scope: "col" } })));
    table.appendChild(UI.el("thead", {}, [head]));

    const body = UI.el("tbody");
    hotspots.forEach((h) => {
      const tr = UI.el("tr", {}, [
        UI.el("th", { text: h.label, attrs: { scope: "row" } }),
        UI.el("td", { text: UI.int(h.author) }),
        UI.el("td", { text: UI.int(h.boltzgen_index) }),
        UI.el("td", { text: UI.int(h.mosaic_index) }),
        UI.el("td", { text: UI.num(h.rsa, 2) }),
      ]);
      body.appendChild(tr);
    });
    table.appendChild(body);
    host.appendChild(table);

    const notes = [];
    if (validation.boltzgen_binding) notes.push(`BoltzGen spec: ${validation.boltzgen_binding}`);
    if (validation.mosaic_epitope_idx) notes.push(`Mosaic epitope_idx: ${validation.mosaic_epitope_idx.join(", ")}`);
    if (notes.length) {
      host.appendChild(UI.el("p", {
        class: "mono-note",
        style: "margin-top:12px",
        text: `${notes.join(" · ")} — written by the validator, not typed by hand.`,
      }));
    }

    const warnBox = document.getElementById("validator-warnings");
    UI.clear(warnBox);
    if (validation.warnings && validation.warnings.length) {
      /* What the validator said about this target, kept word for word and
       * set as a note under the table it qualifies rather than as an alarm:
       * these are properties of the patch, not faults in the page. */
      validation.warnings.forEach((w) => {
        warnBox.appendChild(UI.el("p", { class: "mono-note" }, [
          UI.el("span", { class: "validator-tag", text: "Validator" }),
          document.createTextNode(w),
        ]));
      });
      warnBox.hidden = false;
    } else {
      warnBox.hidden = true;
    }
  }

  /* ---------------- the hero stage ---------------- */

  async function initViewer(validation) {
    const container = document.getElementById("viewer");
    const fallback = document.getElementById("viewer-fallback");
    const consoleEl = document.getElementById("stage-console");
    const hotspots = validation.hotspots || [];
    const resnos = hotspots.map((h) => h.author).filter((v) => v != null);
    const labels = {};
    hotspots.forEach((h) => { if (h.author != null && h.label) labels[h.author] = h.label; });

    container.setAttribute(
      "aria-label",
      `3D structure of chain ${validation.chain} of the target, `
      + `${UI.int(validation.n_residues)} residues, drawn as a ribbon inside its dotted molecular surface, `
      + `with hotspot residues ${hotspots.map((h) => h.label).join(", ")} lit. `
      + "The same residues are listed as text in this section."
    );

    let info = null;
    try {
      info = await PipelineViewer.init({
        containerId: "viewer",
        pdbUrl: "data/target.pdb",
        hotspotResnos: resnos,
        hotspotLabels: labels,
        chain: validation.chain,
        reducedMotion: UI.reducedMotion(),
        onStateChange: renderCameraReadout,
      });
    } catch (err) {
      info = null;
    }

    if (!info || !info.ok) {
      /* The structure file could not be read. The stage stops being a pinned
       * picture and becomes a short notice, so the page reads as a document
       * rather than as a broken one; every number the viewer would have shown
       * is in the beats as text. */
      document.getElementById("target").classList.add("stage-unavailable");
      container.hidden = true;
      consoleEl.hidden = true;
      fallback.hidden = false;
      document.getElementById("readout-structure").hidden = true;
      document.querySelector(".stage-chrome").hidden = true;
      return;
    }

    renderStructureReadout(validation, info);

    /* Integrity: the structure on screen must be the structure the pipeline
     * validated, or the whole picture is a lie. */
    if (validation.n_residues != null && info.chainResidueCount != null
        && Number(validation.n_residues) !== Number(info.chainResidueCount)) {
      document.getElementById("integrity").appendChild(integrityBox([
        `validation.json describes chain ${validation.chain} as `
        + `${UI.int(validation.n_residues)} residues, but data/target.pdb has `
        + `${UI.int(info.chainResidueCount)} in that chain. The structure and the validation record are from `
        + "different targets, so the 3D view above does not show what the hotspot list describes.",
      ]));
    }

    if (info.mode !== "webgl") {
      /* No WebGL2: the viewer drew a flat trace of the chain, which has no
       * camera to steer. */
      consoleEl.hidden = true;
      return;
    }

    bindViewerControls();

    /* With reduced motion the viewer has already drawn its one composed
     * still, and nothing is attached to the scroll at all -- so the controls
     * and the hint stop offering a scroll-led camera that is not there. */
    if (UI.reducedMotion()) {
      document.getElementById("view-follow").hidden = true;
      document.getElementById("view-front").setAttribute("aria-pressed", "true");
      consoleEl.querySelector(".viewer-note").textContent = "Drag to turn it.";
    } else {
      Scrolly.trackBeats(
        document.querySelectorAll("#target .beat"),
        (b) => PipelineViewer.setProgress(b)
      );
    }
  }

  function readoutRows(host, rows) {
    UI.clear(host);
    rows.forEach(([k, v]) => {
      host.appendChild(UI.el("span", { class: "ro-row" }, [
        UI.el("span", { class: "ro-key", text: k }),
        UI.el("b", { text: v }),
      ]));
    });
  }

  function renderStructureReadout(validation, info) {
    readoutRows(document.getElementById("readout-structure"), [
      ["chain", String(validation.chain)],
      ["residues", UI.int(validation.n_residues != null ? validation.n_residues : info.chainResidueCount)],
      ["atoms", UI.int(info.atomCount)],
      ["patch", `${UI.int((validation.hotspots || []).length)} residues`],
      ["spread", validation.max_pairwise_ca_A != null ? `${UI.num(validation.max_pairwise_ca_A, 1)} Å` : UI.MISSING],
    ]);
  }

  /* Called by the viewer only when one of these values actually changes. */
  function renderCameraReadout(state) {
    const host = document.getElementById("readout-camera");
    if (!host) return;
    const deg = (v) => `${String(v).padStart(3, "0")}°`;
    readoutRows(host, [
      ["turn", deg(state.turn)],
      ["key light", deg(state.light)],
      ["surface", `${state.surface}%`],
      ["camera", state.camera],
    ]);
  }

  function bindViewerControls() {
    const TURNS = { "view-follow": null, "view-front": 0, "view-side": Math.PI / 2, "view-back": Math.PI };
    const ids = Object.keys(TURNS);
    const spin = document.getElementById("view-spin");
    ids.forEach((id) => {
      const btn = document.getElementById(id);
      if (!btn) return;
      btn.addEventListener("click", () => {
        ids.forEach((other) => {
          const o = document.getElementById(other);
          if (o) o.setAttribute("aria-pressed", String(other === id));
        });
        PipelineViewer.setTurn(TURNS[id]);
        spin.setAttribute("aria-pressed", String(PipelineViewer.isSpinning()));
      });
    });
    spin.addEventListener("click", () => {
      spin.setAttribute("aria-pressed", String(PipelineViewer.toggleSpin()));
    });
  }

  /* ---------------- the pipeline flow ----------------
   * The diagram's copy and pictures are in index.html. What is filled in here
   * is everything that belongs to this campaign: the count under each node,
   * the number of dots on the target, and the curve in the cascade node.
   */

  function renderPipeline(funnelData, validation, rows, columns) {
    const stages = funnelData.funnel || [];
    const chip = (id, text) => {
      const node = document.getElementById(id);
      if (node) node.textContent = text || "";
    };
    const hotspots = validation.hotspots || [];
    const selected = funnelData.n_selected != null ? funnelData.n_selected : rows.length;
    /* the gates are every recorded stage between generation and selection */
    const gates = stages.filter((s) => s.name !== "generated" && s.name !== "diversity_select");
    const gate = D.ipsaeGate(funnelData);
    const families = funnelData.diversity_final ? funnelData.diversity_final.n_clusters : null;

    chip("chip-target", hotspots.length
      ? `${UI.int(hotspots.length)} ${UI.plural(hotspots.length, "residue")} · chain ${validation.chain}` : "");
    chip("chip-generators", stages.length ? `${UI.int(stages[0].n_in)} ${UI.plural(stages[0].n_in, "candidate")}` : "");
    chip("chip-score", gate ? `gate: ipSAE above ${UI.num(gate.value, 2)}` : "");
    chip("chip-cascade", gates.length
      ? `${UI.int(gates.length)} filter ${UI.plural(gates.length, "stage")} · ${UI.int(gates[gates.length - 1].n_out)} pass` : "");
    chip("chip-cluster", `${UI.int(selected)} kept`
      + (families != null ? ` · ${UI.int(families)} ${UI.plural(families, "family", "families")}` : ""));
    chip("chip-csv", `${UI.int(rows.length)} ${UI.plural(rows.length, "row")} × ${UI.int(columns.length)} columns`);

    /* one dot per hotspot residue on the target, up to what the picture holds */
    const dots = document.getElementById("pic-hotspots");
    if (dots && hotspots.length) {
      UI.clear(dots);
      const n = Math.min(hotspots.length, 9);
      for (let i = 0; i < n; i++) {
        const a = n === 1 ? 0 : (-1.15 + (2.3 * i) / (n - 1));
        const r = i % 2 ? 13 : 20;
        dots.appendChild(UI.svg("circle", {
          cx: (94 + Math.cos(a) * r).toFixed(1), cy: (49 + Math.sin(a) * r).toFixed(1), r: 3.4,
        }));
      }
    }

    /* this campaign's own cascade, small: a gate per stage and the survivors */
    const pic = document.getElementById("pic-cascade");
    if (pic && gates.length) {
      UI.clear(pic);
      const entry = Math.max.apply(null, stages.map((s) => s.n_in).concat([1]));
      const left = 8, right = 152, top = 16, base = 88;
      const step = (right - left) / (gates.length + 1);
      const y = (count) => base - (count / entry) * (base - top);
      let lines = "", d = `M${left} ${y(gates[0].n_in).toFixed(1)}`;
      gates.forEach((s, i) => {
        const gx = (left + step * (i + 1)).toFixed(1);
        lines += `M${gx} 10V${base}`;
        d += `H${gx}V${y(s.n_out).toFixed(1)}`;
      });
      d += `H${right}`;
      const gateLines = UI.svg("g", { class: "p pd pdash" });
      gateLines.appendChild(UI.svg("path", { d: lines }));
      pic.appendChild(gateLines);
      pic.appendChild(UI.svg("path", { class: "p pd", d: `M${left} ${base}H${right}` }));
      pic.appendChild(UI.svg("path", { class: "p pa", d }));
    }
  }

  /* ---------------- funnel ---------------- */

  function renderFunnel(funnelData, prov) {
    const stages = funnelData.funnel || [];
    const selected = funnelData.n_selected != null ? funnelData.n_selected : prov.nRows;

    const hero = document.getElementById("funnel-hero");
    UI.clear(hero);
    hero.appendChild(UI.el("span", { class: "hero-figure", text: UI.int(selected) }));
    hero.appendChild(UI.el("span", {
      class: "hero-figure-label",
      text: `designs came out of ${UI.int(stages.length ? stages[0].n_in : null)} candidates`,
    }));

    FunnelChart.render(document.getElementById("funnel-chart"), stages);

    const summary = document.getElementById("funnel-summary");
    UI.clear(summary);
    summary.appendChild(UI.el("p", { text: FunnelChart.summarize(stages, selected) }));
    summary.appendChild(UI.el("p", {
      class: "chart-caption",
      text: "Candidates still in play, on a linear scale from zero. Each accent mark is as long as the "
        + "number that stage removed, on the same scale.",
    }));
    summary.appendChild(FunnelChart.tableView(stages));
  }

  /* ---------------- results ---------------- */

  function renderResults(prov, rows, columns) {
    const intro = document.getElementById("results-intro");
    UI.clear(intro);
    intro.appendChild(UI.el("p", {
      text: `The ${UI.int(rows.length)} ${UI.plural(rows.length, "design")} campaign "${prov.campaign}" `
        + `selected, ${UI.int(columns.length)} columns each. Sort, filter, search, or open a row for every `
        + "field. Nothing is recomputed in the browser.",
    }));
    const link = UI.el("p", { class: "chart-caption" }, [
      document.createTextNode("The file itself: "),
      UI.el("a", { attrs: { href: "data/campaign.csv", download: "campaign.csv" }, text: "campaign.csv" }),
    ]);
    intro.appendChild(link);

    document.getElementById("results-caption").textContent =
      `Campaign ${prov.campaign}: ${UI.int(rows.length)} selected `
      + `${UI.plural(rows.length, "design")}, ${UI.int(columns.length)} columns each.`;

    ResultsTable.init({
      headEl: document.getElementById("results-head"),
      bodyEl: document.getElementById("results-body"),
      countEl: document.getElementById("result-count"),
      filterFormatEl: document.getElementById("filter-format"),
      filterGeneratorEl: document.getElementById("filter-generator"),
      searchEl: document.getElementById("filter-search"),
    }, rows, columns);
  }

  /* ---------------- footer ---------------- */

  function renderFooterReadout(prov, validation, columns) {
    const host = document.getElementById("footer-readout");
    if (!host) return;
    const snap = prov.snapshot;
    const parts = [
      `campaign ${prov.campaign}`,
      `target chain ${validation.chain}`,
      `${UI.int(validation.n_residues)} residues`,
      `${UI.int(prov.nRows)} rows`,
      `${UI.int(columns.length)} columns`,
      snap && snap.generated_at ? `refreshed ${snap.generated_at}` : "no snapshot manifest",
    ];
    host.textContent = parts.join("  ·  ");
  }
})();

/* ---------------- theme ---------------- */

function initThemeToggle() {
  const btn = document.getElementById("theme-toggle");
  const label = document.getElementById("theme-toggle-label");
  let stored = null;
  try { stored = localStorage.getItem("pipeline-theme"); } catch (_) { /* ignore */ }

  function apply(theme) {
    if (theme === "dark" || theme === "light") {
      document.documentElement.setAttribute("data-theme", theme);
    } else {
      document.documentElement.removeAttribute("data-theme");
    }
    const isDark = theme === "dark"
      || (theme !== "light" && window.matchMedia("(prefers-color-scheme: dark)").matches);
    btn.setAttribute("aria-pressed", String(isDark));
    label.textContent = isDark ? "Light" : "Dark";
    if (window.PipelineViewer) PipelineViewer.refreshTheme();
  }

  apply(stored);

  btn.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme");
    const isDark = current === "dark"
      || (!current && window.matchMedia("(prefers-color-scheme: dark)").matches);
    const next = isDark ? "light" : "dark";
    apply(next);
    try { localStorage.setItem("pipeline-theme", next); } catch (_) { /* ignore */ }
  });
}
