/* The selected designs: sortable, filterable, and expandable to every column
 * the pipeline wrote.
 *
 * The CSV carries 36 columns. Eleven of them are on screen; the rest are one
 * keystroke away per row, because the point of this table is that the whole
 * deliverable is inspectable rather than summarised.
 */

const ResultsTable = (() => {
  const UI = window.PipelineUI;

  const COLUMNS = [
    { key: "rank", label: "Rank", type: "num" },
    { key: "design_id", label: "Design", type: "str" },
    { key: "sequence", label: "Sequence", type: "str", cellClass: "sequence" },
    { key: "length", label: "Length", type: "num" },
    { key: "binder_format", label: "Format", type: "str" },
    { key: "generator", label: "Generator", type: "str" },
    { key: "ipsae_consensus", label: "ipSAE consensus", type: "num" },
    { key: "ipsae_min", label: "ipsae_min", type: "num" },
    { key: "esmfold2_ipsae_min", label: "ESMFold2", type: "num" },
    { key: "cluster_id", label: "Cluster", type: "num" },
    { key: "selection_reason", label: "Why selected", type: "str" },
  ];

  /* Binder format is an identity, and on this page identity is carried by a
   * line-drawn glyph and the format's name -- never by colour alone, and never
   * by a colour that could be mistaken for a measurement. A format keeps its
   * glyph whatever the filter is doing. */
  const FORMAT_GLYPH = {
    miniprotein: "miniprotein",
    peptide: "peptide",
    nanobody: "nanobody",
    scfv: "scfv",
  };

  function formatGlyph(fmt) {
    return FORMAT_GLYPH[String(fmt || "").toLowerCase()] || "flask";
  }

  /** The glyph plus the format's name, as one inline mark. */
  function formatMark(fmt) {
    return UI.el("span", { class: "fmt-pill" }, [
      UI.glyph(formatGlyph(fmt)),
      UI.el("span", { text: fmt || UI.MISSING }),
    ]);
  }

  function detailRow(row, columns, span) {
    const tr = UI.el("tr", { class: "detail-row", attrs: { hidden: "hidden" } });
    const td = UI.el("td", { attrs: { colspan: String(span) } });
    const dl = UI.el("dl", { class: "detail-list" });
    columns.forEach((col) => {
      const value = row[col];
      dl.appendChild(UI.el("dt", { text: col }));
      dl.appendChild(UI.el("dd", {
        text: value == null || value === "" ? UI.MISSING : String(value),
        class: col === "sequence" ? "mono" : null,
      }));
    });
    td.appendChild(dl);
    tr.appendChild(td);
    return tr;
  }

  function init({ headEl, bodyEl, countEl, filterFormatEl, filterGeneratorEl, searchEl }, rows, allColumns) {
    let sort = { key: "rank", dir: "asc" };
    const filters = { format: "", generator: "", search: "" };

    const formats = Array.from(new Set(rows.map((r) => r.binder_format).filter(Boolean))).sort();
    const generators = Array.from(new Set(rows.map((r) => r.generator).filter(Boolean))).sort();
    formats.forEach((f) => filterFormatEl.add(new Option(f, f)));
    generators.forEach((g) => filterGeneratorEl.add(new Option(g, g)));

    UI.clear(headEl);
    COLUMNS.forEach((col) => {
      const th = UI.el("th", { attrs: { scope: "col", "aria-sort": "none" } });
      const btn = UI.el("button", { attrs: { type: "button" }, text: col.label });
      btn.addEventListener("click", () => {
        if (sort.key === col.key) {
          sort.dir = sort.dir === "asc" ? "desc" : "asc";
        } else {
          sort = { key: col.key, dir: col.type === "num" ? "desc" : "asc" };
        }
        draw();
      });
      th.appendChild(btn);
      headEl.appendChild(th);
    });
    headEl.appendChild(UI.el("th", { attrs: { scope: "col" } }, [
      UI.el("span", { class: "visually-hidden", text: "All columns" }),
    ]));

    function applyFiltersAndSort() {
      const out = rows.filter((r) => {
        if (filters.format && r.binder_format !== filters.format) return false;
        if (filters.generator && r.generator !== filters.generator) return false;
        if (filters.search && !String(r.sequence || "").toUpperCase().includes(filters.search.toUpperCase())) return false;
        return true;
      });
      const col = COLUMNS.find((c) => c.key === sort.key) || COLUMNS[0];
      out.sort((a, b) => {
        let va = a[sort.key], vb = b[sort.key];
        if (col.type === "num") {
          va = va === "" || va == null ? -Infinity : parseFloat(va);
          vb = vb === "" || vb == null ? -Infinity : parseFloat(vb);
          if (!isFinite(va)) va = -Infinity;
          if (!isFinite(vb)) vb = -Infinity;
          return sort.dir === "asc" ? va - vb : vb - va;
        }
        va = String(va == null ? "" : va);
        vb = String(vb == null ? "" : vb);
        return sort.dir === "asc" ? va.localeCompare(vb) : vb.localeCompare(va);
      });
      return out;
    }

    function draw() {
      Array.from(headEl.children).forEach((th, i) => {
        if (i >= COLUMNS.length) return;
        th.setAttribute("aria-sort", COLUMNS[i].key === sort.key
          ? (sort.dir === "asc" ? "ascending" : "descending")
          : "none");
      });

      const visible = applyFiltersAndSort();
      UI.clear(bodyEl);
      const span = COLUMNS.length + 1;

      visible.forEach((row) => {
        const tr = UI.el("tr");

        COLUMNS.forEach((col) => {
          const td = UI.el("td", { class: col.cellClass || null });
          if (col.key === "binder_format") {
            td.appendChild(formatMark(row.binder_format));
          } else if (col.type === "num") {
            td.classList.add("cell-num");
            const v = row[col.key];
            td.textContent = v === "" || v == null ? UI.MISSING : String(v);
          } else {
            td.textContent = row[col.key] == null ? "" : String(row[col.key]);
            if (col.key === "sequence") td.setAttribute("title", String(row[col.key] || ""));
          }
          tr.appendChild(td);
        });

        const detail = detailRow(row, allColumns, span);
        const toggleCell = UI.el("td", { class: "cell-toggle" });
        const toggle = UI.el("button", {
          class: "row-toggle",
          attrs: { type: "button", "aria-expanded": "false" },
          text: "All columns",
        });
        toggle.addEventListener("click", () => {
          const open = toggle.getAttribute("aria-expanded") === "true";
          toggle.setAttribute("aria-expanded", String(!open));
          detail.hidden = open;
        });
        toggleCell.appendChild(toggle);
        tr.appendChild(toggleCell);

        bodyEl.appendChild(tr);
        bodyEl.appendChild(detail);
      });

      countEl.textContent = visible.length === rows.length
        ? `${UI.int(rows.length)} ${UI.plural(rows.length, "design")}`
        : `Showing ${UI.int(visible.length)} of ${UI.int(rows.length)} designs`;
    }

    filterFormatEl.addEventListener("change", (e) => { filters.format = e.target.value; draw(); });
    filterGeneratorEl.addEventListener("change", (e) => { filters.generator = e.target.value; draw(); });
    searchEl.addEventListener("input", (e) => { filters.search = e.target.value; draw(); });

    draw();
  }

  return { init, formatGlyph, formatMark, FORMAT_GLYPH };
})();

window.ResultsTable = ResultsTable;
