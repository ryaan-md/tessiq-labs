/* Data layer: load the committed snapshot, parse it, and derive only what can
 * be derived from it.
 *
 * The one rule this file enforces: no figure shown on the page is invented
 * here. Every number either comes straight out of `web/data/` or is arithmetic
 * over those numbers (a count, a sum, a per-position comparison of two
 * committed sequences). Where a value is absent it stays absent, and the panel
 * that wanted it says so.
 */

const PipelineData = (() => {
  async function fetchText(url) {
    const res = await fetch(url, { cache: "no-cache" });
    if (!res.ok) throw new Error(`fetch ${url}: ${res.status} ${res.statusText}`);
    return res.text();
  }

  async function fetchJSON(url) {
    const res = await fetch(url, { cache: "no-cache" });
    if (!res.ok) throw new Error(`fetch ${url}: ${res.status} ${res.statusText}`);
    return res.json();
  }

  /** Optional file: resolves to null rather than throwing when absent. */
  async function fetchJSONOptional(url) {
    try {
      const res = await fetch(url, { cache: "no-cache" });
      if (!res.ok) return null;
      return await res.json();
    } catch (_) {
      return null;
    }
  }

  /**
   * Minimal RFC4180-ish CSV parser: quoted fields, escaped quotes ("") and
   * commas/newlines inside quotes. Enough for a CSV this pipeline writes
   * itself with csv.DictWriter.
   */
  function parseCSV(text) {
    const rows = [];
    let row = [];
    let field = "";
    let inQuotes = false;
    const pushField = () => { row.push(field); field = ""; };
    const pushRow = () => { pushField(); rows.push(row); row = []; };

    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (inQuotes) {
        if (c === '"') {
          if (text[i + 1] === '"') { field += '"'; i++; }
          else { inQuotes = false; }
        } else {
          field += c;
        }
      } else if (c === '"') {
        inQuotes = true;
      } else if (c === ",") {
        pushField();
      } else if (c === "\n") {
        if (text[i - 1] !== "\r" || field !== "" || row.length) pushRow();
      } else if (c === "\r") {
        /* swallow; \n handles the row break */
      } else {
        field += c;
      }
    }
    if (field !== "" || row.length) pushRow();

    if (!rows.length) return { columns: [], rows: [], skipped: 0 };
    const columns = rows[0];
    /* A row whose field count disagrees with the header is not guessed at: it
     * is dropped and counted, and the page says so rather than quietly
     * showing fewer designs than the file contains. */
    const dataRows = rows.slice(1).filter((r) => r.length === columns.length);
    return {
      columns,
      skipped: rows.length - 1 - dataRows.length,
      rows: dataRows.map((r) => {
        const obj = {};
        columns.forEach((col, idx) => { obj[col] = r[idx]; });
        return obj;
      }),
    };
  }

  /** Numeric read of a CSV cell. Blank or unparseable reads as null, never 0. */
  function n(row, key) {
    const raw = row ? row[key] : null;
    if (raw == null || raw === "") return null;
    const v = parseFloat(raw);
    return isFinite(v) ? v : null;
  }

  /* ---------------- provenance ----------------
   * Which campaign this is and when its snapshot was taken: the campaign's
   * name from validation.json, the row count from the CSV itself, and the
   * refresh manifest if one was written.
   */

  function provenance(validation, rows, snapshot) {
    return {
      campaign: validation && validation.config ? String(validation.config) : "unknown",
      nRows: rows.length,
      snapshot: snapshot || null,
    };
  }

  /* ---------------- derivations over committed values ---------------- */

  /**
   * Per-position identity between two equal-length sequences.
   *
   * `pipeline/diversity.py` scores identity from a BLOSUM62 global alignment
   * with free end gaps, normalised by the shorter sequence. For two sequences
   * of equal length that alignment is gapless, so this ungapped comparison
   * reproduces the pipeline's own number exactly -- which is why the caller
   * cross-checks the result against funnel.json before showing it. Unequal
   * lengths need the real aligner and are not attempted here.
   */
  function identityEqualLength(a, b) {
    if (!a || !b || a.length !== b.length || !a.length) return null;
    let matches = 0;
    for (let i = 0; i < a.length; i++) if (a[i] === b[i]) matches++;
    return matches / a.length;
  }

  /**
   * The most similar pair among the selected designs, found over equal-length
   * pairs only. Returns null when there are none.
   */
  function closestEqualLengthPair(rows) {
    let best = null;
    for (let i = 0; i < rows.length; i++) {
      for (let j = i + 1; j < rows.length; j++) {
        const a = rows[i].sequence || "";
        const b = rows[j].sequence || "";
        const id = identityEqualLength(a, b);
        if (id == null) continue;
        if (!best || id > best.identity) best = { a: rows[i], b: rows[j], identity: id };
      }
    }
    return best;
  }

  /** Positions at which two equal-length sequences differ. */
  function differingPositions(a, b) {
    const out = [];
    if (!a || !b || a.length !== b.length) return out;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) out.push(i);
    return out;
  }

  /**
   * The ipSAE gate as the pipeline recorded it. The threshold is not a separate
   * field in funnel.json -- it only exists inside that stage's rationale
   * string -- so it is read out of there and simply omitted if the wording
   * changes. An unparsed threshold means no gate line is drawn; it never means
   * a default is assumed.
   */
  function ipsaeGate(funnel) {
    const stage = (funnel.funnel || []).find((s) => s.name === "ipsae_threshold");
    if (!stage || !stage.rationale) return null;
    const m = /([0-9]*\.[0-9]+)/.exec(String(stage.rationale));
    if (!m) return null;
    const value = parseFloat(m[1]);
    if (!isFinite(value) || value <= 0 || value >= 1) return null;
    return { value, source: String(stage.rationale) };
  }

  /**
   * Every threshold the cascade recorded, keyed by the CSV column it applies
   * to. Like the ipSAE gate above, these exist only inside the stages'
   * rationale strings, so each is read out of there and left out if its
   * wording is not recognised -- a metric without an entry here is drawn
   * without a threshold, never with an assumed one.
   */
  function gates(funnel) {
    const out = {};
    const stages = funnel.funnel || [];
    const grab = (stageName, pattern, column, op) => {
      const stage = stages.find((s) => s.name === stageName);
      if (!stage || !stage.rationale) return;
      const m = pattern.exec(String(stage.rationale));
      if (!m) return;
      const value = parseFloat(m[1]);
      if (!isFinite(value) || value <= 0) return;
      out[column] = { op, value, source: String(stage.rationale) };
    };
    grab("self_consistency", /RMSD\s*<\s*([0-9]*\.?[0-9]+)/i, "scrmsd", "<");
    grab("interface_confidence", /ipTM\s*>\s*([0-9]*\.?[0-9]+)/i, "iptm", ">");
    grab("interface_confidence", /PAE\s*<\s*([0-9]*\.?[0-9]+)/i, "pae_interaction", "<");
    const ipsae = ipsaeGate(funnel);
    if (ipsae) out.ipsae_min = { op: ">", value: ipsae.value, source: ipsae.source };
    return out;
  }

  /** Clusters present in the selected set, with their members. */
  function clustersOf(rows) {
    const map = new Map();
    rows.forEach((r) => {
      const key = r.cluster_id == null || r.cluster_id === "" ? "unassigned" : String(r.cluster_id);
      if (!map.has(key)) map.set(key, []);
      map.get(key).push(r);
    });
    return map;
  }

  return {
    fetchText, fetchJSON, fetchJSONOptional, parseCSV, n,
    provenance,
    identityEqualLength, closestEqualLengthPair, differingPositions,
    ipsaeGate, gates, clustersOf,
  };
})();

window.PipelineData = PipelineData;
