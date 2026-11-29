/* The target viewer: the page's opening image, and the whole of its hero.
 *
 * A small purpose-built WebGL2 renderer rather than a general molecular
 * viewer, because the job here is one picture done well: the target's chain as
 * a glossy ribbon, the molecular surface as a shell of fine dots around it,
 * and the hotspot patch lit warm against a cool field. Everything on screen is
 * geometry with an exact edge -- a swept ribbon, round point sprites, HTML
 * labels -- so it stays sharp at any device pixel ratio, which a meshed
 * surface does not.
 *
 * What makes it worth the bytes:
 *
 *  1. Nothing is hard-coded to PD-L1. The chain, the secondary structure, the
 *     surface dots, the framing and the default orientation are all computed
 *     from data/target.pdb and the hotspot list: the camera looks down the
 *     vector from the chain's centroid to the hotspot centroid, so the face
 *     the pipeline aimed at is the face the scroll arrives on.
 *  2. Scroll drives it. `setProgress(b)` takes the page's position in beats
 *     (0 = the opening, 1 = the patch, 2 = how it was chosen) and turns the
 *     molecule, orbits the key light around it, sends a band of light down
 *     the chain that leaves the surface behind it, and finally lights the
 *     patch and grows its side chains out of the backbone.
 *  3. It renders at the display's real pixel density, through a multisampled
 *     buffer and a small bloom, capped at a pixel budget so a 4K panel stays
 *     smooth.
 *  4. On load the chain draws itself from its first residue to its last, and
 *     it is never quite still afterwards: it sways, and its key light drifts.
 *     With reduced motion requested it instead draws one composed still -- binding
 *     face, surface on, patch lit, labels on -- and never starts a frame loop.
 *  5. Without WebGL2 it draws the chain trace on a 2D canvas instead.
 *
 * No library: the page's only remaining third-party requests are its two
 * typefaces.
 */

const PipelineViewer = (() => {
  "use strict";

  /* ---------------- tuning ---------------- */

  const FOV = (26 * Math.PI) / 180;      /* vertical field of view */
  const RIBBON_SUBDIV = 14;              /* samples per residue along the chain */
  const RIBBON_RADIAL = 24;              /* vertices around the cross-section */
  const DOT_DENSITY = 11;                /* surface dots per square angstrom */
  const DOT_RADIUS = 0.058;              /* angstrom */
  const PROBE = 1.4;                     /* solvent probe radius, angstrom */
  const MAX_PIXELS = 3840 * 2160;        /* drawing-buffer budget */
  const MAX_DPR = 3;
  const MAX_HOT = 16;                    /* hotspot glow sources in the shader */
  const SPIN_RATE = 0.24;                /* rad / s: one turn in ~26 s */
  const FOLLOW_TAU = 0.16;               /* s: how quickly the picture follows the scroll */
  const INTRO = 1.9;                     /* s: how long the chain takes to draw itself on load */

  /* Scroll choreography, in beats (see setProgress). */
  const START_YAW = -2.25;               /* rad: where the opening shot sits */
  const END_YAW = 0.42;                  /* rad: a little past square, so it never freezes */
  const STILL = { yaw: 0, zoom: 1.12, focus: 0.35 };   /* the reduced-motion frame */

  const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
  const lerp = (a, b, t) => a + (b - a) * t;
  function ramp(v, from, to) {
    if (to <= from) return v >= to ? 1 : 0;
    const t = clamp01((v - from) / (to - from));
    return t * t * (3 - 2 * t);
  }

  /* ---------------- vectors ---------------- */

  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const scale = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
  const mix3 = (a, b, t) => [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
  const cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  const len = (a) => Math.hypot(a[0], a[1], a[2]);
  function unit(a) {
    const l = len(a);
    return l > 1e-9 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 0, 1];
  }
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

  /** A small deterministic generator, so the dot surface is the same on every load. */
  function prng(seed) {
    let s = seed >>> 0;
    return () => {
      s = (s + 0x6d2b79f5) >>> 0;
      let t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* ---------------- the structure file ---------------- */

  const BACKBONE = { N: 1, C: 1, O: 1, OXT: 1 };
  const VDW = { C: 1.7, N: 1.55, O: 1.52, S: 1.8, P: 1.8 };
  const ONE_LETTER = {
    ALA: "A", ARG: "R", ASN: "N", ASP: "D", CYS: "C", GLN: "Q", GLU: "E", GLY: "G", HIS: "H", ILE: "I",
    LEU: "L", LYS: "K", MET: "M", PHE: "F", PRO: "P", SER: "S", THR: "T", TRP: "W", TYR: "Y", VAL: "V",
  };

  /**
   * Read the ATOM records of one chain (or of every chain when `chain` is
   * empty) out of a PDB file. First model only, first alternate location only,
   * hydrogens dropped. Returns residues in file order.
   */
  function parsePDB(text, chain) {
    const residues = [];
    const helices = [];
    const sheets = [];
    let current = null;
    let atomCount = 0;
    const lines = text.split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const rec = line.slice(0, 6);
      if (rec === "ENDMDL") break;
      if (rec === "HELIX ") {
        helices.push({ chain: line[19], from: parseInt(line.slice(21, 25), 10), to: parseInt(line.slice(33, 37), 10) });
        continue;
      }
      if (rec === "SHEET ") {
        sheets.push({ chain: line[21], from: parseInt(line.slice(22, 26), 10), to: parseInt(line.slice(33, 37), 10) });
        continue;
      }
      if (rec !== "ATOM  ") continue;
      atomCount++;
      const alt = line[16];
      if (alt !== " " && alt !== "A") continue;
      const ch = line[21];
      if (chain && ch !== chain) continue;
      const name = line.slice(12, 16).trim();
      const element = (line.slice(76, 78).trim() || name.replace(/[0-9]/g, "")[0] || "C").toUpperCase();
      if (element === "H" || element === "D") continue;
      const x = parseFloat(line.slice(30, 38));
      const y = parseFloat(line.slice(38, 46));
      const z = parseFloat(line.slice(46, 54));
      if (!isFinite(x) || !isFinite(y) || !isFinite(z)) continue;
      const resno = parseInt(line.slice(22, 26), 10);
      const key = `${ch}|${line.slice(22, 27)}`;
      if (!current || current.key !== key) {
        current = { key, chain: ch, resno, name: line.slice(17, 20).trim(), atoms: [], ca: null, c: null, o: null };
        residues.push(current);
      }
      const atom = { name, element, pos: [x, y, z], r: VDW[element] || 1.7 };
      current.atoms.push(atom);
      if (name === "CA") current.ca = atom.pos;
      else if (name === "C") current.c = atom.pos;
      else if (name === "O") current.o = atom.pos;
    }
    return { residues, helices, sheets, atomCount };
  }

  /**
   * Secondary structure per residue: "H", "E" or "C".
   *
   * Taken from the file's own HELIX / SHEET records when it has them.
   * Otherwise assigned from CA-CA distances alone (the i..i+4 window used by
   * TM-align), which needs nothing but the trace and is plenty for deciding
   * where a ribbon should be wide.
   */
  function secondaryStructure(residues, helices, sheets) {
    const n = residues.length;
    const ss = new Array(n).fill("C");
    if (helices.length || sheets.length) {
      const within = (list, r) => list.some((s) => (!s.chain.trim() || s.chain === r.chain)
        && r.resno >= s.from && r.resno <= s.to);
      residues.forEach((r, i) => {
        if (within(helices, r)) ss[i] = "H";
        else if (within(sheets, r)) ss[i] = "E";
      });
      return ss;
    }
    const ca = residues.map((r) => r.ca);
    const near = (d, target, tol) => Math.abs(d - target) < tol;
    for (let i = 2; i < n - 2; i++) {
      const p = [ca[i - 2], ca[i - 1], ca[i], ca[i + 1], ca[i + 2]];
      if (p.some((v) => !v)) continue;
      const d13 = dist(p[0], p[2]), d14 = dist(p[0], p[3]), d15 = dist(p[0], p[4]);
      const d24 = dist(p[1], p[3]), d25 = dist(p[1], p[4]), d35 = dist(p[2], p[4]);
      if (near(d15, 6.37, 2.1) && near(d14, 5.18, 2.1) && near(d25, 5.18, 2.1)
          && near(d13, 5.45, 2.1) && near(d24, 5.45, 2.1) && near(d35, 5.45, 2.1)) {
        ss[i] = "H";
      } else if (near(d15, 13, 1.42) && near(d14, 10.4, 1.42) && near(d25, 10.4, 1.42)
          && near(d13, 6.1, 1.42) && near(d24, 6.1, 1.42) && near(d35, 6.1, 1.42)) {
        ss[i] = "E";
      }
    }
    /* Close single-residue gaps, then drop runs too short to draw as an element. */
    for (let i = 1; i < n - 1; i++) {
      if (ss[i] === "C" && ss[i - 1] !== "C" && ss[i - 1] === ss[i + 1]) ss[i] = ss[i - 1];
    }
    let start = 0;
    for (let i = 1; i <= n; i++) {
      if (i === n || ss[i] !== ss[start]) {
        const runLength = i - start;
        const min = ss[start] === "H" ? 4 : ss[start] === "E" ? 3 : 0;
        if (runLength < min) for (let k = start; k < i; k++) ss[k] = "C";
        start = i;
      }
    }
    return ss;
  }

  function centroidOf(points) {
    const acc = [0, 0, 0];
    points.forEach((p) => { acc[0] += p[0]; acc[1] += p[1]; acc[2] += p[2]; });
    return points.length ? scale(acc, 1 / points.length) : null;
  }

  /** Dominant axis of a point cloud, by power iteration on its covariance. */
  function principalAxis(points, center) {
    let xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;
    points.forEach((p) => {
      const dx = p[0] - center[0], dy = p[1] - center[1], dz = p[2] - center[2];
      xx += dx * dx; xy += dx * dy; xz += dx * dz;
      yy += dy * dy; yz += dy * dz; zz += dz * dz;
    });
    if (points.length < 3) return null;
    const mul = (v) => [
      xx * v[0] + xy * v[1] + xz * v[2],
      xy * v[0] + yy * v[1] + yz * v[2],
      xz * v[0] + yz * v[1] + zz * v[2],
    ];
    let v = xx >= yy && xx >= zz ? [1, 0, 0] : (yy >= zz ? [0, 1, 0] : [0, 0, 1]);
    for (let i = 0; i < 64; i++) {
      const next = mul(v);
      if (len(next) < 1e-12) break;
      v = unit(next);
    }
    return v;
  }

  /**
   * Rows of the rotation that puts the hotspot patch toward the camera, with
   * the chain's long axis lying across the screen. The camera sits on +z.
   */
  function bindingFaceBasis(body, patch, axis) {
    const z = unit(sub(patch, body));
    let x = null;
    if (axis) {
      const flat = sub(axis, scale(z, dot(axis, z)));
      if (len(flat) > 0.25) x = unit(flat);
    }
    if (!x) {
      const candidates = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
      let pick = candidates[0], best = 1;
      candidates.forEach((c) => {
        const d = Math.abs(dot(c, z));
        if (d < best) { best = d; pick = c; }
      });
      x = unit(sub(pick, scale(z, dot(pick, z))));
    }
    return [x, cross(z, x), z];
  }

  /* ---------------- geometry: the ribbon ---------------- */

  /** A growing interleaved mesh: position, normal, data(4), anchor. */
  function meshBuilder() {
    return { pos: [], nor: [], data: [], anchor: [], idx: [], count: 0 };
  }
  function pushVertex(m, p, n, data, anchor) {
    m.pos.push(p[0], p[1], p[2]);
    m.nor.push(n[0], n[1], n[2]);
    m.data.push(data[0], data[1], data[2], data[3]);
    const a = anchor || p;
    m.anchor.push(a[0], a[1], a[2]);
    return m.count++;
  }

  const spow = (v, e) => Math.sign(v) * Math.pow(Math.abs(v), e);

  /* Cross-section per secondary structure: half-width, half-thickness, and
   * the superellipse exponent (1 = round, lower = a flat band with soft edges). */
  const PROFILE = {
    C: { w: 0.30, h: 0.30, e: 1.0 },
    H: { w: 1.22, h: 0.27, e: 0.62 },
    E: { w: 1.18, h: 0.21, e: 0.5 },
  };
  const ARROW_W = 1.95;

  /**
   * Sweep the cartoon along one unbroken stretch of chain.
   *
   * The centre line is a Catmull-Rom spline through the CA atoms (strands are
   * smoothed first, so a pleated sheet reads as one flat arrow rather than a
   * zig-zag); the ribbon's width direction follows each residue's C=O bond,
   * flipped where needed so it never twists by half a turn between residues.
   */
  function sweepSegment(mesh, seg, ss, tOf, hotOf, occOf) {
    const n = seg.length;
    if (n < 2) return;
    const R = RIBBON_RADIAL;

    const P = seg.map((r, i) => {
      if (ss[r.index] !== "E" || i === 0 || i === n - 1) return r.ca;
      return scale(add(add(seg[i - 1].ca, scale(r.ca, 2)), seg[i + 1].ca), 0.25);
    });

    const raw = [];
    seg.forEach((r, i) => {
      let d = r.c && r.o ? unit(sub(r.o, r.c)) : (i ? raw[i - 1] : [0, 1, 0]);
      if (i && dot(d, raw[i - 1]) < 0) d = scale(d, -1);
      raw.push(d);
    });
    /* One pass of smoothing takes the residue-to-residue wobble out of the
     * width direction, which is what would otherwise crease a helix. */
    const D = raw.map((d, i) => unit(add(add(raw[Math.max(0, i - 1)], scale(d, 2)), raw[Math.min(n - 1, i + 1)])));

    /* The last residue of each strand carries the arrowhead. */
    const arrow = new Array(n).fill(false);
    for (let i = 1; i < n; i++) {
      const here = ss[seg[i].index], next = i + 1 < n ? ss[seg[i + 1].index] : "C";
      if (here === "E" && next !== "E" && ss[seg[i - 1].index] === "E") arrow[i] = true;
    }

    /* The arrow's tip has already narrowed to a coil, so it counts as one. */
    const prof = (i) => (arrow[i] ? PROFILE.C : (PROFILE[ss[seg[i].index]] || PROFILE.C));
    const rings = [];
    const at = (i) => P[Math.max(0, Math.min(n - 1, i))];

    for (let i = 0; i < n - 1; i++) {
      const p0 = at(i - 1), p1 = at(i), p2 = at(i + 1), p3 = at(i + 2);
      const a = prof(i), b = prof(i + 1);
      const last = i === n - 2;
      const steps = RIBBON_SUBDIV + (last ? 1 : 0);
      for (let j = 0; j < steps; j++) {
        const t = j / RIBBON_SUBDIV, t2 = t * t, t3 = t2 * t;
        const pos = [0, 1, 2].map((k) => 0.5 * ((2 * p1[k]) + (-p0[k] + p2[k]) * t
          + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2
          + (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3));
        const tan = unit([0, 1, 2].map((k) => 0.5 * ((-p0[k] + p2[k])
          + 2 * (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t
          + 3 * (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t2)));
        const s = t * t * (3 - 2 * t);
        let side = mix3(D[i], D[i + 1], s);
        side = unit(sub(side, scale(tan, dot(side, tan))));
        const nor = cross(tan, side);
        let w = lerp(a.w, b.w, s);
        const h = lerp(a.h, b.h, s), e = lerp(a.e, b.e, s);
        if (arrow[i + 1]) {
          /* One extra ring at the base, so the head flares in a step. */
          if (j === 0) rings.push({ pos, tan, side, nor, w: PROFILE.E.w, h, e: PROFILE.E.e, i, t });
          w = lerp(ARROW_W, PROFILE.C.w, t);
        }
        rings.push({ pos, tan, side, nor, w, h, e, i, t });
      }
    }

    const first = mesh.count;
    rings.forEach((ring) => {
      const ra = seg[ring.i], rb = seg[Math.min(n - 1, ring.i + 1)];
      const s = ring.t * ring.t * (3 - 2 * ring.t);
      const data = [
        lerp(tOf(ra), tOf(rb), ring.t),
        lerp(hotOf(ra), hotOf(rb), s),
        lerp(occOf(ra), occOf(rb), s),
        0,
      ];
      for (let k = 0; k < R; k++) {
        const ang = (k / R) * Math.PI * 2;
        const cx = spow(Math.cos(ang), ring.e) * ring.w;
        const cy = spow(Math.sin(ang), ring.e) * ring.h;
        const p = add(ring.pos, add(scale(ring.side, cx), scale(ring.nor, cy)));
        pushVertex(mesh, p, [0, 0, 0], data);
      }
    });
    for (let r = 0; r < rings.length - 1; r++) {
      for (let k = 0; k < R; k++) {
        const a = first + r * R + k, b = first + r * R + ((k + 1) % R);
        const c = a + R, d = b + R;
        mesh.idx.push(a, b, c, b, d, c);
      }
    }

    /* Flat caps, on their own vertices so the rim stays a hard edge. */
    const cap = (ring, ringStart, outward, flip) => {
      const data = [mesh.data[ringStart * 4], mesh.data[ringStart * 4 + 1], mesh.data[ringStart * 4 + 2], 1];
      const centre = pushVertex(mesh, ring.pos, outward, data);
      const base = mesh.count;
      for (let k = 0; k < R; k++) {
        const o = (ringStart + k) * 3;
        pushVertex(mesh, [mesh.pos[o], mesh.pos[o + 1], mesh.pos[o + 2]], outward, data);
      }
      for (let k = 0; k < R; k++) {
        const a = base + k, b = base + ((k + 1) % R);
        if (flip) mesh.idx.push(centre, b, a); else mesh.idx.push(centre, a, b);
      }
    };
    cap(rings[0], first, scale(rings[0].tan, -1), true);
    cap(rings[rings.length - 1], first + (rings.length - 1) * R, rings[rings.length - 1].tan, false);
  }

  /** Smooth vertex normals from the triangles, leaving the capped vertices alone. */
  function computeNormals(mesh) {
    const pos = mesh.pos, nor = mesh.nor, idx = mesh.idx;
    const fixed = new Uint8Array(mesh.count);
    for (let i = 0; i < mesh.count; i++) if (mesh.data[i * 4 + 3] === 1) fixed[i] = 1;
    for (let i = 0; i < idx.length; i += 3) {
      const a = idx[i] * 3, b = idx[i + 1] * 3, c = idx[i + 2] * 3;
      const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2];
      const vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      [a, b, c].forEach((o) => {
        if (fixed[o / 3]) return;
        nor[o] += nx; nor[o + 1] += ny; nor[o + 2] += nz;
      });
    }
    for (let i = 0; i < mesh.count; i++) {
      const o = i * 3;
      const l = Math.hypot(nor[o], nor[o + 1], nor[o + 2]) || 1;
      nor[o] /= l; nor[o + 1] /= l; nor[o + 2] /= l;
    }
  }

  function buildRibbon(model) {
    const mesh = meshBuilder();
    const total = Math.max(1, model.trace.length - 1);
    const tOf = (r) => r.index / total;
    const hotOf = (r) => (r.hot ? 1 : 0);
    const occOf = (r) => r.occ;
    model.segments.forEach((seg) => sweepSegment(mesh, seg, model.ss, tOf, hotOf, occOf));
    computeNormals(mesh);
    return mesh;
  }

  /* ---------------- geometry: hotspot side chains ---------------- */

  function unitSphere(seg, rings) {
    const verts = [], idx = [];
    for (let y = 0; y <= rings; y++) {
      const v = (y / rings) * Math.PI;
      for (let x = 0; x <= seg; x++) {
        const u = (x / seg) * Math.PI * 2;
        verts.push([Math.sin(v) * Math.cos(u), Math.cos(v), Math.sin(v) * Math.sin(u)]);
      }
    }
    for (let y = 0; y < rings; y++) {
      for (let x = 0; x < seg; x++) {
        const a = y * (seg + 1) + x, b = a + seg + 1;
        idx.push(a, a + 1, b, b, a + 1, b + 1);
      }
    }
    return { verts, idx };
  }

  /**
   * Ball-and-stick for the hotspot residues' side chains. Every vertex also
   * carries its residue's CA as an anchor, so the shader can grow the side
   * chain out of the backbone as the scroll arrives on the patch.
   */
  function buildSticks(model) {
    const mesh = meshBuilder();
    const sphere = unitSphere(18, 12);
    const BALL = 0.34, STICK = 0.2, SIDES = 14;
    model.trace.filter((r) => r.hot).forEach((r) => {
      const atoms = r.atoms.filter((a) => !BACKBONE[a.name]);
      const data = [r.index / Math.max(1, model.trace.length - 1), 1, 1, 0];
      atoms.forEach((a) => {
        const base = mesh.count;
        sphere.verts.forEach((v) => pushVertex(mesh, add(a.pos, scale(v, BALL)), v, data, r.ca));
        sphere.idx.forEach((i) => mesh.idx.push(base + i));
      });
      for (let i = 0; i < atoms.length; i++) {
        for (let j = i + 1; j < atoms.length; j++) {
          const d = dist(atoms[i].pos, atoms[j].pos);
          if (d < 0.4 || d > 1.95) continue;
          const axis = unit(sub(atoms[j].pos, atoms[i].pos));
          const ref = Math.abs(axis[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
          const u = unit(cross(axis, ref)), v = cross(axis, u);
          const base = mesh.count;
          for (let k = 0; k < SIDES; k++) {
            const ang = (k / SIDES) * Math.PI * 2;
            const nrm = add(scale(u, Math.cos(ang)), scale(v, Math.sin(ang)));
            pushVertex(mesh, add(atoms[i].pos, scale(nrm, STICK)), nrm, data, r.ca);
            pushVertex(mesh, add(atoms[j].pos, scale(nrm, STICK)), nrm, data, r.ca);
          }
          for (let k = 0; k < SIDES; k++) {
            const a = base + k * 2, b = base + ((k + 1) % SIDES) * 2;
            mesh.idx.push(a, b, a + 1, a + 1, b, b + 1);
          }
        }
      }
    });
    return mesh;
  }

  /* ---------------- geometry: the dotted molecular surface ---------------- */

  /**
   * Dots on the solvent-contact surface: points on each atom's van der Waals
   * sphere that a water-sized probe could actually touch. Resolution
   * independent by construction -- a dot is a dot at any zoom -- which is why
   * the surface is drawn this way rather than as a triangulated blob.
   */
  function buildDots(model) {
    const atoms = model.atoms;
    const cell = 6.4;
    const grid = new Map();
    const keyOf = (p) => `${Math.floor(p[0] / cell)},${Math.floor(p[1] / cell)},${Math.floor(p[2] / cell)}`;
    atoms.forEach((a, i) => {
      const k = keyOf(a.pos);
      if (!grid.has(k)) grid.set(k, []);
      grid.get(k).push(i);
    });
    /* Flat [x, y, z, reach^2] per neighbour: the inner test below runs a few
     * million times, so it reads numbers rather than objects. */
    const neighbours = (a) => {
      const out = [];
      const cx = Math.floor(a.pos[0] / cell), cy = Math.floor(a.pos[1] / cell), cz = Math.floor(a.pos[2] / cell);
      for (let x = cx - 1; x <= cx + 1; x++) {
        for (let y = cy - 1; y <= cy + 1; y++) {
          for (let z = cz - 1; z <= cz + 1; z++) {
            const list = grid.get(`${x},${y},${z}`);
            if (!list) continue;
            list.forEach((j) => {
              const b = atoms[j];
              if (b !== a && dist(a.pos, b.pos) < a.r + b.r + 2 * PROBE) {
                out.push(b.pos[0], b.pos[1], b.pos[2], (b.r + PROBE) * (b.r + PROBE));
              }
            });
          }
        }
      }
      return out;
    };

    const rand = prng(20261129);
    const pos = [], nor = [], data = [];
    const golden = Math.PI * (3 - Math.sqrt(5));
    atoms.forEach((a) => {
      const near = neighbours(a);
      const count = Math.max(12, Math.round(4 * Math.PI * a.r * a.r * DOT_DENSITY));
      const reach = a.r + PROBE;
      /* A random spin per atom, so neighbouring lattices never line up. */
      const phase = rand() * Math.PI * 2, tilt = rand() * 2 - 1, roll = rand() * Math.PI * 2;
      const st = Math.sqrt(1 - tilt * tilt);
      const ax = [st * Math.cos(roll), tilt, st * Math.sin(roll)];
      const ref = Math.abs(ax[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
      const bx = unit(cross(ax, ref)), by = cross(ax, bx);
      for (let k = 0; k < count; k++) {
        const y = 1 - (2 * (k + 0.5)) / count;
        const rad = Math.sqrt(1 - y * y);
        const th = phase + k * golden;
        const lx = Math.cos(th) * rad, lz = Math.sin(th) * rad;
        const n = [
          bx[0] * lx + ax[0] * y + by[0] * lz,
          bx[1] * lx + ax[1] * y + by[1] * lz,
          bx[2] * lx + ax[2] * y + by[2] * lz,
        ];
        const px = a.pos[0] + n[0] * reach, py = a.pos[1] + n[1] * reach, pz = a.pos[2] + n[2] * reach;
        let buried = false;
        for (let m = 0; m < near.length; m += 4) {
          const dx = px - near[m], dy = py - near[m + 1], dz = pz - near[m + 2];
          if (dx * dx + dy * dy + dz * dz < near[m + 3]) { buried = true; break; }
        }
        if (buried) continue;
        pos.push(a.pos[0] + n[0] * a.r, a.pos[1] + n[1] * a.r, a.pos[2] + n[2] * a.r);
        nor.push(n[0], n[1], n[2]);
        data.push(a.hot ? 1 : 0, rand(), rand(), 0);
      }
    });
    return { pos, nor, data, count: pos.length / 3 };
  }

  /* ---------------- the model ---------------- */

  function buildModel(text, chain, hotspotResnos) {
    const parsed = parsePDB(text, chain);
    const trace = parsed.residues.filter((r) => r.ca);
    if (trace.length < 4) return null;
    const hotSet = new Set((hotspotResnos || []).map(Number));
    trace.forEach((r, i) => { r.index = i; r.hot = hotSet.has(r.resno); });

    const ss = secondaryStructure(trace, parsed.helices, parsed.sheets);

    /* Unbroken stretches: a gap in the trace starts a new ribbon. */
    const segments = [];
    let seg = [];
    trace.forEach((r, i) => {
      if (i && (r.chain !== trace[i - 1].chain || dist(r.ca, trace[i - 1].ca) > 4.4)) {
        segments.push(seg);
        seg = [];
      }
      seg.push(r);
    });
    segments.push(seg);

    /* How buried each residue is, from its CA neighbourhood: a cheap stand-in
     * for ambient occlusion that keeps the core of the fold a shade darker. */
    trace.forEach((r) => {
      let near = 0;
      trace.forEach((o) => { if (o !== r && dist(o.ca, r.ca) < 10) near++; });
      r.occ = 1 - clamp01((near - 9) / 16);
    });

    const atoms = [];
    trace.forEach((r) => r.atoms.forEach((a) => { a.hot = r.hot; atoms.push(a); }));
    const cas = trace.map((r) => r.ca);
    const center = centroidOf(atoms.map((a) => a.pos));
    const hotResidues = trace.filter((r) => r.hot);
    const hotAtoms = atoms.filter((a) => a.hot);
    const patch = hotAtoms.length ? centroidOf(hotAtoms.map((a) => a.pos)) : null;
    const axis = principalAxis(cas, centroidOf(cas)) || [1, 0, 0];
    let radius = 0;
    atoms.forEach((a) => { radius = Math.max(radius, dist(a.pos, center) + a.r); });

    /* Without hotspots there is no binding face; look down the chain's
     * shortest dimension instead, so the page still gets a composed view. */
    const facing = patch && dist(patch, center) > 0.5
      ? patch
      : add(center, cross(axis, Math.abs(axis[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]));

    return {
      trace, ss, segments, atoms, center, patch: patch || center, axis, radius,
      basis: bindingFaceBasis(center, facing, axis),
      hot: hotResidues.map((r) => {
        const side = r.atoms.filter((a) => !BACKBONE[a.name]).map((a) => a.pos);
        return {
          resno: r.resno,
          code: `${ONE_LETTER[r.name] || r.name}${r.resno}`,
          ca: r.ca,
          tip: centroidOf(side) || r.ca,
        };
      }),
      atomCount: parsed.atomCount,
      hotspotAtomCount: hotAtoms.length,
    };
  }

  /* ---------------- shaders ---------------- */

  const COMMON_VERT = `
    uniform mat4 uProj;
    uniform mat3 uRot;
    uniform vec3 uTarget;
    uniform float uDist;
    uniform vec3 uAxis;
    uniform vec3 uCenter;
    uniform float uRadius;
  `;

  const LIGHT_UNIFORMS = `
    uniform vec3 uC0, uC1, uC2, uC3;
    uniform vec3 uPatchCol, uRimCol, uBandCol, uFogCol, uDotCol;
    uniform vec3 uLight, uFill;
    uniform float uSweep, uSweepI, uPatch, uFogNear, uFogFar;
    vec3 pal(float t) {
      t = clamp(t, 0.0, 1.0) * 3.0;
      if (t < 1.0) return mix(uC0, uC1, t);
      if (t < 2.0) return mix(uC1, uC2, t - 1.0);
      return mix(uC2, uC3, t - 2.0);
    }
    vec3 encode(vec3 c) {
      c = 1.0 - exp(-max(c, 0.0) * 1.55);
      return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));
    }
  `;

  const MESH_VERT = `#version 300 es
    precision highp float;
    layout(location = 0) in vec3 aPos;
    layout(location = 1) in vec3 aNormal;
    layout(location = 2) in vec4 aData;
    layout(location = 3) in vec3 aAnchor;
    ${COMMON_VERT}
    uniform float uGrow;
    out vec3 vView;
    out vec3 vN;
    out vec3 vModel;
    out vec4 vData;
    out float vS;
    void main() {
      vec3 p = mix(aAnchor, aPos, uGrow);
      vec3 v = uRot * (p - uTarget);
      v.z -= uDist;
      vView = v;
      vN = uRot * aNormal;
      vModel = p;
      vData = aData;
      vS = dot(p - uCenter, uAxis) / uRadius;
      gl_Position = uProj * vec4(v, 1.0);
    }`;

  const MESH_FRAG = `#version 300 es
    precision highp float;
    in vec3 vView;
    in vec3 vN;
    in vec3 vModel;
    in vec4 vData;
    in float vS;
    ${LIGHT_UNIFORMS}
    uniform vec3 uHot[${MAX_HOT}];
    uniform int uHotN;
    uniform float uStick;
    uniform float uDraw;
    out vec4 o;
    void main() {
      /* the opening: the chain is drawn from its first residue to its last */
      if (vData.x > uDraw) discard;
      vec3 N = normalize(vN);
      if (!gl_FrontFacing) N = -N;
      vec3 V = normalize(-vView);
      vec3 L = normalize(uLight);
      float ndl = dot(N, L);
      float diff = ndl * 0.5 + 0.5;
      diff *= diff;
      vec3 H = normalize(L + V);
      float ndh = max(dot(N, H), 0.0);
      float lit = smoothstep(-0.15, 0.25, ndl);
      float spec = (pow(ndh, 56.0) * 0.42 + pow(ndh, 380.0) * 1.3) * lit;
      float ndv = max(dot(N, V), 0.0);
      float fres = pow(max(1.0 - ndv, 0.0), 3.0);

      /* The chain runs through the cool ramp end to end; at grazing angles the
         colour slides a step further along it, like a thin film. */
      vec3 cool = mix(pal(vData.x), pal(vData.x + 0.24), fres * 0.7);
      float hot = max(smoothstep(0.3, 0.7, vData.y), uStick);
      vec3 base = mix(cool, uPatchCol * 0.8, hot * uPatch);

      float occ = mix(0.42, 1.0, vData.z);
      vec3 col = base * (0.07 + 1.05 * diff) * occ;
      col += base * uRimCol * max(dot(N, normalize(uFill)), 0.0) * 0.34;
      col += mix(vec3(1.0), uRimCol, 0.35) * spec;
      col += uRimCol * fres * (0.16 + 0.5 * smoothstep(-0.7, 0.4, ndl));

      /* A studio the molecule never sits in: one soft strip overhead and a
         thin one at the horizon, read off the reflection vector. It is what
         makes the ribbon look lacquered rather than painted. */
      vec3 R = reflect(-V, N);
      float studio = smoothstep(0.52, 0.96, R.y) * 0.34 + smoothstep(0.1, 0.0, abs(R.y + 0.18)) * 0.1;
      col += mix(base, uRimCol, 0.6) * studio * (0.35 + 0.65 * fres) * occ;

      /* The travelling band of light. */
      float bandAt = (vS - uSweep) / 0.085;
      float band = exp(-bandAt * bandAt) * uSweepI;
      col += mix(uBandCol, base, 0.4) * band * (0.05 + 0.44 * fres + 0.08 * diff);

      /* ...with a bright tip while it is being drawn. */
      float tipAt = (uDraw - vData.x) / 0.02;
      col += uBandCol * exp(-tipAt * tipAt) * step(uDraw, 1.0) * 0.85;

      /* The patch: emissive on the hotspot residues, and a warm spill onto
         whatever sits close to them. */
      float g = 0.0;
      for (int i = 0; i < ${MAX_HOT}; i++) {
        if (i >= uHotN) break;
        vec3 d = vModel - uHot[i];
        g += exp(-dot(d, d) / 22.0);
      }
      col += uPatchCol * min(g, 1.5) * uPatch * 0.1 * (0.4 + diff);
      col += uPatchCol * hot * uPatch * (0.1 + 0.3 * fres);

      float fog = smoothstep(uFogNear, uFogFar, -vView.z);
      col = mix(col, uFogCol, fog * 0.82);
      o = vec4(encode(col), 1.0);
    }`;

  const DOT_VERT = `#version 300 es
    precision highp float;
    layout(location = 0) in vec3 aPos;
    layout(location = 1) in vec3 aNormal;
    layout(location = 2) in vec4 aData;
    ${COMMON_VERT}
    uniform vec3 uLight;
    uniform float uPx, uDotR, uReveal, uShell, uSweep, uSweepI, uPatch, uFogNear, uFogFar;
    out vec4 vShade;     /* diffuse, band, hot, alpha */
    out float vSize;
    void main() {
      vec3 v = uRot * (aPos - uTarget);
      v.z -= uDist;
      vec3 N = uRot * aNormal;
      vec3 V = normalize(-v);
      float facing = dot(N, V);
      float s = dot(aPos - uCenter, uAxis) / uRadius;
      float bandAt = (s - uSweep) / 0.085;
      float band = exp(-bandAt * bandAt) * uSweepI;
      float reveal = smoothstep(0.0, 0.2, uReveal - s);
      float diff = dot(N, normalize(uLight)) * 0.5 + 0.5;
      float hot = aData.x;
      float fog = smoothstep(uFogNear, uFogFar, -v.z);
      /* A shell of glass: dense at the silhouette, thin where you look
         straight through it at the chain, and fainter still on the far side. */
      float front = smoothstep(-0.12, 0.12, facing);
      float rim = pow(max(1.0 - abs(facing), 0.0), 1.6);
      float alpha = reveal * uShell * mix(0.1, 0.2 + 0.8 * rim, front) * (1.0 - fog * 0.8);
      alpha *= mix(0.55, 1.0, aData.y);
      alpha = max(alpha, hot * reveal * uPatch * 0.72 * smoothstep(-0.5, 0.2, facing));
      float size = uDotR * (0.82 + 0.36 * aData.z) * (1.0 + 0.7 * band + 0.6 * hot * uPatch);
      float px = size * 2.0 * uPx / max(-v.z, 1.0);
      /* Below a pixel a point cannot get smaller, so it gets fainter instead. */
      alpha *= min(1.0, px * px);
      gl_PointSize = max(px, 1.0);
      vSize = max(px, 1.0);
      vShade = vec4(diff * diff, band, hot, alpha);
      gl_Position = uProj * vec4(v, 1.0);
      if (alpha < 0.004) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    }`;

  const DOT_FRAG = `#version 300 es
    precision highp float;
    in vec4 vShade;
    in float vSize;
    ${LIGHT_UNIFORMS}
    out vec4 o;
    void main() {
      vec2 q = gl_PointCoord * 2.0 - 1.0;
      float r = length(q);
      float disc = 1.0 - smoothstep(1.0 - 2.4 / vSize, 1.0, r);
      if (disc <= 0.0) discard;
      vec3 base = mix(uDotCol, uPatchCol, vShade.z * uPatch);
      vec3 col = base * (0.22 + 1.0 * vShade.x);
      col += uBandCol * vShade.y * 0.9;
      col += uPatchCol * vShade.z * uPatch * 0.12;
      float a = disc * vShade.w;
      o = vec4(encode(col) * a, a);
    }`;

  const QUAD_VERT = `#version 300 es
    precision highp float;
    out vec2 vUv;
    void main() {
      vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
      vUv = p;
      gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    }`;

  const BACKDROP_FRAG = `#version 300 es
    precision highp float;
    in vec2 vUv;
    uniform vec3 uBg0, uBg1, uBg2;
    uniform vec2 uGlow;      /* where the molecule sits, in uv */
    uniform vec2 uLightXY;
    uniform float uAspect;
    out vec4 o;
    void main() {
      vec2 d = vUv - uGlow;
      d.x *= uAspect;
      vec2 l = d - uLightXY * 0.16;
      float core = exp(-dot(l, l) * 2.6);
      float wide = exp(-dot(d, d) * 0.85);
      vec3 col = mix(uBg0, uBg1, wide * 0.85);
      col += uBg2 * core * 0.55;
      vec2 back = d + uLightXY * 0.22;
      col += uBg1 * exp(-dot(back, back) * 5.0) * 0.35;
      o = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
    }`;

  const BRIGHT_FRAG = `#version 300 es
    precision highp float;
    in vec2 vUv;
    uniform sampler2D uTex;
    uniform vec2 uTexel;
    out vec4 o;
    vec3 pick(vec2 uv) {
      vec3 c = texture(uTex, uv).rgb;
      float l = max(c.r, max(c.g, c.b));
      return c * smoothstep(0.62, 1.0, l);
    }
    void main() {
      vec3 c = pick(vUv + uTexel * vec2(-1.0, -1.0)) + pick(vUv + uTexel * vec2(1.0, -1.0))
             + pick(vUv + uTexel * vec2(-1.0, 1.0)) + pick(vUv + uTexel * vec2(1.0, 1.0));
      o = vec4(c * 0.25, 1.0);
    }`;

  const BLUR_FRAG = `#version 300 es
    precision highp float;
    in vec2 vUv;
    uniform sampler2D uTex;
    uniform vec2 uStep;
    out vec4 o;
    void main() {
      vec3 c = texture(uTex, vUv).rgb * 0.2270270270;
      c += (texture(uTex, vUv + uStep * 1.3846153846).rgb + texture(uTex, vUv - uStep * 1.3846153846).rgb) * 0.3162162162;
      c += (texture(uTex, vUv + uStep * 3.2307692308).rgb + texture(uTex, vUv - uStep * 3.2307692308).rgb) * 0.0702702703;
      o = vec4(c, 1.0);
    }`;

  const FINAL_FRAG = `#version 300 es
    precision highp float;
    in vec2 vUv;
    uniform sampler2D uScene, uBloom;
    uniform float uBloomK, uAspect, uTime;
    uniform vec2 uGlow;
    out vec4 o;
    float hash(vec2 p) {
      p = fract(p * vec2(123.34, 456.21));
      p += dot(p, p + 45.32);
      return fract(p.x * p.y);
    }
    void main() {
      vec3 c = texture(uScene, vUv).rgb;
      c += texture(uBloom, vUv).rgb * uBloomK;
      vec2 d = vUv - mix(vec2(0.5), uGlow, 0.5);
      d.x *= uAspect;
      c *= 1.0 - 0.42 * smoothstep(0.35, 1.25, length(d));
      /* A hair of noise, so the dark gradient never bands on a compressed video. */
      c += (hash(gl_FragCoord.xy + fract(uTime) * 61.0) - 0.5) * (1.6 / 255.0);
      o = vec4(c, 1.0);
    }`;

  /* ---------------- GL plumbing ---------------- */

  function compile(gl, type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error(`shader: ${log}`);
    }
    return shader;
  }

  function program(gl, vert, frag) {
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, vert));
    gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, frag));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(`link: ${gl.getProgramInfoLog(prog)}`);
    const uniforms = {};
    const n = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) {
      const info = gl.getActiveUniform(prog, i);
      const name = info.name.replace(/\[0\]$/, "");
      uniforms[name] = gl.getUniformLocation(prog, info.name);
    }
    return { prog, u: uniforms };
  }

  function vertexArray(gl, layout, index) {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    layout.forEach(([location, size, values]) => {
      const buffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(values), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(location);
      gl.vertexAttribPointer(location, size, gl.FLOAT, false, 0, 0);
    });
    if (index) {
      const buffer = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(index), gl.STATIC_DRAW);
    }
    gl.bindVertexArray(null);
    return vao;
  }

  function target(gl, w, h) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    return { tex, fbo, w, h };
  }

  /* ---------------- state ---------------- */

  let host = null;               /* the element the canvas lives in */
  let canvas = null;
  let gl = null;
  let model = null;
  let res = null;                /* GL resources */
  let labels = [];               /* { el, line, hot } */
  let labelLayer = null;
  let colors = null;
  let onChange = null;
  let labelText = {};

  let still = false;             /* reduced motion: one composed frame, no loop */
  let visible = true;
  let frame = 0;
  let lastTime = 0;
  let clock = 0;

  let beatTarget = 0;            /* where the scroll says we are */
  let beat = 0;                  /* where the picture is, easing toward it */
  let preset = null;             /* a camera preset, or null to follow the scroll */
  let baseYaw = START_YAW;
  let userYaw = 0;
  let userPitch = 0;
  let spinning = false;
  let spinAngle = 0;
  let lastReport = "";
  let introTime = 0;             /* s since the first frame; the chain draws itself over INTRO */
  const view = { w: 1, h: 1, cssW: 1, cssH: 1, ox: 0, oy: 0, frac: 1, wide: true };

  /* ---------------- colour ---------------- */

  function srgbToLinear(hex, fallback) {
    let h = String(hex || "").trim();
    if (!/^#([0-9a-f]{3}|[0-9a-f]{6})$/i.test(h)) h = fallback;
    if (h.length === 4) h = `#${h[1]}${h[1]}${h[2]}${h[2]}${h[3]}${h[3]}`;
    return [1, 3, 5].map((i) => {
      const c = parseInt(h.slice(i, i + 2), 16) / 255;
      return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
    });
  }

  function palette() {
    const cs = getComputedStyle(document.documentElement);
    const read = (name, fallback) => srgbToLinear(cs.getPropertyValue(name), fallback);
    return {
      bg0: read("--stage-0", "#04090c"),
      bg1: read("--stage-1", "#0a2630"),
      bg2: read("--stage-2", "#1b5a6b"),
      c0: read("--mol-0", "#6a5cff"),
      c1: read("--mol-1", "#2b86ff"),
      c2: read("--mol-2", "#17c8e0"),
      c3: read("--mol-3", "#8af5cf"),
      patch: read("--mol-patch", "#ff9152"),
      rim: read("--mol-rim", "#b6ecff"),
      band: read("--mol-band", "#d8fbff"),
      dot: read("--mol-dot", "#a9dcec"),
    };
  }

  /* ---------------- layout ---------------- */

  function resize() {
    if (!canvas) return;
    const rect = host.getBoundingClientRect();
    const cssW = Math.max(1, rect.width), cssH = Math.max(1, rect.height);
    let dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);
    const over = (cssW * dpr * cssH * dpr) / MAX_PIXELS;
    if (over > 1) dpr /= Math.sqrt(over);
    const w = Math.max(2, Math.round(cssW * dpr)), h = Math.max(2, Math.round(cssH * dpr));
    view.cssW = cssW; view.cssH = cssH;

    /* Where the molecule sits. Wide screens put it right of centre, clear of
     * the copy; narrow ones centre it in the upper part of the screen. */
    view.wide = cssW >= 900;
    view.ox = view.wide ? 0.4 : 0;
    view.frac = view.wide ? 0.6 : 0.94;

    if (w === view.w && h === view.h && res && res.sized) return;
    view.w = w; view.h = h;
    canvas.width = w; canvas.height = h;
    if (gl && res) allocateTargets();
  }

  function allocateTargets() {
    const { w, h } = view;
    if (res.sized) {
      [res.resolve, res.bloomA, res.bloomB].forEach((t) => { gl.deleteTexture(t.tex); gl.deleteFramebuffer(t.fbo); });
      gl.deleteRenderbuffer(res.color); gl.deleteRenderbuffer(res.depth); gl.deleteFramebuffer(res.scene);
    }
    const samples = Math.min(4, gl.getParameter(gl.MAX_SAMPLES));
    res.color = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, res.color);
    gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, gl.RGBA8, w, h);
    res.depth = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, res.depth);
    gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, gl.DEPTH_COMPONENT24, w, h);
    res.scene = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, res.scene);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, res.color);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, res.depth);
    res.resolve = target(gl, w, h);
    const bw = Math.max(2, w >> 2), bh = Math.max(2, h >> 2);
    res.bloomA = target(gl, bw, bh);
    res.bloomB = target(gl, bw, bh);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    res.sized = true;
  }

  function createResources() {
    res = {
      mesh: program(gl, MESH_VERT, MESH_FRAG),
      dots: program(gl, DOT_VERT, DOT_FRAG),
      backdrop: program(gl, QUAD_VERT, BACKDROP_FRAG),
      bright: program(gl, QUAD_VERT, BRIGHT_FRAG),
      blur: program(gl, QUAD_VERT, BLUR_FRAG),
      final: program(gl, QUAD_VERT, FINAL_FRAG),
      quad: gl.createVertexArray(),
      sized: false,
    };
    const mesh = (m) => ({
      vao: vertexArray(gl, [[0, 3, m.pos], [1, 3, m.nor], [2, 4, m.data], [3, 3, m.anchor]], m.idx),
      count: m.idx.length,
    });
    res.ribbon = mesh(model.geometry.ribbon);
    res.sticks = mesh(model.geometry.sticks);
    const d = model.geometry.dots;
    res.dotCloud = { vao: vertexArray(gl, [[0, 3, d.pos], [1, 3, d.nor], [2, 4, d.data]]), count: d.count };
    allocateTargets();
  }

  /* ---------------- the frame ---------------- */

  /** Everything the scroll position decides, as one plain object. */
  function choreography(b) {
    if (still) {
      return {
        yaw: STILL.yaw, zoom: STILL.zoom, focus: STILL.focus, sweep: 2, sweepI: 0, reveal: 3, shell: 0.9,
        patch: 1, grow: 1, lightAz: 0.6, lightEl: 0.5,
      };
    }
    const toFace = ramp(b, 0, 1);
    return {
      yaw: b <= 1 ? lerp(START_YAW, 0, toFace) : lerp(0, END_YAW, ramp(b, 1, 2)),
      zoom: lerp(1, 1.32, ramp(b, 0.25, 1)) - 0.16 * ramp(b, 1.15, 2),
      focus: 0.7 * ramp(b, 0.35, 1) - 0.25 * ramp(b, 1.15, 2),
      /* The band crosses the molecule once, between the opening and the patch. */
      sweep: lerp(-1.35, 1.35, clamp01((b - 0.06) / 0.7)),
      sweepI: ramp(b, 0.04, 0.16) * (1 - ramp(b, 0.66, 0.8)),
      reveal: lerp(-1.35, 1.6, clamp01((b - 0.06) / 0.7)),
      shell: 0.92 - 0.3 * ramp(b, 0.8, 1.1),
      patch: ramp(b, 0.55, 0.95),
      grow: ramp(b, 0.72, 1.0),
      lightAz: lerp(-1.5, 0.55, ramp(b, 0, 1)) + 0.75 * ramp(b, 1, 2),
      lightEl: lerp(0.3, 0.55, toFace),
    };
  }

  function rotation(yaw, pitch) {
    const [bx, by, bz] = model.basis;
    const c = Math.cos(yaw), s = Math.sin(yaw);
    const x = [c * bx[0] + s * bz[0], c * bx[1] + s * bz[1], c * bx[2] + s * bz[2]];
    const z = [-s * bx[0] + c * bz[0], -s * bx[1] + c * bz[1], -s * bx[2] + c * bz[2]];
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const y = [cp * by[0] - sp * z[0], cp * by[1] - sp * z[1], cp * by[2] - sp * z[2]];
    const z2 = [sp * by[0] + cp * z[0], sp * by[1] + cp * z[1], sp * by[2] + cp * z[2]];
    /* A fixed roll, so the chain sits on a diagonal rather than flat. */
    const roll = -0.3, cr = Math.cos(roll), sr = Math.sin(roll);
    const x3 = [cr * x[0] - sr * y[0], cr * x[1] - sr * y[1], cr * x[2] - sr * y[2]];
    const y3 = [sr * x[0] + cr * y[0], sr * x[1] + cr * y[1], sr * x[2] + cr * y[2]];
    return [x3, y3, z2];
  }

  function frameState(dt) {
    const c = choreography(beat);
    let targetYaw = c.yaw;
    let sway = 0, bob = 0;
    if (!still) {
      const calm = 1 - 0.82 * ramp(beat, 0, 0.9);
      sway = Math.sin(clock * 0.42) * 0.3 * calm + Math.sin(clock * 0.17) * 0.05;
      bob = Math.sin(clock * 0.31 + 1.3) * 0.07 * calm;
    }
    if (preset != null) { targetYaw = preset; sway *= 0.25; }
    /* The opening draw-in. Skipped for the still frame, and for a page that
     * loads already scrolled past the opening. */
    introTime += dt;
    if (still || beat > 0.2) introTime = INTRO;
    const drawn = Math.min(1, introTime / INTRO);
    c.draw = drawn >= 1 ? 2 : 1.04 * (1 - Math.pow(1 - drawn, 2.4));
    /* the key light is never quite still either */
    if (!still) c.lightAz += Math.sin(clock * 0.47) * 0.16 * (1 - 0.6 * ramp(beat, 0, 1));
    const k = dt > 0 ? 1 - Math.exp(-dt / 0.22) : 1;
    baseYaw += (targetYaw - baseYaw) * k;
    if (spinning) spinAngle += dt * SPIN_RATE;

    const yaw = baseYaw + sway + userYaw + spinAngle;
    const pitch = 0.1 + bob + userPitch;
    const rot = rotation(yaw, pitch);

    /* On a narrow screen the molecule has the top of the first screen to
     * itself, then drops to the middle once the title has scrolled away and
     * the copy arrives as cards over it. */
    const settle = view.wide || still ? 1 : ramp(beat, 0.08, 0.7);
    const oy = view.wide ? -0.02 : lerp(0.4, 0.1, settle);
    const fracY = view.wide ? 0.9 : lerp(0.44, 0.7, settle);
    view.oy = oy;

    const focusPoint = mix3(model.center, model.patch, clamp01(c.focus));
    const aspect = view.w / view.h;
    const half = FOV / 2;
    const fitV = model.radius / Math.sin(Math.atan(Math.tan(half) * fracY));
    const fitH = model.radius / Math.sin(Math.atan(Math.tan(half) * aspect * view.frac));
    const distance = (Math.max(fitV, fitH) * 0.74) / c.zoom;
    const near = Math.max(1, distance - model.radius * 1.7), far = distance + model.radius * 1.7;
    const f = 1 / Math.tan(half);
    const proj = new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      -view.ox, -view.oy, (far + near) / (near - far), -1,
      0, 0, (2 * far * near) / (near - far), 0,
    ]);
    const light = [
      Math.sin(c.lightAz) * Math.cos(c.lightEl),
      Math.sin(c.lightEl),
      Math.cos(c.lightAz) * Math.cos(c.lightEl),
    ];
    return { c, yaw, pitch, rot, focusPoint, distance, near, far, proj, light, aspect, f };
  }

  function setCommon(p, s) {
    const u = p.u;
    gl.uniformMatrix4fv(u.uProj, false, s.proj);
    const [x, y, z] = s.rot;
    gl.uniformMatrix3fv(u.uRot, false, new Float32Array([x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]]));
    gl.uniform3fv(u.uTarget, s.focusPoint);
    gl.uniform1f(u.uDist, s.distance);
    gl.uniform3fv(u.uAxis, model.axis);
    gl.uniform3fv(u.uCenter, model.center);
    gl.uniform1f(u.uRadius, model.radius);
    gl.uniform3fv(u.uLight, s.light);
    gl.uniform1f(u.uSweep, s.c.sweep);
    gl.uniform1f(u.uSweepI, s.c.sweepI);
    gl.uniform1f(u.uPatch, s.c.patch);
    gl.uniform1f(u.uFogNear, s.distance - model.radius * 0.5);
    gl.uniform1f(u.uFogFar, s.distance + model.radius * 1.5);
    if (u.uC0) {
      gl.uniform3fv(u.uC0, colors.c0); gl.uniform3fv(u.uC1, colors.c1);
      gl.uniform3fv(u.uC2, colors.c2); gl.uniform3fv(u.uC3, colors.c3);
    }
    if (u.uPatchCol) gl.uniform3fv(u.uPatchCol, colors.patch);
    if (u.uRimCol) gl.uniform3fv(u.uRimCol, colors.rim);
    if (u.uBandCol) gl.uniform3fv(u.uBandCol, colors.band);
    if (u.uFogCol) gl.uniform3fv(u.uFogCol, colors.bg0);
    if (u.uDotCol) gl.uniform3fv(u.uDotCol, colors.dot);
    if (u.uFill) gl.uniform3fv(u.uFill, [-s.light[0] * 0.8, 0.35, -Math.abs(s.light[2]) * 0.6 - 0.25]);
  }

  function draw(dt) {
    const s = frameState(dt);
    const { w, h } = view;
    const glow = [0.5 + view.ox / 2, 0.5 + view.oy / 2];

    gl.bindFramebuffer(gl.FRAMEBUFFER, res.scene);
    gl.viewport(0, 0, w, h);
    gl.disable(gl.BLEND);
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.clearDepth(1);
    gl.clear(gl.DEPTH_BUFFER_BIT | gl.COLOR_BUFFER_BIT);

    gl.bindVertexArray(res.quad);
    gl.useProgram(res.backdrop.prog);
    gl.uniform3fv(res.backdrop.u.uBg0, colors.bg0);
    gl.uniform3fv(res.backdrop.u.uBg1, colors.bg1);
    gl.uniform3fv(res.backdrop.u.uBg2, colors.bg2);
    gl.uniform2fv(res.backdrop.u.uGlow, glow);
    gl.uniform2f(res.backdrop.u.uLightXY, s.light[0], s.light[1]);
    gl.uniform1f(res.backdrop.u.uAspect, s.aspect);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.useProgram(res.mesh.prog);
    setCommon(res.mesh, s);
    const hot = new Float32Array(MAX_HOT * 3);
    const nHot = Math.min(MAX_HOT, model.hot.length);
    for (let i = 0; i < nHot; i++) hot.set(model.hot[i].tip, i * 3);
    gl.uniform3fv(res.mesh.u.uHot, hot);
    gl.uniform1i(res.mesh.u.uHotN, nHot);
    gl.uniform1f(res.mesh.u.uGrow, 1);
    gl.uniform1f(res.mesh.u.uStick, 0);
    gl.uniform1f(res.mesh.u.uDraw, s.c.draw);
    gl.bindVertexArray(res.ribbon.vao);
    gl.drawElements(gl.TRIANGLES, res.ribbon.count, gl.UNSIGNED_INT, 0);
    if (s.c.grow > 0.002 && res.sticks.count) {
      gl.uniform1f(res.mesh.u.uGrow, s.c.grow);
      gl.uniform1f(res.mesh.u.uStick, 1);
      gl.uniform1f(res.mesh.u.uDraw, 2);
      gl.bindVertexArray(res.sticks.vao);
      gl.drawElements(gl.TRIANGLES, res.sticks.count, gl.UNSIGNED_INT, 0);
    }

    if (res.dotCloud.count) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.useProgram(res.dots.prog);
      setCommon(res.dots, s);
      gl.uniform1f(res.dots.u.uPx, (h / 2) * s.f);
      gl.uniform1f(res.dots.u.uDotR, DOT_RADIUS);
      gl.uniform1f(res.dots.u.uReveal, s.c.reveal);
      gl.uniform1f(res.dots.u.uShell, s.c.shell);
      gl.bindVertexArray(res.dotCloud.vao);
      gl.drawArrays(gl.POINTS, 0, res.dotCloud.count);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }

    /* Resolve the multisampled scene, then bloom at quarter size. */
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, res.scene);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, res.resolve.fbo);
    gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.COLOR_BUFFER_BIT, gl.NEAREST);

    gl.disable(gl.DEPTH_TEST);
    gl.bindVertexArray(res.quad);
    gl.activeTexture(gl.TEXTURE0);
    const pass = (prog, dst, tex) => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, dst ? dst.fbo : null);
      gl.viewport(0, 0, dst ? dst.w : w, dst ? dst.h : h);
      gl.useProgram(prog.prog);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.uniform1i(prog.u.uTex, 0);
    };
    pass(res.bright, res.bloomA, res.resolve.tex);
    gl.uniform2f(res.bright.u.uTexel, 1 / w, 1 / h);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    [1, 2.2].forEach((spread) => {
      pass(res.blur, res.bloomB, res.bloomA.tex);
      gl.uniform2f(res.blur.u.uStep, spread / res.bloomA.w, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      pass(res.blur, res.bloomA, res.bloomB.tex);
      gl.uniform2f(res.blur.u.uStep, 0, spread / res.bloomA.h);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    });

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, w, h);
    gl.useProgram(res.final.prog);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, res.resolve.tex);
    gl.uniform1i(res.final.u.uScene, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, res.bloomA.tex);
    gl.uniform1i(res.final.u.uBloom, 1);
    gl.uniform1f(res.final.u.uBloomK, 0.7);
    gl.uniform1f(res.final.u.uAspect, s.aspect);
    gl.uniform1f(res.final.u.uTime, still ? 0 : clock);
    gl.uniform2fv(res.final.u.uGlow, glow);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindVertexArray(null);

    placeLabels(s);
    report(s);
  }

  /* ---------------- labels ---------------- */

  function project(s, p) {
    const d = sub(p, s.focusPoint);
    const [x, y, z] = s.rot;
    const vx = dot(x, d), vy = dot(y, d), vz = dot(z, d) - s.distance;
    const nx = (s.f / s.aspect) * vx / -vz + view.ox;
    const ny = s.f * vy / -vz + view.oy;
    return [(nx * 0.5 + 0.5) * view.cssW, (1 - (ny * 0.5 + 0.5)) * view.cssH, vz];
  }

  function buildLabels() {
    labelLayer = document.createElement("div");
    labelLayer.className = "viewer-labels";
    labelLayer.setAttribute("aria-hidden", "true");
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", "viewer-leaders");
    labelLayer.appendChild(svg);
    labels = model.hot.map((hot) => {
      const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
      svg.appendChild(line);
      const el = document.createElement("span");
      el.className = "viewer-label";
      el.textContent = labelText[hot.resno] || hot.code;
      labelLayer.appendChild(el);
      return { el, line, hot };
    });
    host.appendChild(labelLayer);
  }

  /**
   * Residue labels are HTML, placed each frame from the same projection the
   * shader uses: type stays sharp at any pixel ratio, and a label is pushed
   * out from the patch's centre so its leader never crosses the patch.
   */
  function placeLabels(s) {
    if (!labelLayer) return;
    const alpha = clamp01((s.c.grow - 0.35) / 0.5);
    labelLayer.style.opacity = alpha.toFixed(3);
    if (alpha <= 0) return;
    const centre = project(s, model.patch);
    const reach = Math.max(58, Math.min(view.cssW, view.cssH) * 0.11);
    const placed = labels.map((l) => {
      const p = project(s, l.hot.tip);
      let dx = p[0] - centre[0], dy = p[1] - centre[1];
      const d = Math.hypot(dx, dy) || 1;
      dx /= d; dy /= d;
      return { l, p, x: p[0] + dx * reach, y: p[1] + dy * reach };
    });
    /* Two passes of vertical separation is enough for a handful of labels. */
    for (let pass = 0; pass < 3; pass++) {
      placed.sort((a, b) => a.y - b.y);
      for (let i = 1; i < placed.length; i++) {
        const a = placed[i - 1], b = placed[i];
        if (Math.abs(a.x - b.x) < 76 && b.y - a.y < 26) {
          const push = (26 - (b.y - a.y)) / 2;
          a.y -= push; b.y += push;
        }
      }
    }
    placed.forEach(({ l, p, x, y }) => {
      l.el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translate(-50%, -50%)`;
      l.line.setAttribute("x1", p[0].toFixed(1));
      l.line.setAttribute("y1", p[1].toFixed(1));
      l.line.setAttribute("x2", x.toFixed(1));
      l.line.setAttribute("y2", y.toFixed(1));
    });
  }

  /* ---------------- readout ---------------- */

  function report(s) {
    if (!onChange) return;
    const deg = (rad) => {
      let d = Math.round((rad * 180) / Math.PI) % 360;
      if (d < 0) d += 360;
      return d;
    };
    const state = {
      turn: deg(s.yaw),
      light: deg(s.c.lightAz),
      surface: Math.round(clamp01((s.c.reveal + 1.35) / 2.7) * 100),
      camera: spinning ? "spinning" : (userYaw || userPitch) ? "dragged" : preset != null ? "preset" : still ? "still" : "scroll",
    };
    const key = `${state.turn}|${state.light}|${state.surface}|${state.camera}`;
    if (key === lastReport) return;
    lastReport = key;
    onChange(state);
  }

  /* ---------------- the loop ---------------- */

  function tick(now) {
    frame = 0;
    if (!gl || !res) return;
    const dt = lastTime ? Math.min(0.1, (now - lastTime) / 1000) : 0;
    lastTime = now;
    clock += dt;
    beat += (beatTarget - beat) * (dt > 0 ? 1 - Math.exp(-dt / FOLLOW_TAU) : 1);
    if (Math.abs(beatTarget - beat) < 0.0004) beat = beatTarget;
    draw(dt);
    if (!still && visible && !document.hidden) frame = requestAnimationFrame(tick);
    else lastTime = 0;
  }

  /** Ask for a frame: the loop if motion is allowed, a single draw if not. */
  function invalidate() {
    if (!gl || !res || frame) return;
    frame = requestAnimationFrame(tick);
  }

  /* ---------------- fallback: a 2D trace ---------------- */

  function drawTrace2D() {
    const ctx = canvas.getContext("2d");
    if (!ctx) return false;
    const rect = host.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    const wide = rect.width >= 900;
    const cx = canvas.width * (wide ? 0.7 : 0.5), cy = canvas.height * (wide ? 0.5 : 0.3);
    const span = Math.min(canvas.width * (wide ? 0.6 : 0.94), canvas.height * (wide ? 0.9 : 0.44));
    const k = (span / 2 / model.radius) * 1.1;
    const [x, y, z] = model.basis;
    const pts = model.trace.map((r) => {
      const d = sub(r.ca, model.center);
      return { x: cx + dot(x, d) * k, y: cy - dot(y, d) * k, z: dot(z, d), hot: r.hot, t: r.index / (model.trace.length - 1) };
    });
    const cs = getComputedStyle(document.documentElement);
    const stops = ["--mol-0", "--mol-1", "--mol-2", "--mol-3"].map((n) => cs.getPropertyValue(n).trim() || "#39b6d8");
    const patch = cs.getPropertyValue("--mol-patch").trim() || "#ff9152";
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.lineCap = "round";
    const order = pts.slice(1).map((p, i) => ({ a: pts[i], b: p })).sort((m, n) => (m.a.z + m.b.z) - (n.a.z + n.b.z));
    order.forEach(({ a, b }) => {
      const depth = clamp01((a.z + b.z) / (2 * model.radius) * 0.5 + 0.5);
      ctx.globalAlpha = 0.35 + 0.65 * depth;
      ctx.lineWidth = (2 + 4 * depth) * dpr;
      ctx.strokeStyle = a.hot || b.hot ? patch : stops[Math.min(3, Math.floor(a.t * 4))];
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    });
    ctx.globalAlpha = 1;
    return true;
  }

  /* ---------------- init ---------------- */

  async function init({ containerId, pdbUrl, hotspotResnos, hotspotLabels, chain, reducedMotion, onStateChange }) {
    host = document.getElementById(containerId);
    if (!host) return false;
    onChange = onStateChange || null;
    labelText = hotspotLabels || {};
    still = !!reducedMotion;

    const response = await fetch(pdbUrl, { cache: "no-cache" });
    if (!response.ok) return false;
    model = buildModel(await response.text(), chain, hotspotResnos);
    if (!model) return false;

    const info = {
      ok: true,
      atomCount: model.atomCount,
      chainResidueCount: model.trace.length,
      hotspotAtomCount: model.hotspotAtomCount,
      mode: "webgl",
    };

    canvas = document.createElement("canvas");
    host.appendChild(canvas);
    gl = canvas.getContext("webgl2", {
      alpha: false, antialias: false, depth: false, stencil: false,
      powerPreference: "high-performance", preserveDrawingBuffer: false,
    });

    if (!gl) {
      /* No WebGL2: the chain trace, flat, on the binding face. */
      info.mode = "2d";
      if (!drawTrace2D()) return false;
      new ResizeObserver(() => drawTrace2D()).observe(host);
      return info;
    }

    model.geometry = { ribbon: buildRibbon(model), sticks: buildSticks(model), dots: buildDots(model) };
    colors = palette();
    resize();
    try {
      createResources();
    } catch (err) {
      /* A driver that advertises WebGL2 and then rejects a shader still gets
       * the flat trace rather than an empty stage. */
      gl = null;
      canvas.remove();
      canvas = document.createElement("canvas");
      host.appendChild(canvas);
      info.mode = "2d";
      if (!drawTrace2D()) return false;
      return info;
    }
    buildLabels();

    canvas.addEventListener("webglcontextlost", (e) => {
      e.preventDefault();
      if (frame) cancelAnimationFrame(frame);
      frame = 0;
      res = null;
    });
    canvas.addEventListener("webglcontextrestored", () => {
      createResources();
      invalidate();
    });

    new ResizeObserver(() => { resize(); invalidate(); }).observe(host);
    if (typeof IntersectionObserver !== "undefined") {
      new IntersectionObserver((entries) => {
        visible = entries[entries.length - 1].isIntersecting;
        if (visible) invalidate();
      }).observe(host);
    }
    document.addEventListener("visibilitychange", () => { if (!document.hidden) invalidate(); });

    bindDrag();

    beat = beatTarget;
    baseYaw = choreography(beat).yaw;
    invalidate();
    return info;
  }

  /** Drag turns the molecule on top of whatever the scroll is doing. */
  function bindDrag() {
    let dragging = null;
    canvas.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      dragging = { x: e.clientX, y: e.clientY, id: e.pointerId };
      try { canvas.setPointerCapture(e.pointerId); } catch (_) { /* not capturable */ }
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!dragging || e.pointerId !== dragging.id) return;
      userYaw += (e.clientX - dragging.x) * 0.0062;
      userPitch = Math.max(-1.3, Math.min(1.3, userPitch + (e.clientY - dragging.y) * 0.0062));
      dragging.x = e.clientX; dragging.y = e.clientY;
      invalidate();
    });
    const end = (e) => { if (dragging && e.pointerId === dragging.id) dragging = null; };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);
  }

  /* ---------------- the scroll driver ---------------- */

  /**
   * @param {number} b the page's position in beats: 0 at the opening, 1 with
   *                   the first beat centred, 2 with the second, and so on.
   */
  function setProgress(b) {
    beatTarget = Math.max(0, Math.min(2, b));
    invalidate();
  }

  /* ---------------- controls ---------------- */

  /** `turn` is radians about screen-up from the binding face; null hands the camera back to the scroll. */
  function setTurn(turn) {
    if (spinning) toggleSpin();
    preset = turn;
    userYaw = 0;
    userPitch = 0;
    /* Unwind whole turns, so a preset is never more than half a turn away. */
    const target = turn == null ? choreography(beat).yaw : turn;
    baseYaw = target + Math.atan2(Math.sin(baseYaw - target), Math.cos(baseYaw - target));
    if (still) baseYaw = target;
    invalidate();
  }

  function toggleSpin() {
    spinning = !spinning;
    if (!spinning) {
      baseYaw += spinAngle;
      spinAngle = 0;
      const target = preset == null ? choreography(beat).yaw : preset;
      baseYaw = target + Math.atan2(Math.sin(baseYaw - target), Math.cos(baseYaw - target));
    }
    /* A spin the reader asked for runs even when the page's own motion is off. */
    if (spinning && still) {
      const loop = (now) => {
        if (!spinning || !gl || !res) { lastTime = 0; return; }
        const dt = lastTime ? Math.min(0.1, (now - lastTime) / 1000) : 0;
        lastTime = now;
        draw(dt);
        requestAnimationFrame(loop);
      };
      requestAnimationFrame(loop);
    }
    invalidate();
    return spinning;
  }

  function refreshTheme() {
    if (!model) return;
    if (!gl) { drawTrace2D(); return; }
    colors = palette();
    invalidate();
  }

  return {
    init, setProgress, setTurn, toggleSpin, refreshTheme,
    isSpinning: () => spinning,
  };
})();

window.PipelineViewer = PipelineViewer;
