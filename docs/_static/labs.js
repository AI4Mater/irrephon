/* Interactive figures of the manual. A page asks for one with <div class="lab" data-lab="NAME">.
   The first part is plain arithmetic, which tests/test_docs.py compares with Python.
   The second part draws. No other library is needed. */
"use strict";

const physics = (() => {
  const THZ = 15.633302;                       // sqrt(eV/Å²/amu) to THz
  const LIGHT = 23, HEAVY = 35.5, K = 5, G = -30;  // the chain of chapter 0
  const turn = (x) => [Math.cos(2 * Math.PI * x), Math.sin(2 * Math.PI * x)];
  const mul = (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
  const conj = (a) => [a[0], -a[1]];
  const size = (a) => Math.hypot(a[0], a[1]);

  /* Both modes of the chain. springs[n] joins atoms 2n+1 half cells apart. */
  function chain(q, { springs = [K], light = LIGHT, heavy = HEAVY } = {}) {
    let total = 0, off = [0, 0];
    springs.forEach((k, n) => {
      const a = turn(q * n), b = turn(-q * (n + 1));
      total += 2 * k;
      off = [off[0] - k * (a[0] + b[0]), off[1] - k * (a[1] + b[1])];
    });
    const a = total / light, d = total / heavy, b = off.map((x) => x / Math.sqrt(light * heavy));
    const half = Math.hypot((a - d) / 2, size(b));
    return [(a + d) / 2 - half, (a + d) / 2 + half].map((value, j) => {
      let e = [[j, 0], [1 - j, 0]];            // the light atom has the higher diagonal entry
      if (size(b) > 1e-9) {
        const norm = Math.hypot(size(b), value - a);
        const phase = conj(b).map((x) => x / size(b));
        e = [[size(b) / norm, 0], phase.map((x) => x * (value - a) / norm)];
      }
      const masses = [light, heavy];
      return {
        frequency: Math.sign(value) * THZ * Math.sqrt(Math.abs(value)),  // negative stands for imaginary
        u: e.map((x, i) => x.map((y) => y / Math.sqrt(masses[i]))),
      };
    });
  }

  /* Stiffnesses that a supercell of n cells returns: copies add up at the shortest distance. */
  function fold(springs, n) {
    const result = new Array(n).fill(0);
    springs.forEach((k, m) => {
      const length = 2 * m + 1, rest = length % (2 * n);
      result[(Math.min(rest, 2 * n - rest) - 1) / 2] += k;
    });
    return result;
  }

  /* The three pattern amplitudes of [light, heavy, light, heavy] in two cells. */
  function amplitudes(u) {
    return [(u[0] - u[1] + u[2] - u[3]) / (2 * Math.SQRT2), (u[0] - u[2]) / 2, (u[1] - u[3]) / 2];
  }

  /* Cubic coupling of one optical phonon q0 to two acoustic phonons q1 and q0-q1:
     the contributions of the two bonds in a cell. */
  function coupling(q0, q1, options) {
    const stretch = (q, u) => [
      [u[1][0] - u[0][0], u[1][1] - u[0][1]],
      mul(turn(q), u[0]).map((x, i) => x - u[1][i]),
    ];
    const first = stretch(q0, chain(q0, options)[1].u);
    const second = stretch(q1, chain(q1, options)[0].u);
    const third = stretch(q0 - q1, chain(q0 - q1, options)[0].u);
    return [0, 1].map((k) => mul(mul(first[k], conj(second[k])), conj(third[k])).map((x) => G * x));
  }

  /* All q1 between -1/2 and 1/2 where the two acoustic frequencies add up to the optical one. */
  function decays(q0, options) {
    const target = chain(q0, options)[1].frequency;
    const miss = (q) => chain(q, options)[0].frequency + chain(q0 - q, options)[0].frequency - target;
    const found = [], steps = 400;
    // An extremum can touch the target at the zone edge without a sign change.
    // Keep one representative of the periodic endpoint and record exact grid hits.
    function record(a) {
      const bonds = coupling(q0, a, options);
      const sum = [bonds[0][0] + bonds[1][0], bonds[0][1] + bonds[1][1]];
      const scale = size(bonds[0]) + size(bonds[1]);
      found.push({ q: a, bonds, strength: scale < 1e-12 ? 0 : size(sum) / scale });
    }
    for (let i = 0; i < steps; i++) {
      let a = -0.5 + i / steps, b = a + 1 / steps;
      const left = miss(a), right = miss(b);
      if (Math.abs(left) < 1e-10) record(a);
      if (Math.abs(left) < 1e-10 || Math.abs(right) < 1e-10 || left * right >= 0) continue;
      for (let k = 0; k < 50; k++) {
        const middle = (a + b) / 2;
        if (miss(a) * miss(middle) <= 0) b = middle; else a = middle;
      }
      record(a);
    }
    return found;
  }

  /* Central difference of the force of a Morse spring. */
  const MORSE = { depth: 2, inverse: 1.5 };
  function morseForce(x) {
    const z = Math.exp(-MORSE.inverse * x);
    return -2 * MORSE.depth * MORSE.inverse * (1 - z) * z;
  }
  const morseStiffness = 2 * MORSE.depth * MORSE.inverse ** 2;
  const stiffness = (h) => -(morseForce(h) - morseForce(-h)) / (2 * h);

  /* Longitudinal frequency of the ionic crystal of chapter 4, exercise 2. */
  function longitudinal(charge, epsilon) {
    const volume = 2 * 2.83 ** 3, reduced = 22.99 * 35.45 / (22.99 + 35.45);
    const field = 4 * Math.PI * 14.399645 * charge ** 2 / (volume * epsilon * reduced);
    return Math.sqrt(3.473489 ** 2 + field * THZ ** 2);
  }

  /* Displacements of the triangle, one [x, y] per corner. */
  const CORNERS = [90, 210, 330];
  const ray = (degrees) => [Math.cos(degrees * Math.PI / 180), Math.sin(degrees * Math.PI / 180)];
  const PATTERNS = {
    breathing: CORNERS.map(ray),
    rotation: CORNERS.map((a) => ray(a + 90)),
    "partner 1": CORNERS.map((a) => ray(270 - a)),
    "partner 2": CORNERS.map((a) => ray(180 - a)),
    "shift x": CORNERS.map(() => [1, 0]),
    "shift y": CORNERS.map(() => [0, 1]),
  };
  /* An operation is {turn: degrees} or {mirror: degrees of the mirror line}. */
  function matrix(operation) {
    if (operation.mirror === undefined) {
      const [c, s] = ray(operation.turn);
      return [[c, -s], [s, c]];
    }
    const [c, s] = ray(2 * operation.mirror);
    return [[c, s], [s, -c]];
  }
  const act = (m, v) => [m[0][0] * v[0] + m[0][1] * v[1], m[1][0] * v[0] + m[1][1] * v[1]];
  function operate(operation, pattern) {
    const m = matrix(operation), result = [];
    CORNERS.forEach((angle, i) => {
      const place = act(m, ray(angle));
      const target = CORNERS.findIndex((b) => Math.hypot(ray(b)[0] - place[0], ray(b)[1] - place[1]) < 1e-6);
      result[target] = act(m, pattern[i]);
    });
    return result;
  }
  function expand(pattern) {
    return Object.fromEntries(Object.entries(PATTERNS).map(([name, basis]) =>
      [name, basis.reduce((sum, v, i) => sum + v[0] * pattern[i][0] + v[1] * pattern[i][1], 0) / 3]));
  }

  // Each translated term in a three-wave product carries the sum of the phases.
  function phases(indices, n) {
    const sum = indices.reduce((a, b) => a + b, 0);
    return Array.from({ length: n }, (_, r) => turn(r * sum / n));
  }

  // Square lattice. Work in integer twelfths to identify boundary copies exactly.
  function star(h, k) {
    const wrap = (a) => a === -6 ? 6 : a;  // (-6, 6] for inputs in [-6, 6]
    const images = [[h,k], [-k,h], [-h,-k], [k,-h], [h,-k], [-h,k], [k,h], [-k,-h]];
    const same = images.map(([x,y]) => wrap(x) === wrap(h) && wrap(y) === wrap(k));
    const arms = new Map(images.map(([x,y]) => [[wrap(x), wrap(y)].join(), [wrap(x), wrap(y)]]));
    return { images, same, arms: [...arms.values()] };
  }

  // Primitive translations in the plane. The third direction is unchanged.
  const cells = { primitive: [[1,0],[0,1]], tilted: [[1,-1],[1,1]], square: [[2,0],[0,2]] };
  function repeating(name, pair) {
    const [a,b] = cells[name];
    const allowed = [a,b].map(([x,y]) => pair ? x % 2 === 0 && y % 2 === 0 : (x+y) % 2 === 0);
    return { allowed, count: Math.abs(a[0]*b[1] - a[1]*b[0]) };
  }

  // Chain of chapter 0, reference period 4 Å. Strain stretches both bonds equally.
  function strained(s, g) {
    const extension = 2 * s, stiffness = K + g * extension;
    const frequency = chain(0, { springs: [stiffness] })[1].frequency;
    return { extension, stiffness, frequency, gamma: -g / K };
  }

  // Chapter 5: the chain in the quasiharmonic approximation. Energies in eV per cell, strain s, period 4 Å.
  const REST = Array.from({ length: 50 }, (_, i) => chain((i + 0.5) / 50).map((m) => m.frequency)).flat();
  function quasiharmonic(temperature, g) {
    const h = 4.135667696e-3, kT = 8.617333e-5 * temperature;
    const still = (s) => 4 * K * s * s + 8 * g * s ** 3 / 3;
    const scale = (s) => Math.sqrt(1 + 2 * g * s / K);
    const phonons = (s) => REST.reduce((sum, f) => {
      const e = h * f * scale(s);
      return sum + e / 2 + (kT ? kT * Math.log(1 - Math.exp(-e / kT)) : 0);
    }, 0) / 50;
    const slope = (s) => 8 * K * s + 8 * g * s * s + g / (K + 2 * g * s) * REST.reduce((sum, f) => {
      const e = h * f * scale(s);
      return sum + e * (0.5 + (kT ? 1 / Math.expm1(e / kT) : 0));
    }, 0) / 50;
    let a = -0.02, b = 0.03;                   // the slope changes sign once in this range
    for (let k = 0; k < 40; k++) { const m = (a + b) / 2; if (slope(m) < 0) a = m; else b = m; }
    const strain = (a + b) / 2, d = 1e-5;
    return { still, phonons, strain, stiffness: (slope(strain + d) - slope(strain - d)) / (2 * d) };
  }

  // 1D RTA weight C v² τ in units of k_B nm²/ps. For period a, v = a df/dq.
  function heat(q, branch, temperature, lifetime) {
    const f = (p) => chain(p)[branch].frequency;
    const frequency = f(q), step = 1e-5;
    const slope = (f(q + step) - f(q - step)) / (2 * step);
    const x = 47.99243 * frequency / temperature; // h/k_B in K/THz
    const capacity = x ? (x / (2 * Math.sinh(x / 2))) ** 2 : 1;
    const speed = branch === 0 && q === 0 ? NaN : 0.4 * slope;
    return { frequency, slope, speed, capacity, weight: capacity * speed ** 2 * lifetime };
  }

  // Chapter 2: Schur's lemma block-diagonalization on rocksalt (Gamma, L, X).
  const S2 = Math.SQRT1_2, S3 = 1 / Math.sqrt(3), S6 = 1 / Math.sqrt(6);
  const ROCKSALT_BASIS = {
    Gamma: [
      [S2, 0, 0, S2, 0, 0], [0, S2, 0, 0, S2, 0], [0, 0, S2, 0, 0, S2],
      [S2, 0, 0, -S2, 0, 0], [0, S2, 0, 0, -S2, 0], [0, 0, S2, 0, 0, -S2],
    ],
    L: [
      [-S3, 0, S2, S6, 0, 0], [S3, 0, S2, -S6, 0, 0], [S3, 0, 0, 2 * S6, 0, 0],
      [0, -S3, 0, 0, S2, S6], [0, S3, 0, 0, S2, -S6], [0, S3, 0, 0, 0, 2 * S6],
    ],
    X: [
      [0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0], [1, 0, 0, 0, 0, 0],
      [0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1], [0, 1, 0, 0, 0, 0],
    ],
  };
  function matMul(A, B) {
    const n = A.length;
    return Array.from({ length: n }, (_, i) =>
      Array.from({ length: n }, (_, j) => A[i].reduce((s, v, k) => s + v * B[k][j], 0)));
  }
  function matT(A) { return A[0].map((_, j) => A.map((row) => row[j])); }
  function eig2(a, b, c) {
    const tr = (a + c) / 2, half = Math.hypot((a - c) / 2, b);
    return [tr - half, tr + half].map((val) => {
      if (Math.abs(b) < 1e-12) {
        const first = Math.abs(val - a) <= Math.abs(val - c);
        return { value: val, vec: first ? [1, 0] : [0, 1] };
      }
      const norm = Math.hypot(b, val - a);
      return { value: val, vec: [b / norm, (val - a) / norm] };
    });
  }
  function schur(point, params = {}) {
    const U = ROCKSALT_BASIS[point];
    const S = Array.from({ length: 6 }, () => new Array(6).fill(0));
    let idCount = 0, modes = [];
    if (point === "Gamma") {
      const d = params.dOpt ?? 8.0;
      idCount = 1;
      for (let i = 3; i < 6; i++) S[i][i] = d;
      modes = [
        { label: "T_{1u}\\ (\\mathrm{ac})", deg: 3, eig: 0, naShare: LIGHT / (LIGHT + HEAVY) },
        { label: "T_{1u}\\ (\\mathrm{opt})", deg: 3, eig: d / 2 * (1 / LIGHT + 1 / HEAVY), naShare: HEAVY / (LIGHT + HEAVY) },
      ];
    } else if (point === "L") {
      const a = params.naPar ?? 6.5, b = params.clPar ?? 4.0, c = params.naPerp ?? 3.2, d = params.clPerp ?? 2.0;
      idCount = 4;
      [S[0][0], S[1][1], S[2][2], S[3][3], S[4][4], S[5][5]] = [a, b, c, c, d, d];
      modes = [
        { label: "A_{2u}\\ (\\mathrm{Na}\\,\\parallel)", deg: 1, eig: a / LIGHT, naShare: 1 },
        { label: "A_{1g}\\ (\\mathrm{Cl}\\,\\parallel)", deg: 1, eig: b / HEAVY, naShare: 0 },
        { label: "E_u\\ (\\mathrm{Na}\\,\\perp)", deg: 2, eig: c / LIGHT, naShare: 1 },
        { label: "E_g\\ (\\mathrm{Cl}\\,\\perp)", deg: 2, eig: d / HEAVY, naShare: 0 },
      ];
    } else {
      const a11 = params.a11 ?? 5.5, a22 = params.a22 ?? 4.5, a12 = params.a12 ?? -3.2;
      const b11 = params.b11 ?? 4.2, b22 = params.b22 ?? 3.8, b12 = params.b12 ?? 2.4;
      idCount = 6;
      S[0][0] = a11; S[0][1] = S[1][0] = a12; S[1][1] = a22;
      for (const off of [2, 4]) { S[off][off] = b11; S[off][off + 1] = S[off + 1][off] = b12; S[off + 1][off + 1] = b22; }
      const longE = eig2(a11 / LIGHT, a12 / Math.sqrt(LIGHT * HEAVY), a22 / HEAVY);
      const transE = eig2(b11 / LIGHT, b12 / Math.sqrt(LIGHT * HEAVY), b22 / HEAVY);
      modes = [
        { label: "X_\\parallel^{(1)}", deg: 1, eig: longE[0].value, naShare: longE[0].vec[0] ** 2 },
        { label: "X_\\parallel^{(2)}", deg: 1, eig: longE[1].value, naShare: longE[1].vec[0] ** 2 },
        { label: "X_\\perp^{(1)}", deg: 2, eig: transE[0].value, naShare: transE[0].vec[0] ** 2 },
        { label: "X_\\perp^{(2)}", deg: 2, eig: transE[1].value, naShare: transE[1].vec[0] ** 2 },
      ];
    }
    const cart = matMul(matMul(U, S), matT(U));
    modes.forEach((m) => { m.freq = Math.sign(m.eig) * THZ * Math.sqrt(Math.abs(m.eig)); });
    return { cart, sym: S, idCount, modes };
  }

  // Displacement at site i of the zigzag chain after n glides. A glide moves every atom to the next site,
  // and motion along the chain is not reversed by the reflection. Sites 2c and 2c + 1 belong to cell c.
  function glided(mode, q, i, n) {
    const from = i - n, atom = ((from % 2) + 2) % 2;
    return mul(mode.u[atom], turn(q * (from - atom) / 2));
  }

  // Chapter 2: Nonsymmorphic glide chain (g = {m_y | 1/2}, g^2 = e^{-2pi i q} I).
  function nonsymmorphic(q, { deltaK = 0, k1 = 6.0, k2 = 0.8, mass = 12.011 } = {}) {
    const diag = 2 * k1 + 2 * k2 * (1 - Math.cos(2 * Math.PI * q));
    const phase = turn(-q);
    // Phi_12(q) = -(k1 + deltaK) - (k1 - deltaK) e^{-2pi i q}
    const off = [-(k1 + deltaK) - (k1 - deltaK) * phase[0], -(k1 - deltaK) * phase[1]];
    const mag = size(off);
    // Glide eigenvalues lambda_pm = pm e^{-pi i q}
    const halfPhase = [Math.cos(-Math.PI * q), Math.sin(-Math.PI * q)];
    const g2 = turn(-q);
    if (Math.abs(deltaK) < 1e-12) {
      // Exact glide eigenbasis v_pm = (1, pm e^{+pi i q}) / sqrt(2)
      const lamPlus = [halfPhase[0], halfPhase[1]];
      const lamMinus = [-halfPhase[0], -halfPhase[1]];
      const wPlus = (2 * k1 * (1 - Math.cos(Math.PI * q)) + 2 * k2 * (1 - Math.cos(2 * Math.PI * q))) / mass;
      const wMinus = (2 * k1 * (1 + Math.cos(Math.PI * q)) + 2 * k2 * (1 - Math.cos(2 * Math.PI * q))) / mass;
      const posHalf = [Math.cos(Math.PI * q), Math.sin(Math.PI * q)];
      return {
        g2,
        branches: [
          { eig: wPlus, freq: THZ * Math.sqrt(Math.max(0, wPlus)), glide: lamPlus, u: [[S2, 0], [S2 * posHalf[0], S2 * posHalf[1]]] },
          { eig: wMinus, freq: THZ * Math.sqrt(Math.max(0, wMinus)), glide: lamMinus, u: [[S2, 0], [-S2 * posHalf[0], -S2 * posHalf[1]]] },
        ],
      };
    }
    const wLo = (diag - mag) / mass, wHi = (diag + mag) / mass;
    const uPhase = mag > 1e-12 ? [-off[0] / mag, -off[1] / mag] : [1, 0];
    return {
      g2,
      branches: [
        { eig: wLo, freq: THZ * Math.sqrt(Math.max(0, wLo)), glide: null, u: [[S2, 0], [S2 * uPhase[0], S2 * uPhase[1]]] },
        { eig: wHi, freq: THZ * Math.sqrt(Math.max(0, wHi)), glide: null, u: [[S2, 0], [-S2 * uPhase[0], -S2 * uPhase[1]]] },
      ],
    };
  }

  // Chapter 3: Hierarchical supercells and overbundling. ZrO2: PRB Table II. NaCl: plans of irrephon.
  const HIERARCHY_DATA = {
    zro2: {
      title: "\\mathrm{ZrO}_2\\ \\text{(harmonic, 52 IDs, 32-point mesh)}",
      basisAtoms: 3,
      fullCells: 32,
      ssRuns: 2,
      lidCells: [
        { name: "\\Gamma", det: 1, runs: 4 }, { name: "L", det: 2, runs: 12 }, { name: "X", det: 2, runs: 12 },
        { name: "A", det: 4, runs: 18 }, { name: "\\Delta", det: 4, runs: 12 }, { name: "W", det: 4, runs: 14 },
      ],
      points: [
        { name: "\\Gamma", det: 1, ids: 2, runs: 2, carrier: "L" },
        { name: "L", det: 2, ids: 8, runs: 4, carrier: null },
        { name: "X", det: 2, ids: 7, runs: 2, carrier: "A" },
        { name: "A", det: 4, ids: 16, runs: 4, carrier: null },
        { name: "\\Delta", det: 4, ids: 10, runs: 2, carrier: null },
        { name: "W", det: 4, ids: 9, runs: 2, carrier: null },
      ],
    },
    nacl: {
      title: "\\mathrm{NaCl}\\ \\text{(cubic, 33 IDs, }2\\times 2\\times 2\\text{ mesh)}",
      basisAtoms: 2,
      fullCells: 8,
      ssRuns: 2,
      lidCells: [
        { name: "2", det: 2, runs: 16 }, { name: "4", det: 4, runs: 48 },
      ],
      points: [
        { name: "\\Gamma, L, X", det: 2, ids: 5, runs: 2, carrier: "L_1 X" },
        { name: "L_1 X", det: 4, ids: 28, runs: 4, carrier: null },
      ],
    },
  };
  function hierarchy(dataset, exponent, overbundle) {
    const d = HIERARCHY_DATA[dataset];
    const cost = (det, runs) => runs * (det * d.basisAtoms) ** exponent;
    const ssCost = cost(d.fullCells, d.ssRuns);
    const hsAloneCost = d.points.reduce((s, p) => s + cost(p.det, p.runs), 0);
    const hsOverCost = d.points.reduce((s, p) => s + (p.carrier ? 0 : cost(p.det, p.runs)), 0);
    const lidCost = d.lidCells.reduce((s, p) => s + cost(p.det, p.runs), 0);
    const hsRuns = d.points.reduce((s, p) => s + (overbundle && p.carrier ? 0 : p.runs), 0);
    const hsCost = overbundle ? hsOverCost : hsAloneCost;
    return {
      data: d, ssCost, hsAloneCost, hsOverCost, hsCost, lidCost, hsRuns,
      ssRuns: d.ssRuns, lidRuns: d.lidCells.reduce((s, p) => s + p.runs, 0),
      speedup: ssCost / hsCost,
    };
  }

  // Chapter 4: 2D Wigner-Seitz shortest images and boundary ties.
  const WS_LATTICES = {
    square: { A: [[1, 0], [0, 1]], S: [[4, 0], [0, 4]], n: 4 },
    hexagonal: { A: [[1, 0.5], [0, Math.sqrt(3) / 2]], S: [[3, 0], [0, 3]], n: 3 },
    sheared: { A: [[1, 0.6], [0, 0.9]], S: [[4, 0], [0, 4]], n: 4 },
  };
  function wignerseitz(kind, rx, ry, q = [0.17, 0.29]) {
    const { A, S, n } = WS_LATTICES[kind];
    const toCart = ([i, j]) => [A[0][0] * i + A[0][1] * j, A[1][0] * i + A[1][1] * j];
    const Svec = ([m, k]) => [S[0][0] * m + S[0][1] * k, S[1][0] * m + S[1][1] * k];
    const copies = [];
    for (let m = -2; m <= 2; m++) for (let k = -2; k <= 2; k++) {
      const shift = Svec([m, k]), R = [rx + shift[0], ry + shift[1]], cart = toCart(R);
      copies.push({ R, cart, dist: Math.hypot(cart[0], cart[1]) });
    }
    const minDist = Math.min(...copies.map((c) => c.dist));
    const shortest = copies.filter((c) => c.dist <= minDist + 1e-9);
    const shared = shortest.reduce((acc, c) => {
      const ph = turn(q[0] * c.R[0] + q[1] * c.R[1]);
      return [acc[0] + ph[0] / shortest.length, acc[1] + ph[1] / shortest.length];
    }, [0, 0]);
    const single = turn(q[0] * shortest[0].R[0] + q[1] * shortest[0].R[1]);
    // Compute Voronoi (Wigner-Seitz) polygon of supercell lattice AS by half-plane clipping.
    let poly = [[-8, -8], [8, -8], [8, 8], [-8, 8]];
    for (let m = -2; m <= 2; m++) for (let k = -2; k <= 2; k++) {
      if (!m && !k) continue;
      const [vx, vy] = toCart(Svec([m, k])), lim = (vx * vx + vy * vy) / 2;
      const next = [];
      for (let i = 0; i < poly.length; i++) {
        const p1 = poly[i], p2 = poly[(i + 1) % poly.length];
        const d1 = vx * p1[0] + vy * p1[1] - lim, d2 = vx * p2[0] + vy * p2[1] - lim;
        if (d1 <= 1e-9) next.push(p1);
        if ((d1 < -1e-9 && d2 > 1e-9) || (d1 > 1e-9 && d2 < -1e-9)) {
          const t = d1 / (d1 - d2);
          next.push([p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])]);
        }
      }
      poly = next;
    }
    return { kind, n, A, S, toCart, copies, shortest, minDist, poly, shared, single, q };
  }

  // Chapter 5: Internal atomic relaxation under strain on a dimerized chain (K1 != K2).
  function relaxation(strainPct, ratio, z) {
    const s = strainPct / 100, k2 = 4.0, k1 = k2 * ratio, m = 20.0;
    const g1 = -6 * k1, g2 = -6 * k2; // proportional cubic anharmonicity: gamma_clamped = 6
    const energy = (ss, zz) => {
      const d1 = 2 * ss + zz, d2 = 2 * ss - zz;
      return 0.5 * k1 * d1 * d1 + (g1 / 6) * d1 ** 3 + 0.5 * k2 * d2 * d2 + (g2 / 6) * d2 ** 3;
    };
    const force = (ss, zz) => {
      const d1 = 2 * ss + zz, d2 = 2 * ss - zz;
      return -(k1 * d1 + 0.5 * g1 * d1 * d1) + (k2 * d2 + 0.5 * g2 * d2 * d2);
    };
    const zStarLinear = (ss) => -((k1 - k2) / (k1 + k2)) * 2 * ss;
    // Newton solve for exact equilibrium z*(s)
    const zExact = (ss) => {
      let zz = zStarLinear(ss);
      for (let it = 0; it < 12; it++) {
        const d1 = 2 * ss + zz, d2 = 2 * ss - zz;
        const f = -(k1 * d1 + 0.5 * g1 * d1 * d1) + (k2 * d2 + 0.5 * g2 * d2 * d2);
        const df = -(k1 + g1 * d1 + k2 + g2 * d2);
        zz -= f / df;
      }
      return zz;
    };
    const optFreq = (ss, zz) => {
      const d1 = 2 * ss + zz, d2 = 2 * ss - zz;
      const kEff = (k1 + g1 * d1) + (k2 + g2 * d2);
      return THZ * Math.sqrt(Math.max(0, 2 * kEff / m));
    };
    const zEq = zExact(s);
    return {
      s, k1, k2, z, zEq, zLin: zStarLinear(s),
      d1: 2 * s + z, d2: 2 * s - z,
      V: energy(s, z), VClamped: energy(s, 0), VRelaxed: energy(s, zEq),
      force: force(s, z),
      kMacroClamped: (k1 + k2) / 2, kMacroRelaxed: 2 * k1 * k2 / (k1 + k2),
      freq: optFreq(s, z), freqClamped: optFreq(s, 0), freqRelaxed: optFreq(s, zEq),
      gammaClamped: 6.0, gammaRelaxed: 6.0 * (4 * k1 * k2) / (k1 + k2) ** 2,
      energyAt: (zz) => energy(s, zz),
      freqClampedAt: (ss) => optFreq(ss, 0),
      freqRelaxedAt: (ss) => optFreq(ss, zExact(ss)),
    };
  }

  // Chapter 6: Self-energy diagrams (bubble, tadpole, loop) and Lorentzian spectral peak.
  const H_THZ = 4.135667696e-3, KB_EV = 8.617333262e-5;
  function bose(freq, temp) {
    if (temp <= 1e-6) return 0;
    const x = H_THZ * freq / (KB_EV * temp);
    return x > 700 ? 0 : 1 / Math.expm1(x);
  }
  function selfenergy(temp, psi4UeV, tadpoleOn = true) {
    const f0 = 10.0, f1 = 5.0, f2 = 7.0, eps = 0.6;
    const n1 = bose(f1, temp), n2 = bose(f2, temp);
    // On-shell decay channel f0 -> f1 + f1 gives HWHM Gamma; off-shell channel gives negative bubble shift.
    const psi3a = 0.25e-3, psi3b = 0.85e-3, psi3t = tadpoleOn ? 0.55e-3 : 0;
    const P = (x) => x / (x * x + eps * eps);
    const gamma = (18 * Math.PI / H_THZ ** 2) * psi3a ** 2 * (1 + 2 * n1) * (1 / (Math.PI * eps));
    const bubble = (18 / H_THZ ** 2) * (
      psi3a ** 2 * (1 + 2 * n1) * (P(0) - P(20)) +
      psi3b ** 2 * (1 + 2 * n2) * (P(f0 - 2 * f2) - P(f0 + 2 * f2))
    );
    const tadpole = -(36 / H_THZ ** 2) * (psi3t ** 2 / f0) * (2 * n1 + 1);
    const loop = (12 / H_THZ) * (psi4UeV * 1e-6) * (2 * n1 + 1);
    const total = bubble + tadpole + loop;
    const spectral = (f) => (1 / Math.PI) * gamma / ((f - (f0 + total)) ** 2 + gamma * gamma);
    return { f0, gamma, fwhm: 2 * gamma, bubble, tadpole, loop, total, shifted: f0 + total, spectral };
  }

  // Chapter 6: Exact two-channel Chaput LBTE vs RTA with Normal (gammaN) and Umklapp (gammaU) rates.
  function lbte(gammaN, gammaU, vRatio = 0.4) {
    const v1 = 1.0, v2 = vRatio;
    const diagRate = gammaU + 0.5 * gammaN;
    const rta = (v1 * v1 + v2 * v2) / diagRate;
    const bPar = (v1 + v2) * S2, bPerp = (v1 - v2) * S2;
    const lamDrift = gammaU, lamRel = gammaU + gammaN;
    const kappa = bPar * bPar / lamDrift + bPerp * bPerp / lamRel;
    const M = [[diagRate, -0.5 * gammaN], [-0.5 * gammaN, diagRate]];
    return { gammaN, gammaU, vRatio, diagRate, rta, kappa, ratio: kappa / rta, lamDrift, lamRel, bPar, bPerp, M };
  }

  /* One shortest lattice vector: the weight of leg i is sin^2(pi q_i), then normalized. */
  function anchorWeights(q) {
    const raw = q.map((x) => Math.sin(Math.PI * x) ** 2);
    const sum = raw.reduce((a, b) => a + b, 0);
    return sum === 0 ? q.map(() => 1 / q.length) : raw.map((x) => x / sum);
  }

  /* Two atoms, one spring. A common shift is a rigid translation and produces no force. */
  function acoustic(common, relative) {
    const extension = 2 * relative;
    return { left: extension, right: -extension, net: 0, common, relative };
  }

  /* Chapter 2: Projection operator on Eckold's 10-atom P4mm crystal at Gamma. */
  const P4MM_POS = [
    [0, 0], [0.5, 0.5],
    [0.2, 0.1], [0.8, 0.9], [0.9, 0.8], [0.1, 0.8],
    [0.2, 0.9], [0.8, 0.1], [0.9, 0.2], [0.1, 0.2],
  ];
  const P4MM_OPS = [
    { name: "E", R: [[1, 0], [0, 1]] },
    { name: "C_4", R: [[0, -1], [1, 0]] },
    { name: "C_2", R: [[-1, 0], [0, -1]] },
    { name: "C_4^3", R: [[0, 1], [-1, 0]] },
    { name: "m_x", R: [[-1, 0], [0, 1]] },
    { name: "m_y", R: [[1, 0], [0, -1]] },
    { name: "m_{\\bar{1}10}", R: [[0, 1], [1, 0]] },
    { name: "m_{110}", R: [[0, -1], [-1, 0]] },
  ];
  const P4MM_IRREPS = {
    A1: { label: "A_1", dim: 1, mult: 5, weights: [1, 1, 1, 1, 1, 1, 1, 1] },
    A2: { label: "A_2", dim: 1, mult: 3, weights: [1, 1, 1, 1, -1, -1, -1, -1] },
    B1: { label: "B_1", dim: 1, mult: 3, weights: [1, -1, 1, -1, 1, 1, -1, -1] },
    B2: { label: "B_2", dim: 1, mult: 3, weights: [1, -1, 1, -1, -1, -1, 1, 1] },
    E1: { label: "E\\ (1)", dim: 2, mult: 8, weights: [1, 0, -1, 0, -1, 1, 0, 0] },
    E2: { label: "E\\ (2)", dim: 2, mult: 8, weights: [1, 0, -1, 0, 1, -1, 0, 0] },
  };
  function projectP4mm(irrepKey, atomIndex, axisIndex) {
    const info = P4MM_IRREPS[irrepKey];
    const out = P4MM_POS.map(() => [0, 0, 0]);
    const wrap = (x) => ((x % 1) + 1) % 1;
    const dist = (a, b) => {
      const dx = wrap(a[0] - b[0] + 0.5) - 0.5, dy = wrap(a[1] - b[1] + 0.5) - 0.5;
      return Math.hypot(dx, dy);
    };
    const [sx, sy] = P4MM_POS[atomIndex];
    const seed = [axisIndex === 0 ? 1 : 0, axisIndex === 1 ? 1 : 0, axisIndex === 2 ? 1 : 0];
    P4MM_OPS.forEach(({ R }, gi) => {
      const w = info.weights[gi];
      if (w === 0) return;
      const img = [wrap(R[0][0] * sx + R[0][1] * sy), wrap(R[1][0] * sx + R[1][1] * sy)];
      let best = 0, bestD = 1e9;
      P4MM_POS.forEach((p, k) => { const d = dist(p, img); if (d < bestD) { bestD = d; best = k; } });
      const rv = [R[0][0] * seed[0] + R[0][1] * seed[1], R[1][0] * seed[0] + R[1][1] * seed[1], seed[2]];
      const factor = (info.dim / 8) * w;
      out[best][0] += factor * rv[0];
      out[best][1] += factor * rv[1];
      out[best][2] += factor * rv[2];
    });
    const normSq = out.reduce((s, v) => s + v[0] * v[0] + v[1] * v[1] + v[2] * v[2], 0);
    return { irrep: irrepKey, info, atomIndex, axisIndex, vectors: out, norm: Math.sqrt(normSq),
      vanishes: normSq < 1e-12, positions: P4MM_POS, ops: P4MM_OPS };
  }

  /* Chapter 2: Two-mode crossing vs anticrossing and eigenvector exchange. */
  function crossing(q, coupling) {
    // Models the LO (steep) and TO (shallow) optical branches crossing at q* = 0.25.
    const qStar = 0.25, fStar = 9.0;
    const A = fStar * fStar + 135 * (q - qStar);   // pure longitudinal branch (THz^2)
    const B = fStar * fStar + 35 * (q - qStar);    // pure transverse branch (THz^2)
    const C = coupling;
    const mid = 0.5 * (A + B), half = 0.5 * (A - B);
    const rad = Math.hypot(half, C);
    const lamLo = mid - rad, lamHi = mid + rad;
    const fLo = Math.sqrt(Math.max(0, lamLo)), fHi = Math.sqrt(Math.max(0, lamHi));
    // Eigenvector of upper branch: [cos(theta), sin(theta)] in (L, T) basis.
    // At C = 0, track which branch has higher energy so lower/upper swap cleanly at q*.
    let cosHi, sinHi;
    if (Math.abs(C) < 1e-12) {
      if (A >= B) { cosHi = 1; sinHi = 0; } else { cosHi = 0; sinHi = 1; }
    } else {
      const theta = 0.5 * Math.atan2(2 * C, A - B);
      cosHi = Math.cos(theta);
      sinHi = Math.sin(theta);
    }
    const loLongShare = sinHi * sinHi, hiLongShare = cosHi * cosHi;
    const gapAtStar = Math.sqrt(fStar * fStar + Math.abs(C)) - Math.sqrt(Math.max(0, fStar * fStar - Math.abs(C)));
    return {
      q, qStar, fStar, A, B, C, fLo, fHi, gapAtStar,
      fPureL: Math.sqrt(Math.max(0, A)), fPureT: Math.sqrt(Math.max(0, B)),
      hiVec: [cosHi, sinHi], loVec: [-sinHi, cosHi],
      hiLongShare, loLongShare,
    };
  }

  /* Gamma is a cyclic half width in THz. Population decays twice as fast as the amplitude. */
  function widths(gamma) {
    const rate = 4 * Math.PI * gamma;
    return {
      gamma, fwhm: 2 * gamma, angular: 2 * Math.PI * gamma, rate, lifetime: 1 / rate,
      amplitude: (t) => Math.exp(-2 * Math.PI * gamma * t),
      population: (t) => Math.exp(-4 * Math.PI * gamma * t),
    };
  }

  /* Linear algebra page: a triangle with springs of stiffness 2 between the atoms and `centre`
     along the lines to the centre. Returns an operation and the springs in one of five bases. */
  function triangleBlocks(step, operation, centre) {
    const flat = (pattern) => pattern.flat().map((x) => x / Math.sqrt(3));
    const mix = (a, u, b, v) => u.map((x, i) => a * x + b * v[i]);
    const corners = CORNERS.map(ray), phi = Array.from({ length: 6 }, () => new Array(6).fill(0));
    const spring = (stiffness, stretch) =>
      stretch.forEach((x, i) => stretch.forEach((y, j) => { phi[i][j] += stiffness * x * y; }));
    [[0, 1], [1, 2], [0, 2]].forEach(([i, j]) => {
      const stretch = new Array(6).fill(0);
      [0, 1].forEach((k) => {
        const along = (corners[j][k] - corners[i][k]) / Math.sqrt(3);
        stretch[2 * j + k] = along;
        stretch[2 * i + k] = -along;
      });
      spring(2, stretch);
    });
    corners.forEach(([x, y], i) => {
      const stretch = new Array(6).fill(0);
      stretch[2 * i] = x;
      stretch[2 * i + 1] = y;
      spring(centre, stretch);
    });
    const unit = (i) => Array.from({ length: 6 }, (_, j) => (i === j ? 1 : 0));
    // Column j of the operation is the image of a unit displacement.
    const gamma = matT([0, 1, 2, 3, 4, 5].map((j) => {
      const e = unit(j);
      return operate(operation, [[e[0], e[1]], [e[2], e[3]], [e[4], e[5]]]).flat();
    }));
    const [breathing, rotation, vx, vy, sx, sy] = ["breathing", "rotation", "partner 1", "partner 2", "shift x", "shift y"]
      .map((name) => flat(PATTERNS[name]));
    let patterns;
    if (step === 1) patterns = [0, 1, 2, 3, 4, 5].map(unit);
    else if (step === 2) {
      const [c, s] = ray(35), pair = (u, v, angle) => {
        const [a, b] = ray(angle);
        return [mix(a, u, b, v), mix(-b, u, a, v)];
      };
      patterns = [breathing, rotation, ...pair(mix(c, sx, s, vx), mix(c, sy, s, vy), 20),
        ...pair(mix(c, vx, -s, sx), mix(c, vy, -s, sy), 65)];
    } else if (step === 3) patterns = [breathing, rotation, sx, sy, vx, vy];
    else if (step === 4) patterns = [breathing, rotation, sx, vx, sy, vy];
    else {
      const about = (u, v) => u.reduce((sum, x, i) => sum + x * phi[i].reduce((t, y, j) => t + y * v[j], 0), 0);
      const angle = 0.5 * Math.atan2(2 * about(sx, vx), about(sx, sx) - about(vx, vx));
      const [a, b] = [Math.cos(angle), Math.sin(angle)];
      patterns = [breathing, rotation, mix(-b, sx, a, vx), mix(a, sx, b, vx), mix(-b, sy, a, vy), mix(a, sy, b, vy)];
    }
    const basis = matT(patterns), turnInto = (m) => matMul(patterns, matMul(m, basis));
    return { gamma: turnInto(gamma), phi: turnInto(phi) };
  }

  return { triangleBlocks, phases, star, cells, repeating, strained, quasiharmonic, heat, LIGHT, HEAVY, K, chain, fold, amplitudes, coupling, decays, size, turn, mul, morseForce, morseStiffness,
    stiffness, longitudinal, CORNERS, PATTERNS, ray, matrix, act, operate, expand,
    schur, nonsymmorphic, glided, hierarchy, wignerseitz, relaxation, selfenergy, lbte,
    P4MM_POS, P4MM_OPS, P4MM_IRREPS, projectP4mm, crossing,
    anchorWeights, acoustic, widths };
})();

if (typeof module !== "undefined") module.exports = physics;

if (typeof document !== "undefined") (() => {
  const P = physics;
  const BLUE = "#257de0", ORANGE = "#f47230", AQUA = "#00b894", INK = "#191919", GREY = "#666666", PALE = "#dcdcdc";
  const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const minus = (text) => String(text).replace(/-/g, "−");
  const fixed = (x, digits) => minus((Math.abs(x) < 0.5 * 10 ** -digits ? 0 : x).toFixed(digits));

  // Drawing

  function draw(parent, tag, attributes = {}, text) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    parent.appendChild(node);
    return node;
  }
  const clear = (node) => { while (node.firstChild) node.firstChild.remove(); };
  const label = (g, x, y, text, more = {}) => draw(g, "text", { x, y, fill: INK, "font-size": 14, ...more }, text);
  const line = (g, x1, y1, x2, y2, stroke = GREY, more = {}) =>
    draw(g, "line", { x1, y1, x2, y2, stroke, "stroke-width": 1.5, ...more });
  const curve = (g, points, stroke, more = {}) => draw(g, "path", {
    d: points.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(2)} ${y.toFixed(2)}`).join(""),
    fill: "none", stroke, "stroke-width": 2, "stroke-linejoin": "round", ...more });

  function arrow(g, x1, y1, x2, y2, color, width = 2.5) {
    const length = Math.hypot(x2 - x1, y2 - y1);
    if (length < 1.5) return;
    const head = Math.min(10, length * 0.7), ux = (x2 - x1) / length, uy = (y2 - y1) / length;
    const bx = x2 - ux * head, by = y2 - uy * head, side = head * 0.45;
    line(g, x1, y1, bx, by, color, { "stroke-width": width });
    draw(g, "path", { fill: color,
      d: `M${x2} ${y2}L${bx - uy * side} ${by + ux * side}L${bx + uy * side} ${by - ux * side}Z` });
  }

  /* Axes in the box [left, top, width, height]. Returns the two scales. */
  function axes(g, [left, top, width, height], options) {
    const scale = (range, log, start, length) => {
      const f = log ? Math.log10 : (x) => x;
      const [a, b] = range.map(f);
      return (value) => start + length * (f(value) - a) / (b - a);
    };
    const x = scale(options.x, options.log, left, width), y = scale(options.y, options.log, top + height, -height);
    for (const [value, text] of options.xticks) {
      line(g, x(value), top + height, x(value), top + height + 5);
      label(g, x(value), top + height + 20, text, { "text-anchor": "middle", fill: GREY, "font-size": 13 });
    }
    for (const [value, text] of options.yticks) {
      line(g, left, y(value), left + width, y(value), PALE, { "stroke-width": 1 });
      label(g, left - 8, y(value) + 4, text, { "text-anchor": "end", fill: GREY, "font-size": 13 });
    }
    line(g, left, top + height, left + width, top + height);
    label(g, left + width / 2, top + height + 40, options.xlabel, { "text-anchor": "middle" });
    label(g, left - 8, top - 12, options.ylabel);
    return [x, y];
  }
  const ticks = (...values) => values.map((v) => [v, minus(v)]);

  // LaTeX in the figures. Changes are collected per frame, and wait until MathJax has loaded.
  const typesetQueue = new Set();
  let typesetTimer = null, typesetChain = Promise.resolve(), typesetTries = 0, pageDone = null;
  function flushTypeset() {
    typesetTimer = null;
    const mj = window.MathJax;
    if (!mj || !mj.typesetPromise) {
      if (typesetTries++ < 300) typesetTimer = setTimeout(flushTypeset, 200);
      return;
    }
    const batch = [...typesetQueue];
    typesetQueue.clear();
    typesetChain = typesetChain
      // Let the page finish first. MathJax 4.1 can leave this promise pending for good, so do not wait longer than a second.
      .then(() => pageDone ||= Promise.race([mj.startup && mj.startup.promise, new Promise((done) => setTimeout(done, 1000))]))
      .then(() => {
        const live = batch.filter((el) => el.isConnected);
        if (!live.length) return undefined;
        if (mj.typesetClear) mj.typesetClear(live);
        return mj.typesetPromise(live);
      })
      .catch((error) => console.error("MathJax could not typeset a figure", error));
  }
  function typeset(node) {
    if (!node) return;
    typesetQueue.add(node);
    if (!typesetTimer) typesetTimer = requestAnimationFrame(flushTypeset);
  }
  const hasTex = (text) => typeof text === "string" && (text.includes("\\(") || text.includes("\\["));

  // Controls

  class Lab {
    constructor(root, title, [width, height]) {
      clear(root);
      this.width = width;
      this.height = height;
      const heading = this.make("div", "lab-title tex2jax_process", root, title);
      if (hasTex(title)) typeset(heading);
      this.controls = this.make("div", "lab-controls tex2jax_process", root);
      const frame = this.make("div", "lab-frame", root);
      const stage = this.make("div", "lab-stage", frame);
      this.svg = draw(stage, "svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": title });
      this.overlay = this.make("div", "lab-overlay tex2jax_process", stage);
      this.eqBox = null;
      this.output = this.make("div", "lab-output tex2jax_process", root);
      this.output.setAttribute("aria-live", "polite");
      this.root = root;
      this.values = {};
    }
    make(tag, name, parent, text) {
      const node = document.createElement(tag);
      node.className = name;
      if (text !== undefined) node.textContent = text;
      parent.appendChild(node);
      return node;
    }
    layer() { return draw(this.svg, "g"); }
    clearTags() { clear(this.overlay); }
    tag(x, y, text, cls = "") {
      const node = this.make("span", "lab-tag" + (cls ? " " + cls : ""), this.overlay, text);
      if (cls.split(" ").includes("right")) {
        node.style.right = `${(100 - 100 * x / this.width).toFixed(3)}%`;
      } else {
        node.style.left = `${(100 * x / this.width).toFixed(3)}%`;
      }
      node.style.top = `${(100 * y / this.height).toFixed(3)}%`;
      return node;
    }
    renderTags() { typeset(this.overlay); }
    eq(text) {
      if (!this.eqBox) {
        this.eqBox = document.createElement("div");
        this.eqBox.className = "lab-eq tex2jax_process";
        this.root.insertBefore(this.eqBox, this.output);
      }
      if (this._lastEq === text) return;
      this._lastEq = text;
      this.eqBox.textContent = text;
      if (hasTex(text)) typeset(this.eqBox);
    }
    say(text) {
      if (this._lastSay === text) return;
      this._lastSay = text;
      this.output.textContent = text;
      if (hasTex(text)) typeset(this.output);
    }
    slider(key, text, [low, high, step], value, show = (v) => fixed(v, 2)) {
      const box = this.make("label", "lab-slider", this.controls);
      const caption = this.make("span", "", box, text);
      if (hasTex(text)) typeset(caption);
      const input = this.make("input", "", box), shown = this.make("output", "", box);
      Object.assign(input, { type: "range", min: low, max: high, step });
      const set = (v) => {
        input.value = v;
        this.values[key] = Number(input.value);
        shown.textContent = show(this.values[key]);
        input.setAttribute("aria-valuetext", shown.textContent);
      };
      input.addEventListener("input", () => { set(input.value); this.update(); });
      set(value);
      (this.setters ||= {})[key] = set;
    }
    choice(key, text, names, value, labels = null) {
      const box = this.make("div", "lab-choice", this.controls);
      box.setAttribute("role", "group");
      box.setAttribute("aria-label", text);
      const caption = this.make("span", "", box, text);
      if (hasTex(text)) typeset(caption);
      this.values[key] = value;
      const buttons = names.map((name, i) => {
        const shown = labels ? labels[i] : name;
        const button = this.make("button", "", box, shown);
        button.type = "button";
        if (hasTex(shown)) typeset(button);
        button.addEventListener("click", () => { this.values[key] = name; mark(); this.update(); });
        return button;
      });
      const mark = () => buttons.forEach((b, i) => b.setAttribute("aria-pressed", names[i] === this.values[key]));
      mark();
    }
    button(text, action) {
      const button = this.make("button", "", this.controls, text);
      button.type = "button";
      if (hasTex(text)) typeset(button);
      button.addEventListener("click", action);
      return button;
    }
    /* Call frame(seconds) while the figure is on screen and not paused. */
    animate(frame) {
      let playing = !still, visible = false, last = null, time = 0, waiting = false;
      const button = this.button("", () => { playing = !playing; name(); start(); });
      const name = () => { button.textContent = playing ? "Pause" : "Play"; };
      const step = (now) => {
        waiting = false;
        if (!playing || !visible) { last = null; return; }
        if (last !== null) time += Math.min(now - last, 100) / 1000;
        last = now;
        frame(time);
        start();
      };
      const start = () => { if (playing && visible && !waiting) { waiting = true; requestAnimationFrame(step); } };
      new IntersectionObserver((entries) => {
        visible = entries[entries.length - 1].isIntersecting;
        start();
      }).observe(this.svg);
      name();
      this.redraw = () => frame(time);
    }
    /* Follow the pointer in the units of the drawing. */
    drag(target, move) {
      const at = (event) => {
        const box = this.svg.getBoundingClientRect(), unit = this.width / box.width;
        move((event.clientX - box.left) * unit, (event.clientY - box.top) * unit);
      };
      target.style.cursor = "pointer";
      target.style.touchAction = "none";
      target.addEventListener("pointerdown", (event) => { target.setPointerCapture(event.pointerId); at(event); });
      target.addEventListener("pointermove", (event) => { if (target.hasPointerCapture(event.pointerId)) at(event); });
    }
  }

  const labs = {};

  // Chapter 0: a mode of the chain in motion

  labs.modes = (root) => {
    const lab = new Lab(root, "One wave, one frequency", [720, 400]);
    lab.slider("q", "Wavevector \\(q\\)", [0, 0.5, 0.01], 0.12);
    lab.slider("ratio", "Mass ratio \\(m_2 / m_1\\)", [1, 4, 0.02], 1.54);
    lab.choice("branch", "branch", ["acoustic", "optical"], "acoustic");
    const plot = lab.layer(), chain = lab.layer();
    const box = [60, 170, 620, 180];
    const x = (q) => box[0] + box[2] * q / 0.5;
    const options = () => ({ heavy: P.LIGHT * lab.values.ratio });
    const mode = () => P.chain(lab.values.q, options())[lab.values.branch === "optical" ? 1 : 0];
    const frame = (time) => {
      clear(chain);
      const { q } = lab.values, { u, frequency } = mode();
      const largest = Math.max(...u.map(P.size)), spacing = 42, places = [];
      for (let cell = -1; cell < 9; cell++) for (const kind of [0, 1]) {
        const wave = P.mul(u[kind], P.turn(q * cell - time * frequency / 16));
        places.push([30 + spacing * (2 * cell + kind), 15 * wave[0] / largest, kind]);
      }
      places.forEach(([start, shift, kind], i) => {
        if (i) {
          const from = places[i - 1][0] + places[i - 1][1] + 11, to = start + shift - 11, coil = [];
          for (let k = 0; k <= 10; k++) coil.push([from + (to - from) * k / 10, 60 + (k % 10 ? (k % 2 ? 5 : -5) : 0)]);
          curve(chain, coil, GREY, { "stroke-width": 1.2 });
        }
        draw(chain, "circle", { cx: start + shift, cy: 60, r: kind ? 12 : 9, fill: kind ? ORANGE : BLUE });
        arrow(chain, start, 98, start + 1.3 * shift, 98, kind ? ORANGE : BLUE);
      });
    };
    lab.animate(frame);
    lab.update = () => {
      clear(plot);
      const [, Y] = axes(plot, box, { x: [0, 0.5], y: [0, 16], xticks: [[0, "0"], [0.25, "1/4"], [0.5, "1/2"]],
        yticks: ticks(0, 5, 10, 15), xlabel: "wavevector q", ylabel: "frequency (THz)" });
      const grid = [...Array(101).keys()].map((i) => i / 200);
      for (const j of [0, 1]) curve(plot, grid.map((q) => [x(q), Y(P.chain(q, options())[j].frequency)]),
        (j === 1) === (lab.values.branch === "optical") ? INK : PALE, { "stroke-width": 2.5 });
      const { q, branch } = lab.values, { frequency, u } = mode();
      line(plot, x(q), box[1], x(q), box[1] + box[3], GREY, { "stroke-dasharray": "4 4" });
      draw(plot, "circle", { cx: x(q), cy: Y(frequency), r: 8, fill: AQUA, stroke: "white", "stroke-width": 2 });
      const [light, heavy] = u.map(P.size);
      const share = light < 1e-6 ? "Only heavy atoms move." : heavy < 1e-6 ? "Only light atoms move."
        : `A light atom moves ${fixed(light / heavy, 2)} times as far as a heavy one.`;
      lab.say(`${branch}, \\(q = ${fixed(q, 2)}\\): \\(${fixed(frequency, 2)}\\ \\mathrm{THz}\\), ` +
        `${q ? `wavelength \\(${fixed(1 / q, 1)}\\) cells` : "infinite wavelength"}. ${share}`);
      lab.redraw();
    };
    const area = draw(lab.svg, "rect", { x: box[0], y: box[1], width: box[2], height: box[3], fill: "transparent" });
    lab.drag(area, (px) => {
      lab.setters.q(Math.max(0, Math.min(0.5, 0.5 * (px - box[0]) / box[2])));
      lab.update();
    });
    lab.update();
  };

  // Chapter 0: which waves fit a supercell

  labs.supercell = (root) => {
    const lab = new Lab(root, "Does the wave fit in the supercell?", [720, 330]);
    const gcd = (a, b) => (b ? gcd(b, a % b) : a);
    const fraction = (k) => { const d = gcd(k, 24); return k ? `${k / d}/${24 / d}` : "0"; };
    lab.slider("k", "Wavevector \\(q\\)", [0, 12, 1], 8, fraction);
    lab.slider("n", "Cells \\(n\\) in the supercell", [1, 12, 1], 2, String);
    const g = lab.layer();
    lab.update = () => {
      clear(g);
      const { k, n } = lab.values, q = k / 24, fits = (k * n) % 24 === 0, step = 56;
      draw(g, "rect", { x: 24, y: 22, width: step * n, height: 160, fill: AQUA, opacity: 0.13 });
      label(g, 28, 16, "supercell", { fill: GREY, "font-size": 13 });
      const wave = [];
      for (let i = 0; i <= 240; i++) wave.push([24 + step * (i / 20), 102 - 58 * Math.cos(2 * Math.PI * q * (i / 20 - 0.5))]);
      curve(g, wave, PALE);
      for (let cell = 0; cell < 12; cell++) {
        const x = 24 + step * (cell + 0.5);
        const copy = Math.cos(2 * Math.PI * q * (cell % n)), exact = Math.cos(2 * Math.PI * q * cell);
        line(g, x - 20, 102, x + 20, 102, PALE);
        arrow(g, x - 6, 102, x - 6, 102 - 58 * exact, GREY, 2);
        arrow(g, x + 6, 102, x + 6, 102 - 58 * copy, Math.abs(copy - exact) < 1e-9 ? BLUE : ORANGE, 3);
      }
      const at = (value) => 60 + 600 * value / 0.5;
      line(g, 60, 245, 660, 245);
      for (let i = 0; i <= n / 2; i++) draw(g, "circle", { cx: at(i / n), cy: 245, r: 7, fill: BLUE });
      draw(g, "circle", { cx: at(q), cy: 245, r: 12, fill: "none", stroke: fits ? BLUE : ORANGE, "stroke-width": 3 });
      for (const [v, t] of [[0, "0"], [0.25, "1/4"], [0.5, "1/2"]]) label(g, at(v), 278, t, { "text-anchor": "middle", fill: GREY });
      label(g, 360, 310, "wavevectors q (dots: those the supercell knows)", { "text-anchor": "middle" });
      const smallest = 24 / gcd(k, 24);
      lab.say(fits
        ? `\\(nq = ${n * k / 24}\\) is an integer. The copies of the supercell continue the wave.` + (n > smallest ? ` ${smallest === 1 ? "One cell" : `${smallest} cells`} would be enough.` : " This is the smallest one that works.")
        : `\\(nq = ${fixed(n * q, 2)}\\) is not an integer. The repeated pattern will disagree with the wave beyond the boundary. The smallest supercell for this wave has ${smallest} cells.`);
    };
    lab.update();
  };

  // Chapter 2: operations on the triangle

  labs.triangle = (root) => {
    const lab = new Lab(root, "Act on a pattern", [720, 330]);
    const operations = { "turn 120°": { turn: 120 }, "turn 240°": { turn: 240 }, "mirror 1": { mirror: 90 },
      "mirror 2": { mirror: 210 }, "mirror 3": { mirror: 330 } };
    const starts = { ...P.PATTERNS, "one atom": [[0, 1], [0, 0], [0, 0]] };
    lab.choice("pattern", "pattern", ["breathing", "rotation", "partner 1", "partner 2", "one atom"], "partner 1");
    lab.choice("operation", "operation", Object.keys(operations), "turn 120°");
    const g = lab.layer(), unit = 78;
    let run = 0;
    const triangle = (parent, cx, cy, pattern, color, m = [[1, 0], [0, 1]]) => {
      const put = (v) => { const w = P.act(m, v); return [cx + unit * w[0], cy - unit * w[1]]; };
      const corners = P.CORNERS.map(P.ray);
      draw(parent, "polygon", { points: corners.map(put).join(" "), fill: "none", stroke: PALE, "stroke-width": 2 });
      corners.forEach((v, i) => {
        const tip = v.map((x, k) => x + 0.55 * pattern[i][k]);
        draw(parent, "circle", { cx: put(v)[0], cy: put(v)[1], r: 9, fill: GREY });
        arrow(parent, ...put(v), ...put(tip), color, 3);
      });
    };
    const paint = (progress) => {
      clear(g);
      const operation = operations[lab.values.operation], start = starts[lab.values.pattern];
      label(g, 120, 20, "before", { "text-anchor": "middle", fill: GREY });
      label(g, 350, 20, progress < 1 ? "moving" : "after", { "text-anchor": "middle", fill: GREY });
      if (operation.mirror !== undefined) for (const cx of [120, 350]) {
        const [c, s] = P.ray(operation.mirror);
        line(g, cx - 125 * c, 175 + 125 * s, cx + 125 * c, 175 - 125 * s, GREY, { "stroke-dasharray": "3 5" });
      }
      triangle(g, 120, 175, start, BLUE);
      let m;
      if (operation.mirror === undefined) m = P.matrix({ turn: operation.turn * progress });
      else {
        const full = P.matrix(operation), one = [[1, 0], [0, 1]];
        m = one.map((row, i) => row.map((x, j) => x + progress * (full[i][j] - x)));
      }
      triangle(g, 350, 175, start, BLUE, m);
      const before = P.expand(start), after = P.expand(P.operate(operation, start));
      label(g, 495, 20, "contains", { fill: GREY });
      label(g, 610, 20, "before", { "text-anchor": "end", fill: GREY });
      label(g, 690, 20, "after", { "text-anchor": "end", fill: GREY });
      Object.keys(P.PATTERNS).forEach((name, i) => {
        const y = 60 + 38 * i;
        const type = name === "breathing" ? AQUA : name === "rotation" ? ORANGE : BLUE;
        draw(g, "rect", { x: 480, y: y - 12, width: 6, height: 16, fill: type });
        label(g, 495, y, name);
        const show = (value, x) => label(g, x, y, Math.abs(value) < 1e-9 ? "·" : fixed(value, 2), { "text-anchor": "end" });
        show(before[name], 610);
        if (progress === 1) show(after[name], 690);
      });
      label(g, 480, 300, "bars: breathing type, rotation type, E type", { fill: GREY, "font-size": 12 });
    };
    lab.update = () => {
      const id = ++run, begin = performance.now();
      const { pattern, operation } = lab.values;
      const after = P.expand(P.operate(operations[operation], starts[pattern]));
      const own = after[pattern];
      const sentence = pattern === "one atom"
        ? "One displaced atom contains every type. The operation moves weight between partners, never between types."
        : Math.abs(own - 1) < 1e-9 ? "The pattern is unchanged."
          : Math.abs(own + 1) < 1e-9 ? "The pattern is reversed."
            : `The result is a mixture: ${fixed(after["partner 1"], 2)} \\(\\times\\) partner 1 ${after["partner 2"] < 0 ? "−" : "+"} ${fixed(Math.abs(after["partner 2"]), 2)} \\(\\times\\) partner 2. The squares add up to 1.`;
      const step = (now) => {
        if (id !== run) return;
        const t = still ? 1 : Math.min(1, Math.max(0, now - begin) / 900);
        paint(t * t * (3 - 2 * t));
        if (t < 1) requestAnimationFrame(step); else lab.say(sentence);
      };
      requestAnimationFrame(step);
    };
    lab.button("Repeat", () => lab.update());
    lab.update();
  };

  // Chapter 3: a bundled measurement

  labs.bundle = (root) => {
    const lab = new Lab(root, "Design one measurement for three unknowns", [720, 290]);
    const names = ["light, cell 1", "heavy, cell 1", "light, cell 2", "heavy, cell 2"];
    const start = [1, 0.3, -0.2, -0.6];
    names.forEach((name, i) => lab.slider(`u${i}`, name, [-1, 1, 0.1], start[i], (v) => fixed(v, 1)));
    const preset = (values) => () => { values.forEach((v, i) => lab.setters[`u${i}`](v)); lab.update(); };
    lab.button("One atom", preset([1, 0, 0, 0]));
    lab.button("Optical only", preset([1, -1, 1, -1]));
    lab.button("Irregular", preset(start));
    const g = lab.layer();
    lab.update = () => {
      clear(g);
      const u = start.map((_, i) => lab.values[`u${i}`]);
      line(g, 60, 45, 660, 45, PALE);
      u.forEach((shift, i) => {
        const x = 120 + 160 * i;
        draw(g, "circle", { cx: x, cy: 45, r: 5, fill: PALE });
        arrow(g, x, 72, x + 45 * shift, 72, i % 2 ? ORANGE : BLUE, 3);
        draw(g, "circle", { cx: x + 45 * shift, cy: 45, r: i % 2 ? 14 : 11, fill: i % 2 ? ORANGE : BLUE });
      });
      const a = P.amplitudes(u), exact = [4 * P.K, 2 * P.K, 2 * P.K];
      label(g, 130, 118, "pattern", { "text-anchor": "end", fill: GREY });
      label(g, 150, 118, "amplitude in your displacement", { fill: GREY });
      label(g, 480, 118, "stiffness you would obtain (eV/Å²)", { fill: GREY });
      ["optical", "light, q = 1/2", "heavy, q = 1/2"].forEach((name, i) => {
        const y = 155 + 42 * i, size = Math.abs(a[i]);
        label(g, 130, y + 5, name, { "text-anchor": "end" });
        draw(g, "rect", { x: 150, y: y - 9, width: Math.max(2, 200 * size), height: 18, rx: 3, fill: size > 1e-9 ? AQUA : PALE });
        label(g, 160 + 200 * size, y + 5, fixed(size, 2));
        // Two forces with errors of 0.001 eV/Å, a step of 0.01 Å, and patterns of squared length 2.
        label(g, 480, y + 5, size > 1e-9 ? `${exact[i]} ± ${fixed(0.05 / size, 2)}` : "unknown", { "font-weight": size > 1e-9 ? 400 : 700 });
      });
      const rank = a.filter((x) => Math.abs(x) > 1e-9).length;
      lab.say(rank === 3 ? "Rank 3 of 3. One measurement determines all three numbers. A small amplitude means a large error."
        : `Rank ${rank} of 3. A pattern that is not excited exerts no force, so its stiffness stays unknown.`);
    };
    lab.update();
  };

  // Chapter 3: choosing the displacement

  labs.step = (root) => {
    const lab = new Lab(root, "How far should an atom be moved?", [720, 320]);
    const power = (v) => { const x = 10 ** v; return x < 0.001 ? x.toExponential(0).replace("e-", " × 10⁻").replace(/⁻(\d)/, (_, d) => "⁻" + "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]) : x.toPrecision(2); };
    lab.slider("h", "Displacement \\(h\\) (\\(\\mathrm{Å}\\))", [-3, -0.3, 0.02], -1, power);
    lab.slider("noise", "Force error \\(\\sigma\\) (\\(\\mathrm{eV/Å}\\))", [-5, -1, 0.1], -2, power);
    const g = lab.layer();
    lab.update = () => {
      clear(g);
      const h = 10 ** lab.values.h, sigma = 10 ** lab.values.noise;
      const wide = 1.7 * h, top = P.morseStiffness * wide * 1.7;
      const [x, y] = axes(g, [60, 40, 260, 220], { x: [-wide, wide], y: [-top, top],
        xticks: [[-h, "−h"], [0, "0"], [h, "h"]], yticks: [[0, "0"]], xlabel: "displacement", ylabel: "force (axes scale with h)" });
      const grid = [...Array(81).keys()].map((i) => wide * (i / 40 - 1));
      const inside = (points) => points.filter(([, v]) => Math.abs(v) <= top).map(([a, b]) => [x(a), y(b)]);
      curve(g, inside(grid.map((v) => [v, -P.morseStiffness * v])), PALE, { "stroke-width": 6 });
      curve(g, inside(grid.map((v) => [v, P.morseForce(v)])), GREY);
      const ends = [-h, h].map((v) => [v, P.morseForce(v)]);
      curve(g, inside(ends), BLUE, { "stroke-width": 2.5 });
      for (const [v, f] of ends) {
        const clip = (value) => y(Math.max(-top, Math.min(top, value)));
        line(g, x(v), clip(f - sigma), x(v), clip(f + sigma), ORANGE, { "stroke-width": 3 });
        if (Math.abs(f) <= top) draw(g, "circle", { cx: x(v), cy: y(f), r: 5, fill: BLUE });
      }
      const truncation = (s) => Math.abs(P.stiffness(s) - P.morseStiffness), scatter = (s) => sigma / (Math.SQRT2 * s);
      const [X, Y] = axes(g, [430, 40, 260, 220], { log: true, x: [1e-3, 0.5], y: [1e-4, 100],
        xticks: [[0.001, "0.001"], [0.01, "0.01"], [0.1, "0.1"]], yticks: [[1e-4, "0.0001"], [0.01, "0.01"], [1, "1"], [100, "100"]],
        xlabel: "h (Å)", ylabel: "error of the stiffness (eV/Å²)" });
      const steps = [...Array(136).keys()].map((i) => 10 ** (-3 + 0.02 * i));
      const plot = (f, color, more) => curve(g, steps.map((s) => [s, f(s)]).filter(([, v]) => v > 1e-4 && v < 100).map(([a, b]) => [X(a), Y(b)]), color, more);
      const total = (s) => truncation(s) + scatter(s);
      plot(truncation, BLUE, { "stroke-dasharray": "5 4" });
      plot(scatter, ORANGE, { "stroke-dasharray": "5 4" });
      plot(total, INK);
      if (total(h) < 100) draw(g, "circle", { cx: X(h), cy: Y(total(h)), r: 7, fill: AQUA, stroke: "white", "stroke-width": 2 });
      const best = steps.reduce((a, b) => (total(b) < total(a) ? b : a));
      lab.say(`Exact stiffness \\(${fixed(P.morseStiffness, 2)}\\). The chord gives \\(${fixed(P.stiffness(h), 2)}\\) (curvature, blue), and the force error adds \\(\\pm ${fixed(scatter(h), 2)}\\) (noise, orange). For this force error the best \\(h\\) is about \\(${best.toPrecision(1)}\\ \\text{Å}\\).`);
    };
    lab.update();
  };

  // Chapter 4: interpolation from a finite supercell

  labs.interpolation = (root) => {
    const lab = new Lab(root, "Exact at the dots, wrong between them", [720, 330]);
    const all = [5, -0.9, 0.55, 0.25];
    lab.slider("n", "cells in the supercell", [1, 10, 1], 3, String);
    lab.slider("reach", "longest spring (cells)", [0, 3, 1], 3, (v) => `${v}½`.replace("0½", "½"));
    const g = lab.layer();
    lab.update = () => {
      clear(g);
      const { n, reach } = lab.values, springs = all.slice(0, reach + 1), folded = P.fold(springs, n);
      const [x, y] = axes(g, [55, 40, 370, 225], { x: [0, 0.5], y: [-5, 15], xticks: [[0, "0"], [0.25, "1/4"], [0.5, "1/2"]],
        yticks: ticks(-5, 0, 5, 10, 15), xlabel: "wavevector q", ylabel: "frequency (THz)" });
      const grid = [...Array(101).keys()].map((i) => i / 200);
      let worst = 0, lowest = 0, exactLow = 0;
      for (const j of [0, 1]) {
        const exact = grid.map((q) => P.chain(q, { springs })[j].frequency);
        const guess = grid.map((q) => P.chain(q, { springs: folded })[j].frequency);
        exact.forEach((f, i) => { worst = Math.max(worst, Math.abs(f - guess[i])); lowest = Math.min(lowest, guess[i]); exactLow = Math.min(exactLow, f); });
        curve(g, grid.map((q, i) => [x(q), y(exact[i])]), PALE, { "stroke-width": 7 });
        curve(g, grid.map((q, i) => [x(q), y(guess[i])]), BLUE, { "stroke-width": 2.5 });
        for (let i = 0; i <= n / 2; i++) draw(g, "circle", { cx: x(i / n), cy: y(P.chain(i / n, { springs })[j].frequency), r: 6, fill: ORANGE });
      }
      label(g, 490, 28, "spring between atoms this far apart (eV/Å²)", { fill: GREY, "font-size": 12 });
      label(g, 600, 58, "exact", { "text-anchor": "end", fill: GREY });
      label(g, 690, 58, "recovered", { "text-anchor": "end", fill: GREY });
      all.forEach((_, m) => {
        const row = 92 + 34 * m, exact = springs[m] || 0, found = folded[m];
        const wrong = Math.abs(exact - (found || 0)) > 1e-9;
        label(g, 490, row, `${m || ""}½ cell${m ? "s" : ""}`);
        label(g, 600, row, exact ? fixed(exact, 2) : "0", { "text-anchor": "end" });
        label(g, 690, row, found === undefined || m > (n - 1) / 2 && !found ? "–" : fixed(found, 2) + (wrong ? " ✗" : ""), { "text-anchor": "end", "font-weight": wrong ? 700 : 400 });
      });
      [[PALE, 7, "exact"], [BLUE, 2.5, "interpolated"]].forEach(([color, width, text], i) => {
        line(g, 490, 250 + 22 * i, 520, 250 + 22 * i, color, { "stroke-width": width });
        label(g, 530, 255 + 22 * i, text);
      });
      draw(g, "circle", { cx: 505, cy: 294, r: 6, fill: ORANGE });
      label(g, 530, 299, "measured in the supercell");
      const need = 2 * reach + 1;
      lab.say(exactLow < -0.01 ? "The exact chain itself has imaginary frequencies for this set of springs. Increase the spring range to restore stability."
        : worst < 1e-6 ? `Every spring fits. The interpolation is exact, and ${need} cell${need > 1 ? "s are" : " is"} the minimum for this chain.`
        : `Largest error between the dots: \\(${fixed(worst, 2)}\\ \\mathrm{THz}\\). Springs that reach past half the supercell are added to shorter ones. ` + (lowest < -0.01 ? "Negative values stand for imaginary frequencies: a stable chain looks unstable. " : "") + `This chain needs ${need} cells.`);
    };
    lab.update();
  };

  // Chapter 4: longitudinal and transverse optical waves

  labs.loto = (root) => {
    const lab = new Lab(root, "Where does the charge go?", [720, 330]);
    lab.choice("kind", "wave", ["transverse", "longitudinal"], "longitudinal");
    lab.slider("charge", "Born charge \\(Z\\)", [0, 2, 0.05], 1.1);
    lab.slider("epsilon", "Electronic \\(\\varepsilon\\)", [1, 10, 0.1], 2.5, (v) => fixed(v, 1));
    const g = lab.layer(), side = lab.layer();
    const columns = 18, step = 28, q = 1 / 18;
    lab.animate((time) => {
      clear(g);
      const long = lab.values.kind === "longitudinal", swing = Math.cos(2 * Math.PI * 0.35 * time);
      if (long) for (let i = 0; i < columns; i++) {
        // Bound charge is minus the slope of the polarization, which follows cos(2πqx).
        const charge = Math.sin(2 * Math.PI * q * i) * swing * lab.values.charge / 2;
        draw(g, "rect", { x: 20 + step * i, y: 40, width: step, height: 210, fill: charge > 0 ? BLUE : ORANGE, opacity: 0.55 * Math.abs(charge) });
      }
      for (let i = 0; i < columns; i++) for (let j = 0; j < 7; j++) {
        const sign = (i + j) % 2 ? -1 : 1, shift = 8 * sign * Math.cos(2 * Math.PI * q * i) * swing;
        draw(g, "circle", { cx: 34 + step * i + (long ? shift : 0), cy: 55 + 30 * j - (long ? 0 : shift), r: sign > 0 ? 6 : 8, fill: sign > 0 ? BLUE : ORANGE });
      }
      arrow(g, 200, 280, 330, 280, GREY);
      label(g, 340, 285, "direction of the wave", { fill: GREY });
    });
    lab.update = () => {
      clear(side);
      const { charge, epsilon, kind } = lab.values, high = P.longitudinal(charge, epsilon), low = 3.473;
      const y = (f) => 270 - 230 * Math.min(f, 18) / 18;
      label(side, 570, 28, "frequency (THz)", { fill: GREY });
      line(side, 570, y(0), 570, y(18));
      const apart = Math.max(0, 18 - (y(low) - y(high)));
      [["LO", high, "longitudinal", -apart / 2], ["TO", low, "transverse", apart / 2]].forEach(([name, f, own, nudge]) => {
        const chosen = kind === own;
        line(side, 570, y(f), 620, y(f), chosen ? AQUA : GREY, { "stroke-width": chosen ? 5 : 2 });
        label(side, 628, y(f) + 5 + nudge, `${name} ${fixed(f, 2)}`, { "font-weight": chosen ? 700 : 400 });
      });
      lab.say(kind === "transverse" ? "The ions move across the wave. No charge builds up, and the frequency does not depend on \\(Z\\) or \\(\\varepsilon\\)."
        : charge ? "The ions move along the wave. Blue layers are positive and orange layers negative. Their field pulls the ions back and raises the frequency."
          : "Without a Born charge there is no field and no splitting.");
      lab.redraw();
    };
    lab.update();
  };

  // Chapter 6: energy, momentum and symmetry in a decay

  labs.decay = (root) => {
    const lab = new Lab(root, "Can this optical phonon decay into two acoustic ones?", [720, 340]);
    lab.slider("q0", "Optical wavevector \\(q\\)", [0, 0.5, 0.01], 0);
    lab.slider("ratio", "Mass ratio \\(m_2 / m_1\\)", [1, 4, 0.02], 1.54);
    const g = lab.layer();
    lab.update = () => {
      clear(g);
      const { q0, ratio } = lab.values, options = { heavy: P.LIGHT * ratio };
      const [x, y] = axes(g, [55, 40, 390, 235], { x: [-0.5, 0.5], y: [0, 24], xticks: [[-0.5, "−1/2"], [0, "0"], [0.5, "1/2"]],
        yticks: ticks(0, 5, 10, 15, 20), xlabel: "wavevector p of the first acoustic phonon", ylabel: "frequency (THz)" });
      const target = P.chain(q0, options)[1].frequency, found = P.decays(q0, options);
      const grid = [...Array(201).keys()].map((i) => i / 200 - 0.5);
      curve(g, grid.map((p) => [x(p), y(P.chain(p, options)[0].frequency + P.chain(q0 - p, options)[0].frequency)]), BLUE, { "stroke-width": 2.5 });
      line(g, x(-0.5), y(target), x(0.5), y(target), ORANGE, { "stroke-width": 2.5 });
      label(g, x(0), y(target) - 8, "energy of the optical phonon", { "text-anchor": "middle", "font-size": 13 });
      label(g, x(0), y(22), "blue: two acoustic phonons, p and q − p", { "text-anchor": "middle", "font-size": 13, fill: GREY });
      const allowed = found.some(d => d.strength > 1e-6);
      for (const { q, strength } of found) draw(g, "circle", { cx: x(q), cy: y(target), r: 7, fill: strength > 1e-6 ? AQUA : "white", stroke: strength > 1e-6 ? "white" : INK, "stroke-width": 2 });
      label(g, 500, 28, "cubic coupling from each bond", { fill: GREY });
      const best = found.reduce((a, b) => (!a || b.strength > a.strength ? b : a), null);
      if (best && P.size(best.bonds[0]) > 1e-12) {
        const { bonds } = best;
        // Turn the picture so that the first bond points to the right.
        const total = P.size(bonds[0]) + P.size(bonds[1]), back = [bonds[0][0] / P.size(bonds[0]), -bonds[0][1] / P.size(bonds[0])];
        const [a, b] = bonds.map((v) => P.mul(v, back).map((c) => 170 * c / total));
        const cancel = !allowed, x0 = 510, y0 = 150, lift = cancel ? 12 : 0;
        arrow(g, x0, y0, x0 + a[0], y0 - a[1], BLUE, 4);
        arrow(g, x0 + a[0], y0 - a[1] + lift, x0 + a[0] + b[0], y0 - a[1] - b[1] + lift, ORANGE, 4);
        if (!cancel) arrow(g, x0, y0, x0 + a[0] + b[0], y0 - a[1] - b[1], INK, 2);
        label(g, 500, 250, "blue: bond in the cell", { "font-size": 13 });
        label(g, 500, 270, "orange: bond to the next cell", { "font-size": 13 });
        label(g, 500, 290, cancel ? "sum: zero" : `black: sum, ${fixed(100 * best.strength, 0)}% of the maximum`, { "font-size": 13 });
      } else label(g, 500, 150, found.length ? "zero bond stretch" : "no crossing");
      lab.say(ratio === 1 && q0 === 0.5 ? "At equal masses the two branches meet here. The optical label is ambiguous. Change the mass ratio."
        : !found.length ? "The curves do not meet. Energy conservation forbids the decay."
        : allowed ? "Energy, momentum and symmetry all permit the decay."
          : "The energies match at the open circles, but the two bonds cancel. Symmetry forbids the decay.");
    };
    lab.update();
  };

  // Chapter 6: normal and Umklapp processes

  labs.umklapp = (root) => {
    const lab = new Lab(root, "Add two wavevectors", [720, 400]);
    const g = lab.layer(), unit = 170, cx = 250, cy = 200;
    const points = [[0.3, 0.25], [0.35, -0.15]], clamp = (v) => Math.max(-0.5, Math.min(0.5, v));
    const handles = lab.layer();
    const knobs = points.map((point, i) => {
      const color = [BLUE, AQUA][i];
      const knob = draw(handles, "circle", { r: 10, fill: color, stroke: "white", "stroke-width": 2, tabindex: 0, role: "button",
        "aria-label": `end of wavevector ${i + 1}, move with the arrow keys` });
      lab.drag(knob, (px, py) => { point[0] = clamp((px - cx) / unit); point[1] = clamp((cy - py) / unit); lab.update(); });
      knob.addEventListener("keydown", (event) => {
        const move = { ArrowLeft: [-0.02, 0], ArrowRight: [0.02, 0], ArrowUp: [0, 0.02], ArrowDown: [0, -0.02] }[event.key];
        if (!move) return;
        event.preventDefault();
        point.forEach((v, k) => { point[k] = clamp(v + move[k]); });
        lab.update();
      });
      return knob;
    });
    lab.button("Normal", () => { points[0].splice(0, 2, 0.2, 0.1); points[1].splice(0, 2, 0.15, -0.2); lab.update(); });
    lab.button("Umklapp", () => { points[0].splice(0, 2, 0.3, 0.25); points[1].splice(0, 2, 0.35, -0.15); lab.update(); });
    lab.update = () => {
      clear(g);
      const at = (v) => [cx + unit * v[0], cy - unit * v[1]];
      for (const i of [-1, 0, 1]) for (const j of [-1, 0, 1]) {
        const [x, y] = at([i - 0.5, j + 0.5]);
        draw(g, "rect", { x, y, width: unit, height: unit, fill: i || j ? "none" : "#eef4fc", stroke: PALE, "stroke-width": 1.5 });
        draw(g, "circle", { cx: x + unit / 2, cy: y + unit / 2, r: 3, fill: GREY });
      }
      const sum = [points[0][0] + points[1][0], points[0][1] + points[1][1]];
      const shift = sum.map((v) => Math.ceil(v - 0.5 - 1e-9)), final = sum.map((v, k) => v - shift[k]);
      const umklapp = shift.some(Boolean);
      arrow(g, ...at([0, 0]), ...at(points[0]), BLUE, 4);
      arrow(g, ...at([0, 0]), ...at(points[1]), AQUA, 4);
      line(g, ...at(points[0]), ...at(sum), AQUA, { "stroke-dasharray": "4 4" });
      line(g, ...at(points[1]), ...at(sum), BLUE, { "stroke-dasharray": "4 4" });
      arrow(g, ...at([0, 0]), ...at(sum), umklapp ? GREY : ORANGE, umklapp ? 2 : 4);
      if (umklapp) {
        arrow(g, ...at(sum), ...at(final), GREY, 1.5);
        arrow(g, ...at([0, 0]), ...at(final), ORANGE, 4);
      }
      knobs.forEach((knob, i) => { const [x, y] = at(points[i]); knob.setAttribute("cx", x); knob.setAttribute("cy", y); });
      [[BLUE, "first phonon"], [AQUA, "second phonon"], [ORANGE, "phonon after the collision"], [GREY, "reciprocal lattice vector"]]
        .forEach(([color, text], i) => { if (i < 3 || umklapp) { line(g, 535, 60 + 28 * i, 560, 60 + 28 * i, color, { "stroke-width": 4 }); label(g, 568, 65 + 28 * i, text, { "font-size": 12 }); } });
      label(g, 535, 36, "Drag the two dots.", { fill: GREY });
      label(g, 535, 190, "horizontal wavevector", { fill: GREY });
      label(g, 535, 214, `before ${fixed(sum[0], 2)}`);
      label(g, 535, 238, `after ${fixed(final[0], 2)}`);
      lab.say(umklapp
        ? "Umklapp. The sum leaves the shaded zone and returns by a reciprocal lattice vector. The total crystal momentum has changed."
        : "Normal. The sum stays in the zone, and the total crystal momentum is the same before and after.");
    };
    lab.update();
  };

  // Chapter 1: add translated copies of a cubic energy term.
  labs.phases = (root) => {
    const lab = new Lab(root, "Which three waves survive the sum over cells?", [700, 236]);
    const keys = ["a", "b", "c"];
    keys.forEach((key, i) => lab.slider(key, `\\(q_${i + 1}\\)`, [0,5,1], i + 1, k => k + "/6"));
    const g = lab.layer();
    lab.update = () => {
      clear(g);
      const indices = keys.map(k => lab.values[k]), vectors = P.phases(indices, 6);
      const sum = indices.reduce((a,b) => a+b);
      vectors.forEach(([x,y], i) => {
        const cx = 60 + 116*i;
        label(g, cx, 21, "cell " + i, { "text-anchor": "middle", fill: GREY });
        draw(g, "circle", { cx, cy: 79, r: 39, stroke: PALE, fill: "#f6f9fc" });
        line(g, cx-39,79,cx+39,79,PALE);
        line(g, cx,40,cx,118,PALE);
        arrow(g,cx,79,cx+39*x,79-39*y,i ? BLUE : INK,3);
        label(g,cx,142,(60*i*sum % 360)+"°", { "text-anchor": "middle" });
      });
      label(g, 20,184,"Magnitude of the sum");
      draw(g,"rect",{x:190,y:168,width:450,height:20,rx:4,fill:"#edf1f5"});
      const magnitude = Math.hypot(...[0,1].map(j => vectors.reduce((a,v) => a + v[j],0)));
      draw(g,"rect",{x:190,y:168,width:75*magnitude,height:20,rx:4,fill:AQUA});
      label(g,655,184,fixed(magnitude,0)+" / 6");
      label(g,20,220,"Phase advance per cell = 360° × "+sum+"/6 = "+(60*sum)+"°", {fill: GREY});
      lab.say(sum % 6 ? "The arrows cancel. Repeating the crystal removes this product from the energy."
        : "All six copies add. Translation symmetry permits the term. Other symmetries can still forbid it.");
    };
    lab.update();
  };

  // Chapter 2: classify images under the eight operations of a square.
  labs.star = (root) => {
    const lab = new Lab(root, "Which operations return the same wave?", [700, 312]);
    for (const key of ["x","y"]) lab.slider(key, `\\(q_${key}\\)`, [0,6,1], key === "x" ? 4 : 2, k => k + "/12");
    for (const [name, a, b] of [["General",4,2],["Diagonal",3,3],["\\(X\\)",6,0],["\\(M\\)",6,6],["\\(\\Gamma\\)",0,0]])
      lab.button(name, () => { lab.setters.x(a); lab.setters.y(b); lab.update(); });
    const g = lab.layer();
    lab.update = () => {
      clear(g);
      const {x,y} = lab.values, {images,same,arms} = P.star(x,y);
      draw(g,"rect",{x:32,y:28,width:240,height:240,fill:"#f6f9fc",stroke:GREY});
      for (let i=-5; i<=5; i++) {
        const a = 152+20*i, b = 148+20*i;
        line(g,a,28,a,268,i ? "#e7edf2" : GREY);
        line(g,32,b,272,b,i ? "#e7edf2" : GREY);
      }
      label(g,284,152,"½");
      label(g,147,14,"½");
      const dot = ([a,b],fill,stroke,r) => draw(g,"circle",{cx:152+20*a,cy:148-20*b,r,fill,stroke,"stroke-width":2});
      images.forEach(v => dot(v,"white",BLUE,6));
      arms.forEach(v => dot(v,BLUE,BLUE,6));
      dot([x,y],ORANGE,INK,8);
      label(g,32,299,"Orange = starting point", {fill:INK});
      label(g,327,25,"Operation", {fill:GREY});
      label(g,485,25,"Image × 12", {fill:GREY});
      const names = ["Identity","Turn 90°","Turn 180°","Turn 270°","Reflect in x axis","Reflect in y axis","Reflect in y = x","Reflect in y = −x"];
      images.forEach(([a,b],i) => {
        const row = 50+27*i;
        if (same[i]) draw(g,"rect",{x:315,y:row-18,width:375,height:25,rx:4,fill:"#dff6ef"});
        label(g,327,row,names[i]);
        label(g,485,row,minus("("+a+", "+b+")"));
        label(g,590,row,same[i] ? "same q" : "other arm", {fill:same[i] ? "#00624d" : GREY});
      });
      const count = same.filter(Boolean).length;
      const result = arms.length + (arms.length === 1 ? " arm" : " arms") + " × "
        + count + (count === 1 ? " operation" : " operations") + " = 8";
      label(g,327,290,result,{"font-weight":700});
      lab.say("Count solid dots once each. Hollow dots on opposite edges are equivalent copies. The highlighted rows form the little group.");
    };
    lab.update();
  };

  // Chapter 3: compare the phase at each corner of a proposed cell.
  labs.shape = (root) => {
    const lab = new Lab(root, "How small can the periodic cell be?", [700, 292]);
    lab.choice("waves","Waves",["one","two"],"one");
    lab.choice("shape","Cell",Object.keys(P.cells),"tilted");
    const g = lab.layer();
    lab.update = () => {
      clear(g);
      const {waves,shape} = lab.values, pair = waves === "two";
      const {allowed,count} = P.repeating(shape,pair);
      const xy = ([x,y]) => [114+42*x,158-42*y], sign = x => x % 2 ? "−" : "+";
      for (let i=-2;i<=4;i++) for (let j=-2;j<=3;j++) {
        const [cx,cy] = xy([i,j]);
        const parity = 2*Math.abs(i%2) + Math.abs(j%2);
        const fill = pair ? ["#e2efff","#fff0cb","#dff6ef","#ffede1"][parity] : (i+j)%2 ? "#ffede1" : "#e2efff";
        draw(g,"circle",{cx,cy,r:14,fill});
        label(g,cx,cy+5,pair ? sign(i)+sign(j) : sign(i+j),{"text-anchor":"middle","font-weight":700});
      }
      // Draw translations through the gaps between sites, keeping the signs visible.
      const corner = ([i,j]) => shape === "tilted" ? xy([i-0.5,j]) : xy([i-0.5,j-0.5]);
      const [a,b] = P.cells[shape], end = [a[0]+b[0],a[1]+b[1]];
      curve(g,[a,end,b].map(corner),INK,{"stroke-dasharray":"4 3"});
      [a,b].forEach((v,i) => {
        arrow(g,...corner([0,0]),...corner(v),allowed[i] ? "#00745d" : "#b43a15",3);
        label(g,345,113+30*i,"Step "+(i+1)+"  ("+minus(v.join(", "))+")");
        label(g,495,113+30*i,allowed[i] ? "preserves signs" : "changes signs", {fill:allowed[i] ? "#00745d" : "#b43a15"});
      });
      label(g,345,40,pair ? "q₁ = (½, 0)    q₂ = (0, ½)" : "q = (½, ½)", {"font-size":18});
      label(g,345,69,pair ? "Read the two signs separately." : "A minus sign reverses the displacement.", {fill:GREY});
      label(g,345,194,"Area = "+count+" primitive cell"+(count===1 ? "" : "s"), {"font-weight":700,"font-size":18});
      label(g,345,226,"Smallest possible area = "+(pair ? 4 : 2));
      lab.say(!allowed.every(Boolean) ? "At least one translation changes the wave. The periodic boundary would join different displacements."
        : count === (pair ? 4 : 2) ? "Both steps preserve every sign. This cell has the smallest possible area." : "The square works. Try the tilted cell to halve its area.");
    };
    lab.update();
  };

  // Chapter 5: the slope of tension gives the stiffness at the current length.
  labs.strain = (root) => {
    const lab = new Lab(root, "How does stretching a bond change its vibration?", [700, 302]);
    lab.slider("strain", "Length change \\(s\\)", [-3,3,0.1], 1, v => fixed(v,1)+"%");
    lab.slider("cubic", "Cubic coefficient \\(g\\) (\\(\\mathrm{eV/Å^3}\\))", [-30,30,5], -30, String);
    lab.button("Harmonic", () => { lab.setters.cubic(0); lab.update(); });
    const g = lab.layer();
    lab.update = () => {
      clear(g);
      const s = lab.values.strain / 100, c = lab.values.cubic;
      const {extension, stiffness, frequency, gamma} = P.strained(s,c);
      const tension = u => P.K*u + c*u*u/2;
      const [x,y] = axes(g,[58,35,260,195],{x:[-0.1,0.1],y:[-0.7,0.7],
        xticks:ticks(-0.1,0,0.1),yticks:ticks(-0.5,0,0.5),xlabel:"bond extension (Å)",ylabel:"bond tension (eV/Å)"});
      const [X,Y] = axes(g,[405,35,260,195],{x:[-3,3],y:[10,16],
        xticks:ticks(-3,0,3),yticks:ticks(10,12,14,16),xlabel:"length change (%)",ylabel:"optical frequency at Γ (THz)"});
      const points = Array.from({length:101},(_,i) => (i-50)/50);
      line(g,x(-0.1),y(-0.5),x(0.1),y(0.5),GREY,{"stroke-dasharray":"4 4"});
      line(g,X(-3),Y(P.strained(0,c).frequency),X(3),Y(P.strained(0,c).frequency),GREY,{"stroke-dasharray":"4 4"});
      curve(g,points.map(t => [x(t/10),y(tension(t/10))]),BLUE);
      curve(g,points.map(t => [X(3*t),Y(P.strained(0.03*t,c).frequency)]),BLUE);
      curve(g,[-0.035,0.035].map(d => [x(extension+d),y(tension(extension)+stiffness*d)]),ORANGE,{"stroke-width":3});
      for (const [cx,cy] of [[x(extension),y(tension(extension))],[X(s*100),Y(frequency)]])
        draw(g,"circle",{cx,cy,r:6,fill:ORANGE,stroke:INK});
      label(g,58,296,"Slope = "+fixed(stiffness,2)+" eV/Å²",{"font-weight":700});
      label(g,405,296,fixed(frequency,2)+" THz   ·   γ at zero strain = "+fixed(gamma,1),{"font-weight":700});
      lab.say(c === 0 ? "The tension is linear. Its slope and the frequency stay fixed as you stretch the chain."
        : "Stretching makes the bond "+(c < 0 ? "softer. The frequency falls and \\(\\gamma\\) is positive." : "stiffer. The frequency rises and \\(\\gamma\\) is negative."));
    };
    lab.update();
  };

  // Chapter 5: the free energy chooses the length of the chain
  labs.expansion = (root) => {
    const lab = new Lab(root, "Which length does the warm chain choose?", [720, 335]);
    lab.slider("temp", "Temperature \\(T\\) (\\(\\mathrm{K}\\))", [0, 800, 20], 400, String);
    lab.slider("cubic", "Cubic coefficient \\(g\\) (\\(\\mathrm{eV/Å^3}\\))", [-15, 15, 5], -15, String);
    const g = lab.layer();
    lab.update = () => {
      clear(g);
      const { temp, cubic } = lab.values, now = P.quasiharmonic(temp, cubic);
      const { still, phonons, strain, stiffness } = now;
      const [x, y] = axes(g, [60, 66, 270, 205], { x: [-1.5, 1.5], y: [-6, 10],
        xticks: ticks(-1, 0, 1), yticks: ticks(-5, 0, 5, 10), xlabel: "strain (%)", ylabel: "energy − energy at s = 0 (meV)" });
      const [X, Y] = axes(g, [430, 66, 260, 205], { x: [0, 800], y: [-1.5, 1.5],
        xticks: ticks(0, 400, 800), yticks: ticks(-1, 0, 1), xlabel: "temperature (K)", ylabel: "strain at the minimum (%)" });
      const grid = Array.from({ length: 61 }, (_, i) => (i - 30) / 2000), start = phonons(0);
      const shown = (f) => grid.map((s) => [s, 1000 * f(s)]).filter(([, e]) => e <= 10 && e >= -6).map(([s, e]) => [x(100 * s), y(e)]);
      curve(g, shown(still), GREY);
      curve(g, shown((s) => phonons(s) - start), AQUA);
      curve(g, shown((s) => still(s) + phonons(s) - start), BLUE, { "stroke-width": 3 });
      line(g, X(0), Y(0), X(800), Y(0), PALE);
      curve(g, Array.from({ length: 21 }, (_, i) => [X(40 * i), Y(100 * P.quasiharmonic(40 * i, cubic).strain)]), BLUE);
      const spots = [[x(100 * strain), y(1000 * (still(strain) + phonons(strain) - start))], [X(temp), Y(100 * strain)]];
      for (const [cx, cy] of spots) draw(g, "circle", { cx, cy, r: 6, fill: ORANGE, stroke: INK });
      label(g, 60, 20, "crystal at rest", { fill: GREY });
      label(g, 175, 20, "phonons", { fill: AQUA });
      label(g, 250, 20, "sum", { fill: BLUE, "font-weight": 700 });
      label(g, 430, 20, "Length " + fixed(4 * (1 + strain), 4) + " Å   ·   stiffness " + fixed(stiffness, 1) + " eV", { "font-weight": 700 });
      lab.say(cubic === 0 ? "Ideal springs. The phonon part is flat, and the chain keeps its length at every temperature."
        : temp === 0 ? "Even at \\(T=0\\) the zero-point motion pushes. The minimum is not at zero strain."
          : cubic < 0 ? "The phonons gain free energy when the chain is longer. The minimum lies where this gain balances the springs."
            : "These springs get stiffer when stretched. The chain shrinks when it is heated.");
    };
    lab.update();
  };
  // Chapter 6: compare the velocity with the mode's contribution to heat flow.
  labs.heat = (root) => {
    const lab = new Lab(root, "Which modes carry heat?", [700, 310]);
    lab.choice("branch","Branch",["acoustic","optical"],"acoustic");
    lab.slider("q","Wavevector \\(q\\)",[-0.5,0.5,0.01],0.25);
    lab.slider("temp","Temperature \\(T\\) (\\(\\mathrm{K}\\))",[20,600,10],300,String);
    lab.slider("tau","Lifetime \\(\\tau\\) (\\(\\mathrm{ps}\\))",[0.5,5,0.5],2,v => fixed(v,1));
    const g = lab.layer();
    lab.update = () => {
      clear(g);
      const {q,branch,temp,tau} = lab.values, j = Number(branch === "optical");
      const mode = p => P.heat(p,j,temp,tau);
      const {frequency,slope,speed,capacity,weight} = mode(q);
      const [x,y] = axes(g,[50,36,330,200],{x:[-0.5,0.5],y:[-2,16],
        xticks:ticks(-0.5,-0.25,0,0.25,0.5),yticks:ticks(0,5,10,15),xlabel:"reduced wavevector q",ylabel:"frequency (THz)"});
      const grid = Array.from({length:201},(_,i) => (i-100)/200);
      for (const b of [0,1]) curve(g,grid.map(p => [x(p),y(P.chain(p)[b].frequency)]),b===j ? BLUE : PALE);
      const cusp = !j && q === 0;
      if (!cusp) curve(g,[-0.085,0.085].map(d => [x(q+d),y(frequency+slope*d)]),ORANGE,{"stroke-width":3});
      draw(g,"circle",{cx:x(q),cy:y(frequency),r:6,fill:ORANGE,stroke:INK});
      label(g,428,24,"Velocity   "+(cusp ? "undefined" : fixed(speed,2)+" km/s"),{"font-weight":700});
      line(g,430,55,680,55,PALE);
      line(g,555,45,555,65);
      if (!cusp) arrow(g,555,55,555+13*speed,55,ORANGE,4);
      const bar = (row, title, fraction, color) => {
        label(g,428,row,title);
        draw(g,"rect",{x:428,y:row+9,width:250,height:16,fill:"#edf1f5",rx:3});
        draw(g,"rect",{x:428,y:row+9,width:250*fraction,height:16,fill:color,rx:3});
      };
      bar(103,cusp ? "Rigid translation" : "Heat capacity   "+fixed(capacity,3)+" kB",cusp ? 0 : capacity,BLUE);
      bar(162,"C v² τ   "+(cusp ? "undefined" : fixed(weight,2)+" kB nm²/ps"),cusp ? 0 : weight/360,"#008971");
      label(g,428,211,"Fixed scale from 0 to 360", {fill:GREY,"font-size":13});
      label(g,428,250,"Mean free path", {fill:GREY});
      label(g,428,275,cusp ? "Take a one-sided limit" : fixed(Math.abs(speed)*tau,2)+" nm", {"font-size":19});
      lab.say(cusp ? "At \\(\\Gamma\\) the acoustic mode is a rigid translation. Move one step to either side to see the limiting sound velocities."
        : Math.abs(speed)<1e-6 ? "The tangent is horizontal. This mode can store energy but carries no heat in this model."
          : "Reverse \\(q\\). The velocity reverses, but its square and the contribution to conductivity stay the same.");
    };
    lab.update();
  };

  // Chapter 2: Schur's lemma block-diagonalization on rocksalt
  // Linear algebra page: one matrix in five bases

  labs.blocks = (root) => {
    const lab = new Lab(root, "Block-diagonalize a triangle", [720, 366]);
    const operations = { "turn 120°": { turn: 120 }, "mirror 1": { mirror: 90 }, "mirror 2": { mirror: 210 } };
    const steps = ["1. atoms", "2. split", "3. aligned", "4. sorted", "5. solved"];
    lab.choice("step", "basis", steps, steps[0]);
    lab.choice("operation", "operation", Object.keys(operations), "mirror 2");
    lab.slider("centre", "springs towards the centre", [0, 4, 0.1], 1, (v) => fixed(v, 1));
    const g = lab.layer(), size = 46;
    const ones = [[0, 1], [1, 1]], pairs = [...ones, [2, 2], [4, 2]], four = [...ones, [2, 4]];
    const all = [0, 1, 2, 3, 4, 5].map((i) => [i, 1]);
    const frames = { gamma: [[], pairs, pairs, four, four], phi: [[], four, four, pairs, all] };
    const paint = (x0, table, limit, outline) => {
      table.forEach((row, i) => row.forEach((value, j) => {
        const t = Math.min(1, Math.abs(value) / limit), tone = value > 0 ? [37, 125, 224] : [244, 114, 48];
        const fill = Math.abs(value) < 5e-3 ? "#f7f9fb" : `rgb(${tone.map((c) => Math.round(255 - (0.15 + 0.85 * t) * (255 - c))).join(",")})`;
        draw(g, "rect", { x: x0 + j * size, y: 50 + i * size, width: size, height: size, fill, stroke: "#e4e9ef" });
        if (Math.abs(value) >= 5e-3) label(g, x0 + (j + 0.5) * size, 54 + (i + 0.5) * size, fixed(value, 2),
          { "text-anchor": "middle", "font-size": 12, fill: t > 0.6 ? "white" : INK });
      }));
      outline.forEach(([start, length]) => draw(g, "rect", { x: x0 + start * size + 1, y: 50 + start * size + 1,
        width: length * size - 2, height: length * size - 2, fill: "none", stroke: INK, "stroke-width": 2.2, rx: 3 }));
    };
    const sentences = [
      "Every basis vector moves one atom along \\(x\\) or \\(y\\). The operation exchanges atoms and the springs couple nearly everything.",
      "Every operation now has blocks \\(1,1,2,2\\). The springs no longer couple different irreps. The two copies of \\(E\\) still use different partners.",
      "Both copies of \\(E\\) use the same partners, so their blocks in \\(\\Gamma\\) are equal. Each \\(2\\times2\\) piece of \\(\\Phi\\) is a multiple of the unit matrix.",
      "Only the order has changed: translation and vibration for the first partner, then for the second. The springs form two equal \\(2\\times2\\) blocks.",
      "The \\(2\\times2\\) problem is solved. Each \\(E\\) eigenvalue occurs twice. This last step depends on the springs, the earlier ones do not.",
    ];
    lab.update = () => {
      clear(g);
      lab.clearTags();
      const k = steps.indexOf(lab.values.step);
      const { gamma, phi } = P.triangleBlocks(k + 1, operations[lab.values.operation], lab.values.centre);
      lab.tag(40, 26, "operation \\(U^T\\Gamma U\\)", "left bold");
      lab.tag(404, 26, "springs \\(U^T\\Phi U\\)", "left bold");
      paint(40, gamma, 1, frames.gamma[k]);
      paint(404, phi, 8, frames.phi[k]);
      label(g, 40, 350, "Blue: positive, orange: negative. Frames mark the blocks.", { fill: GREY, "font-size": 12 });
      lab.renderTags();
      lab.say(sentences[k]);
    };
    lab.update();
  };

  labs.schur = (root) => {
    const lab = new Lab(root, "Block-diagonalize \\(\\Phi(q)\\) in rocksalt", [720, 355]);
    lab.choice("point", "Wavevector", ["Gamma", "L", "X"], "X", ["\\(\\Gamma\\)", "\\(L\\)", "\\(X\\)"]);
    lab.slider("d1", "\\(d_1\\) (\\(\\mathrm{eV/Å^2}\\))", [1, 10, 0.1], 5.5, (v) => fixed(v, 1));
    lab.slider("d2", "\\(d_2\\) (\\(\\mathrm{eV/Å^2}\\))", [1, 10, 0.1], 4.5, (v) => fixed(v, 1));
    lab.slider("couple", "Coupling \\(d_{12}\\) (\\(\\mathrm{eV/Å^2}\\))", [-4, 4, 0.2], -3.2, (v) => fixed(v, 1));
    const g = lab.layer();
    const cellColor = (v, maxAbs) => {
      if (Math.abs(v) < 1e-6) return "#f7f9fb";
      const t = Math.min(1, Math.abs(v) / Math.max(maxAbs, 1));
      const rgb = v > 0 ? [37, 125, 224] : [244, 114, 48];
      return `rgb(${rgb.map((c) => Math.round(255 - t * (255 - c))).join(",")})`;
    };
    const drawMatrix = (x0, y0, mat, maxAbs, labels, blocks) => {
      const size = 34;
      for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) {
        const val = mat[i][j];
        draw(g, "rect", { x: x0 + j * size, y: y0 + i * size, width: size, height: size,
          fill: cellColor(val, maxAbs), stroke: "#e4e9ef", "stroke-width": 1 });
        if (Math.abs(val) > 0.05) {
          const strong = Math.abs(val) / Math.max(maxAbs, 1) > 0.65;
          label(g, x0 + (j + 0.5) * size, y0 + (i + 0.5) * size + 4, fixed(val, 1),
            { "text-anchor": "middle", "font-size": 11, fill: strong ? "white" : INK });
        }
      }
      draw(g, "rect", { x: x0, y: y0, width: 6 * size, height: 6 * size, fill: "none", stroke: GREY, "stroke-width": 1.2 });
      labels.forEach((txt, i) => {
        lab.tag(x0 - 8, y0 + (i + 0.5) * size, txt, "right muted");
      });
      if (blocks) blocks.forEach(([start, len, color]) => {
        draw(g, "rect", { x: x0 + start * size + 1, y: y0 + start * size + 1,
          width: len * size - 2, height: len * size - 2, fill: "none", stroke: color, "stroke-width": 2.4, rx: 3 });
      });
    };
    lab.update = () => {
      clear(g);
      lab.clearTags();
      const { point, d1, d2, couple } = lab.values;
      const params = point === "Gamma" ? { dOpt: d1 }
        : point === "L" ? { naPar: d1, clPar: d2, naPerp: 3.2, clPerp: 2.0 }
        : { a11: d1, a22: d2, a12: couple, b11: 4.2, b22: 3.8, b12: 2.4 };
      const res = P.schur(point, params);
      const maxAbs = Math.max(1, ...res.cart.flat().map(Math.abs), ...res.sym.flat().map(Math.abs));
      const cartLabels = ["\\(\\mathrm{Na}_x\\)", "\\(\\mathrm{Na}_y\\)", "\\(\\mathrm{Na}_z\\)",
        "\\(\\mathrm{Cl}_x\\)", "\\(\\mathrm{Cl}_y\\)", "\\(\\mathrm{Cl}_z\\)"];
      const symLabels = point === "Gamma"
        ? ["\\(\\mathrm{ac}_x\\)", "\\(\\mathrm{ac}_y\\)", "\\(\\mathrm{ac}_z\\)",
           "\\(\\mathrm{opt}_x\\)", "\\(\\mathrm{opt}_y\\)", "\\(\\mathrm{opt}_z\\)"]
        : point === "L"
        ? ["\\(\\mathrm{Na}_\\parallel\\)", "\\(\\mathrm{Cl}_\\parallel\\)",
           "\\(\\mathrm{Na}_{\\perp 1}\\)", "\\(\\mathrm{Na}_{\\perp 2}\\)",
           "\\(\\mathrm{Cl}_{\\perp 1}\\)", "\\(\\mathrm{Cl}_{\\perp 2}\\)"]
        : ["\\(\\mathrm{Na}_z\\)", "\\(\\mathrm{Cl}_z\\)",
           "\\(\\mathrm{Na}_x\\)", "\\(\\mathrm{Cl}_x\\)",
           "\\(\\mathrm{Na}_y\\)", "\\(\\mathrm{Cl}_y\\)"];
      const blocks = point === "Gamma" ? [[0, 3, GREY], [3, 3, BLUE]]
        : point === "L" ? [[0, 1, BLUE], [1, 1, ORANGE], [2, 2, AQUA], [4, 2, "#8e44ad"]]
        : [[0, 2, BLUE], [2, 2, AQUA], [4, 2, AQUA]];
      lab.tag(162, 22, "Cartesian basis \\(\\Phi(q)\\)", "bold");
      lab.tag(442, 22, "Symmetry basis \\(U^\\dagger\\Phi(q)U\\)", "bold");
      drawMatrix(60, 44, res.cart, maxAbs, cartLabels, null);
      drawMatrix(340, 44, res.sym, maxAbs, symLabels, blocks);
      // Right column: Na / Cl eigenvector share bars
      lab.tag(642, 22, "Na / Cl share", "bold");
      res.modes.forEach((m, i) => {
        const y = 66 + 60 * i;
        lab.tag(572, y - 8, `\\(${m.label}\\)`, "left");
        lab.tag(712, y - 8, `\\(${fixed(m.freq, 2)}\\,\\mathrm{THz}\\)`, "right muted");
        draw(g, "rect", { x: 572, y: y + 4, width: 138, height: 14, rx: 3, fill: ORANGE });
        draw(g, "rect", { x: 572, y: y + 4, width: 138 * m.naShare, height: 14, rx: 3, fill: BLUE });
        lab.tag(572, y + 30, `\\(\\mathrm{Na}\\ ${Math.round(100 * m.naShare)}\\%\\)`, "left muted");
        lab.tag(710, y + 30, `\\(d_\\alpha = ${m.deg}\\)`, "right muted");
      });
      lab.tag(302, 294, "Blue: positive, orange: negative; outlined blocks are irrep sectors \\(\\phi^{(\\alpha)} \\otimes \\mathbf{1}_{d_\\alpha}\\).", "muted");
      lab.renderTags();
      const summary = point === "Gamma"
        ? `\\(\\Phi(\\Gamma)\\cong \\phi^{(T_{1u})}\\otimes\\mathbf{1}_3\\): \\(1\\) optical derivative (uniform translations vanish).`
        : point === "L"
        ? `\\(\\Phi(L)\\cong A_{1g}\\oplus A_{2u}\\oplus E_g\\oplus E_u\\): \\(4\\) derivatives, every multiplicity \\(m_\\alpha = 1\\) (the coupling slider does not enter).`
        : `\\(\\Phi(X)\\cong \\phi^{(\\parallel)}_{2\\times 2}\\oplus (\\phi^{(\\perp)}_{2\\times 2}\\otimes\\mathbf{1}_2)\\): \\(6\\) derivatives; the two teal \\(2\\times 2\\) partner blocks are identical.`;
      lab.eq(summary);
      lab.say(point === "L"
        ? "Every irrep occurs once (\\(m_\\alpha = 1\\)): changing \\(d_1\\) or \\(d_2\\) shifts the frequencies, but symmetry locks every mode to pure \\(\\mathrm{Na}\\) or pure \\(\\mathrm{Cl}\\)."
        : point === "X"
        ? "Both irreps have multiplicity \\(m_\\alpha = 2\\). Drag \\(d_{12}\\) to watch \\(\\mathrm{Na}\\) and \\(\\mathrm{Cl}\\) mix inside the longitudinal block while the two transverse partner blocks stay strictly degenerate."
        : "At \\(\\Gamma\\) all three axes are partners of one \\(3\\)-dimensional irrep \\(T_{1u}\\). Removing rigid translations leaves a single optical stiffness \\(d_1\\).");
    };
    lab.update();
  };

  // Chapter 2: Nonsymmorphic glide symmetry, projective phase and band sticking
  labs.nonsymmorphic = (root) => {
    const lab = new Lab(root, "A glide applied once and twice", [720, 382]);
    lab.slider("q", "Wavevector \\(q\\)", [0, 0.5, 0.01], 0.5);
    lab.slider("deltaK", "Glide breaking \\(\\Delta K\\) (\\(\\mathrm{eV/Å^2}\\))", [0, 2.5, 0.1], 0, (v) => fixed(v, 1));
    lab.choice("branch", "Branch", ["0", "1"], "0", ["Lower (\\(+e^{-i\\pi q}\\))", "Upper (\\(-e^{-i\\pi q}\\))"]);
    lab.choice("times", "Apply the glide", ["0", "1", "2"], "2", ["not", "once", "twice"]);
    lab.button("Exact glide (\\(\\Delta K = 0\\))", () => { lab.setters.deltaK(0); lab.update(); });
    const plot = lab.layer(), anim = lab.layer();
    const box = [60, 172, 360, 165];
    const xPos = (q) => box[0] + box[2] * q / 0.5;
    const frame = (time) => {
      clear(anim);
      const { q, deltaK, branch, times } = lab.values, j = Number(branch), n = Number(times);
      const res = P.nonsymmorphic(q, { deltaK });
      const mode = res.branches[j];
      const yMid = 80, step = 46;
      line(anim, 26, yMid, 694, yMid, AQUA, { "stroke-dasharray": "6 4", "stroke-width": 1.6 });
      const pts = [];
      for (let cell = 0; cell < 7; cell++) for (const atom of [0, 1]) {
        const x0 = 52 + step * (2 * cell + atom);
        const y0 = yMid + (atom ? 22 : -22);
        const now = P.turn(-time * Math.max(mode.freq, 2) / 22);
        const [before, after] = [0, n].map((k) => 14 * P.mul(P.glided(mode, q, 2 * cell + atom, k), now)[0]);
        pts.push([x0, y0, after, atom, before]);
      }
      pts.forEach(([x0, y0, du, atom], i) => {
        if (i) {
          const [px, py, pdu] = pts[i - 1];
          const strong = (i + n) % 2 === 1;
          line(anim, px + pdu, py, x0 + du, y0, deltaK > 0 ? (strong ? BLUE : ORANGE) : GREY,
            { "stroke-width": deltaK > 0 ? (strong ? 3.2 : 1.3) : 2 });
        }
      });
      pts.forEach(([x0, y0, du, atom, before]) => {
        draw(anim, "circle", { cx: x0 + du, cy: y0, r: 9, fill: atom ? ORANGE : BLUE });
        arrow(anim, x0, y0 + (atom ? 18 : -18), x0 + 1.5 * du, y0 + (atom ? 18 : -18), atom ? ORANGE : BLUE, 2);
        if (n) arrow(anim, x0, y0 + (atom ? 28 : -28), x0 + 1.5 * before, y0 + (atom ? 28 : -28), GREY, 2);
      });
      const ring = (i, style) => draw(anim, "circle", { cx: pts[i][0] + pts[i][2], cy: pts[i][1], r: 14, fill: "none", ...style });
      if (n) ring(4, { stroke: GREY, "stroke-width": 1.6, "stroke-dasharray": "3 3" });
      ring(4 + n, { stroke: INK, "stroke-width": 2 });
    };
    lab.animate(frame);
    lab.update = () => {
      clear(plot);
      lab.clearTags();
      const { q, deltaK, branch } = lab.values, j = Number(branch);
      const [X, Y] = axes(plot, box, { x: [0, 0.5], y: [0, 26], xticks: [[0, "0"], [0.25, "1/4"], [0.5, "1/2"]],
        yticks: ticks(0, 10, 20), xlabel: "", ylabel: "" });
      const grid = Array.from({ length: 101 }, (_, i) => i / 200);
      for (const b of [0, 1]) {
        curve(plot, grid.map((p) => [X(p), Y(P.nonsymmorphic(p, { deltaK }).branches[b].freq)]),
          b === 0 ? BLUE : ORANGE, { "stroke-width": b === j ? 3 : 1.8, opacity: b === j ? 1 : 0.65 });
      }
      const res = P.nonsymmorphic(q, { deltaK });
      line(plot, X(q), box[1], X(q), box[1] + box[3], GREY, { "stroke-dasharray": "4 4" });
      for (const b of [0, 1]) {
        draw(plot, "circle", { cx: X(q), cy: Y(res.branches[b].freq), r: b === j ? 7 : 5,
          fill: b === 0 ? BLUE : ORANGE, stroke: "white", "stroke-width": 2 });
      }
      // Right: complex unit circle of glide eigenvalues lambda_pm = pm e^{-i pi q} and g^2 = e^{-2pi i q}
      const cx = 576, cy = 247, R = 58;
      draw(plot, "circle", { cx, cy, r: R, fill: "#f6f9fc", stroke: PALE, "stroke-width": 1.5 });
      line(plot, cx - R - 10, cy, cx + R + 10, cy, PALE);
      line(plot, cx, cy - R - 10, cx, cy + R + 10, PALE);
      const [gx, gy] = res.g2;
      arrow(plot, cx, cy, cx + R * gx, cy - R * gy, GREY, 2);
      if (deltaK === 0) {
        const [lp, lm] = [res.branches[0].glide, res.branches[1].glide];
        arrow(plot, cx, cy, cx + R * lp[0], cy - R * lp[1], BLUE, 3);
        arrow(plot, cx, cy, cx + R * lm[0], cy - R * lm[1], ORANGE, 3);
        draw(plot, "circle", { cx: cx + R * lp[0], cy: cy - R * lp[1], r: 5, fill: BLUE });
        draw(plot, "circle", { cx: cx + R * lm[0], cy: cy - R * lm[1], r: 5, fill: ORANGE });
      }
      lab.tag(68, 16, "Grey arrows: before. Coloured arrows: after. The ring follows one atom.", "left muted");
      lab.tag(240, 369, "Wavevector \\(q\\)", "muted");
      lab.tag(22, 159, "\\(f\\ (\\mathrm{THz})\\)", "left muted");
      lab.tag(cx, 161, "Factors of the wave", "bold");
      lab.tag(cx + R + 22, cy, "\\(+1\\)", "muted");
      lab.tag(cx - R - 22, cy, "\\(-1\\)", "muted");
      lab.tag(cx, cy - R - 16, "\\(+i\\)", "muted");
      lab.tag(cx, cy + R + 16, "\\(-i\\)", "muted");
      lab.tag(cx, 363, deltaK === 0
        ? "\\(\\lambda_\\pm=\\pm e^{-i\\pi q}\\), grey: \\(g^2=e^{-2\\pi i q}\\)"
        : "Glide broken: \\(g\\) is no longer a symmetry", "muted");
      lab.renderTags();
      const gap = P.nonsymmorphic(0.5, { deltaK }).branches[1].freq - P.nonsymmorphic(0.5, { deltaK }).branches[0].freq;
      const n = Number(lab.values.times), degrees = Math.round(180 * q * n);
      lab.eq(deltaK > 0
        ? `\\(\\text{gap at } q=\\tfrac12:\\ ${fixed(gap, 2)}\\ \\mathrm{THz}\\)`
        : `\\(\\Gamma_q(g)=\\pm e^{-i\\pi q},\\qquad \\Gamma_q(g)^2=e^{-2\\pi i q}=e^{-i\\,${Math.round(360 * q)}^\\circ}\\)`);
      const sign = n === 1 && j === 1 ? " and reverses its sign" : "";
      lab.say(deltaK > 0
        ? "The glide exchanges strong and weak bonds. It is no longer a symmetry, and the branches do not touch."
        : n === 0 ? "This is the wave before the glide. Apply the glide once or twice."
        : n === 2 && Math.abs(q - 0.5) < 0.005 ? "Two glides move every atom by one full cell. At \\(q=\\tfrac12\\) neighbouring cells move in opposite directions, so all arrows are reversed."
        : n === 2 && q < 0.005 ? "Two glides move every atom by one full cell. At \\(q=0\\) all cells move alike, so nothing changes."
        : `${n === 1 ? "One glide" : "Two glides"} at \\(q=${fixed(q, 2)}\\): the phase of the wave changes by \\(-${degrees}^\\circ\\)${sign}.`);
      lab.redraw();
    };
    const area = draw(lab.svg, "rect", { x: box[0], y: box[1], width: box[2], height: box[3], fill: "transparent" });
    lab.drag(area, (px) => { lab.setters.q(Math.max(0, Math.min(0.5, 0.5 * (px - box[0]) / box[2]))); lab.update(); });
    lab.update();
  };

  // Chapter 3: Hierarchical supercells (HS-BID) vs SS-BID and overbundling
  labs.hierarchy = (root) => {
    const lab = new Lab(root, "Hierarchical supercells (HS-BID) and overbundling", [720, 345]);
    lab.choice("dataset", "Benchmark", ["zro2", "nacl"], "zro2", ["\\(\\mathrm{ZrO}_2\\) Table II", "\\(\\mathrm{NaCl}\\) cubic"]);
    lab.slider("p", "DFT scaling \\(N_{\\mathrm{atoms}}^{\\,p}\\)", [1.5, 3.0, 0.1], 2.5, (v) => fixed(v, 1));
    lab.choice("over", "Overbundling", ["on", "off"], "on", ["On", "Off"]);
    const g = lab.layer();
    lab.update = () => {
      clear(g);
      lab.clearTags();
      const { dataset, p, over } = lab.values, useOver = over === "on";
      const res = P.hierarchy(dataset, p, useOver), d = res.data;
      // Left: hierarchy of minimal cells vs full supercell
      lab.tag(180, 20, "Minimum supercells \\(|\\det S|\\)", "bold");
      const maxAtoms = d.fullCells * d.basisAtoms;
      // Full cell bar at top
      const fullW = 290;
      draw(g, "rect", { x: 42, y: 40, width: fullW, height: 24, rx: 4, fill: "#fdeae0", stroke: ORANGE, "stroke-width": 1.6 });
      lab.tag(48, 52, `SS-BID full cell: \\(${d.fullCells}\\) cells (\\(${maxAtoms}\\) atoms, \\(${d.ssRuns}\\) runs)`, "left");
      const rowH = dataset === "zro2" ? 37 : 68;
      const positions = {};
      const textX = dataset === "zro2" ? 132 : 210;
      d.points.forEach((pt, i) => {
        const y = 84 + i * rowH, atoms = pt.det * d.basisAtoms;
        const w = Math.max(22, fullW * (atoms / maxAtoms));
        const carried = useOver && pt.carrier;
        positions[pt.name] = { x: 42 + w, y: y + 12 };
        draw(g, "rect", { x: 42, y, width: w, height: 24, rx: 4,
          fill: carried ? "#f3f5f7" : "#e3f0fd", stroke: carried ? GREY : BLUE,
          "stroke-width": 1.6, "stroke-dasharray": carried ? "4 3" : "none" });
        lab.tag(34, y + 12, `\\(${pt.name}\\)`, "right");
        lab.tag(textX, y + 12, carried
          ? `\\(${atoms}\\) atoms — carried by \\(${pt.carrier}\\)`
          : `\\(${atoms}\\) atoms, \\(${pt.ids}\\) IDs, \\(${pt.runs}\\) runs`, "left" + (carried ? " muted" : ""));
      });
      if (useOver) {
        d.points.forEach((pt) => {
          if (!pt.carrier || !positions[pt.carrier]) return;
          const a = positions[pt.name], b = positions[pt.carrier];
          const midX = Math.max(a.x, b.x) + 18;
          draw(g, "path", { d: `M${a.x + 2} ${a.y} C${midX} ${a.y}, ${midX} ${b.y}, ${b.x + 4} ${b.y}`,
            fill: "none", stroke: AQUA, "stroke-width": 2.2, "stroke-dasharray": "4 2" });
          draw(g, "circle", { cx: b.x + 4, cy: b.y, r: 3.2, fill: AQUA });
        });
      }
      // Right: log-scale relative DFT cost bars
      lab.tag(558, 20, "Relative DFT cost (log scale)", "bold");
      const entries = [
        { name: "SS-BID", cost: res.ssCost, runs: res.ssRuns, color: ORANGE },
        { name: "HS-LID", cost: res.lidCost, runs: res.lidRuns, color: GREY },
        { name: "HS-BID (alone)", cost: res.hsAloneCost, runs: d.points.reduce((s, x) => s + x.runs, 0), color: BLUE },
        { name: "HS-BID (overbundled)", cost: res.hsOverCost, runs: d.points.reduce((s, x) => s + (x.carrier ? 0 : x.runs), 0), color: AQUA },
      ];
      const maxLog = Math.log10(Math.max(...entries.map((e) => e.cost))), minLog = Math.log10(Math.min(...entries.map((e) => e.cost))) - 0.6;
      entries.forEach((e, i) => {
        const y = 66 + 62 * i;
        const frac = (Math.log10(e.cost) - minLog) / Math.max(0.5, maxLog - minLog);
        const w = Math.max(16, 260 * frac);
        const rel = e.cost / res.hsOverCost;
        lab.tag(425, y - 10, `${e.name} (\\(${e.runs}\\) runs)`, "left");
        draw(g, "rect", { x: 425, y: y + 2, width: 265, height: 18, rx: 3, fill: "#edf1f5" });
        draw(g, "rect", { x: 425, y: y + 2, width: w, height: 18, rx: 3, fill: e.color });
        lab.tag(690, y - 10, `\\(${fixed(rel, rel < 2 ? 2 : 1)}\\times\\)`, "right bold");
      });
      lab.renderTags();
      lab.eq(`\\(${d.title}: \\quad \\mathrm{cost} \\propto \\sum_c n_c\\, N_{\\mathrm{atoms},c}^{\\,${fixed(p, 1)}}, \\quad \\frac{\\mathrm{cost}(\\text{SS-BID})}{\\mathrm{cost}(\\text{HS-BID})} = ${fixed(res.speedup, 1)}\\times\\)`);
      lab.say(useOver
        ? `Overbundling carries smaller wavevectors inside larger cells at no extra runs (${res.hsRuns} runs vs. ${d.points.reduce((s, x) => s + x.runs, 0)}). At \\(p = ${fixed(p, 1)}\\), HS-BID is \\(${fixed(res.speedup, 1)}\\times\\) cheaper than SS-BID.`
        : `Even without overbundling (${res.hsRuns} runs), keeping the maximum supercell to \\(${Math.max(...d.points.map((x) => x.det * d.basisAtoms))}\\) atoms instead of \\(${maxAtoms}\\) beats SS-BID by \\(${fixed(res.speedup, 1)}\\times\\). Turn overbundling on to drop redundant small cells.`);
    };
    lab.update();
  };

  // Chapter 4: 2D Wigner-Seitz shortest images and boundary ties
  labs.wignerseitz = (root) => {
    const lab = new Lab(root, "Wigner–Seitz shortest images \\(\\mathcal{I}_R\\) and boundary ties", [720, 345]);
    lab.choice("kind", "Lattice", ["square", "hexagonal", "sheared"], "square",
      ["Square \\(4\\times 4\\)", "Hexagonal \\(3\\times 3\\)", "Sheared \\(4\\times 4\\)"]);
    lab.slider("rx", "\\(R_1\\)", [0, 3, 1], 2, String);
    lab.slider("ry", "\\(R_2\\)", [0, 3, 1], 0, String);
    lab.button("Interior", () => { lab.setters.rx(1); lab.setters.ry(0); lab.update(); });
    lab.button("Boundary tie", () => {
      if (lab.values.kind === "hexagonal") { lab.setters.rx(1); lab.setters.ry(1); }
      else { lab.setters.rx(2); lab.setters.ry(0); }
      lab.update();
    });
    lab.button("Corner tie", () => {
      if (lab.values.kind === "hexagonal") { lab.setters.rx(2); lab.setters.ry(2); }
      else { lab.setters.rx(2); lab.setters.ry(2); }
      lab.update();
    });
    const g = lab.layer();
    lab.update = () => {
      clear(g);
      lab.clearTags();
      const { kind } = lab.values, { n } = P.wignerseitz(kind, 0, 0);
      const rx = lab.values.rx % n, ry = lab.values.ry % n;
      const res = P.wignerseitz(kind, rx, ry);
      const cx = 200, cy = 175, scale = kind === "hexagonal" ? 56 : 46;
      const xy = ([x, y]) => [cx + scale * x, cy - scale * y];
      // Shaded Wigner-Seitz Voronoi cell
      draw(g, "polygon", { points: res.poly.map(xy).map((p) => p.join(",")).join(" "),
        fill: "#e8f3fe", stroke: BLUE, "stroke-width": 2 });
      // Background primitive grid points inside view
      for (let i = -4; i <= 4; i++) for (let j = -4; j <= 4; j++) {
        const [px, py] = xy(res.toCart([i, j]));
        if (px < 22 || px > 380 || py < 22 || py > 328) continue;
        draw(g, "circle", { cx: px, cy: py, r: 2.6, fill: PALE });
      }
      // Periodic copies of R
      res.copies.forEach((c) => {
        const [px, py] = xy(c.cart);
        if (px < 20 || px > 380 || py < 20 || py > 330) return;
        const isShort = res.shortest.includes(c);
        if (isShort) arrow(g, cx, cy, px, py, ORANGE, 2.8);
        draw(g, "circle", { cx: px, cy: py, r: isShort ? 7.5 : 4.5,
          fill: isShort ? ORANGE : "white", stroke: isShort ? INK : GREY, "stroke-width": isShort ? 2 : 1.4 });
      });
      // Anchor at origin
      draw(g, "circle", { cx, cy, r: 8, fill: BLUE, stroke: "white", "stroke-width": 2 });
      lab.tag(cx - 14, cy - 16, "\\(0\\)", "bold");
      lab.tag(200, 18, "Supercell Wigner–Seitz cell around anchor \\(0\\)", "bold");
      // Right info panel: shared vs unshared Fourier factor at q = (0.17, 0.29)
      const mult = res.shortest.length;
      const rx0 = 420;
      lab.tag(rx0, 42, `Selected shift \\(R = (${rx},\\,${ry})\\)`, "left bold");
      lab.tag(rx0, 76, `Shortest distance \\(\\|A R'\\| = ${fixed(res.minDist, 3)}\\)`, "left");
      lab.tag(rx0, 108, `Ties: \\(|\\mathcal{I}_R| = ${mult}\\) (weight \\(1/${mult}\\))`, "left");
      const list = res.shortest.map((c) => `(${c.R[0]},${c.R[1]})`).join(",\\ ");
      lab.tag(rx0, 140, `\\(\\mathcal{I}_R = \\{${list}\\}\\)`, "left muted");
      // Draw complex phase comparison bars (real & imag parts)
      lab.tag(rx0, 182, "Fourier factor at \\(q = (0.17,\\,0.29)\\):", "left bold");
      const [sr, si] = res.shared, [ur, ui] = res.single;
      const fmtC = (r, im) => `${fixed(r, 3)} ${im < 0 ? "-" : "+"} ${fixed(Math.abs(im), 3)}i`;
      draw(g, "rect", { x: rx0, y: 202, width: 280, height: 42, rx: 5, fill: "#e6faf4", stroke: AQUA, "stroke-width": 1.5 });
      lab.tag(rx0 + 10, 223, `Shared ties: \\(${fmtC(sr, si)}\\)`, "left");
      draw(g, "rect", { x: rx0, y: 256, width: 280, height: 42, rx: 5, fill: mult > 1 ? "#fff4ec" : "#f6f9fc",
        stroke: mult > 1 ? ORANGE : PALE, "stroke-width": 1.5 });
      lab.tag(rx0 + 10, 277, `Single image: \\(${fmtC(ur, ui)}\\)`, "left");
      lab.renderTags();
      lab.eq(`\\(\\Phi(q) = \\sum_R \\Phi_{0,R}\\,\\frac{1}{|\\mathcal{I}_R|}\\sum_{R'\\in\\mathcal{I}_R} e^{2\\pi i\\,q\\cdot R'}\\)`);
      lab.say(mult === 1
        ? `\\(R=(${rx},${ry})\\) lies strictly inside the Wigner–Seitz cell, so one periodic copy is strictly closest and gets weight \\(1\\). Try a boundary or corner tie.`
        : mult === 3
        ? `On the hexagonal \\(3\\times 3\\) mesh every tie is at a corner. Three periodic copies sit at the exact same distance \\(${fixed(res.minDist, 3)}\\). Splitting the stiffness equally (\\(\\tfrac{1}{3}\\) each) preserves threefold symmetry.`
        : Math.abs(si) > 1e-9
        ? `On the Wigner–Seitz boundary, \\(${mult}\\) copies tie at distance \\(${fixed(res.minDist, 3)}\\), but they are not opposite to each other. The shared factor stays complex. The atom at \\(-R\\) contributes its complex conjugate.`
        : `On the Wigner–Seitz boundary, \\(${mult}\\) opposite copies tie at distance \\(${fixed(res.minDist, 3)}\\). Sharing weight \\(1/${mult}\\) makes the factor purely real (\\(${fixed(sr, 3)}\\)), whereas keeping one image leaves a symmetry-breaking imaginary part \\(${fixed(ui, 3)}i\\).`);
    };
    lab.update();
  };

  // Chapter 5: Internal atomic relaxation under strain (dimerized chain K1 != K2)
  labs.relaxation = (root) => {
    const lab = new Lab(root, "Internal relaxation under strain", [720, 360]);
    lab.slider("strain", "Strain \\(s\\)", [-3, 3, 0.2], 2.0, (v) => fixed(v, 1) + "%");
    lab.slider("ratio", "Stiffness ratio \\(K_1/K_2\\)", [1, 5, 0.1], 3.5, (v) => fixed(v, 1));
    lab.slider("z", "Internal shift \\(z\\) (\\(\\mathrm{Å}\\))", [-0.08, 0.08, 0.002], 0, (v) => fixed(v, 3));
    lab.button("Clamp (\\(z = 0\\))", () => { lab.setters.z(0); lab.update(); });
    lab.button("Relax (\\(F_{\\mathrm{int}} = 0\\))", () => {
      const r = P.relaxation(lab.values.strain, lab.values.ratio, 0);
      lab.setters.z(Math.max(-0.08, Math.min(0.08, Number(r.zEq.toFixed(3)))));
      lab.update();
    });
    const g = lab.layer();
    lab.update = () => {
      clear(g);
      lab.clearTags();
      const { strain, ratio, z } = lab.values;
      const r = P.relaxation(strain, ratio, z);
      // Top: real-space dimerized chain with force arrows
      const yChain = 56, spacing = 84;
      for (let cell = 0; cell < 4; cell++) {
        const x1 = 68 + cell * 2 * spacing * (1 + r.s);
        const x2 = x1 + spacing * (1 + r.s) + 320 * z;
        const x3 = x1 + 2 * spacing * (1 + r.s);
        // Stiff intra-cell bond K1 (blue, thicker) and soft inter-cell bond K2 (orange, thinner)
        line(g, x1 + 10, yChain, x2 - 10, yChain, BLUE, { "stroke-width": 4.2 });
        if (cell < 3) line(g, x2 + 10, yChain, x3 - 10, yChain, ORANGE, { "stroke-width": 1.6 });
        draw(g, "circle", { cx: x1, cy: yChain, r: 9, fill: INK });
        draw(g, "circle", { cx: x2, cy: yChain, r: 9, fill: AQUA });
        // F_2 = -dV/dz acts on the second atom, and the opposite force on the first.
        const fScale = 60 * r.force;
        arrow(g, x1, yChain - 20, x1 - fScale, yChain - 20, ORANGE, 2.4);
        arrow(g, x2, yChain - 20, x2 + fScale, yChain - 20, ORANGE, 2.4);
      }
      lab.tag(360, 16, "Thick blue: stiff bond \\(K_1\\), thin orange: soft bond \\(K_2\\), orange arrows: net internal force \\(F_{\\mathrm{int}}\\)", "muted");
      // Bottom left: Elastic energy parabola V(s, z) vs z
      const zGrid = Array.from({ length: 81 }, (_, i) => -0.08 + 0.16 * i / 80);
      const vs = zGrid.map((zz) => r.energyAt(zz));
      const vMin = Math.min(...vs), vMax = Math.max(vMin + 0.005, Math.max(...vs));
      const [x1, y1] = axes(g, [60, 130, 260, 175], { x: [-0.08, 0.08], y: [vMin, vMax],
        xticks: [[-0.06, "−0.06"], [0, "0"], [0.06, "0.06"]], yticks: [[vMin, fixed(vMin, 3)], [vMax, fixed(vMax, 3)]],
        xlabel: "", ylabel: "" });
      curve(g, zGrid.map((zz, i) => [x1(zz), y1(vs[i])]), BLUE, { "stroke-width": 2.4 });
      draw(g, "circle", { cx: x1(0), cy: y1(r.VClamped), r: 6, fill: "white", stroke: GREY, "stroke-width": 2 });
      draw(g, "circle", { cx: x1(r.zEq), cy: y1(r.VRelaxed), r: 6, fill: AQUA, stroke: "white", "stroke-width": 2 });
      draw(g, "circle", { cx: x1(z), cy: y1(r.V), r: 7, fill: ORANGE, stroke: INK, "stroke-width": 1.5 });
      lab.tag(190, 114, "Elastic energy \\(V(s, z)\\)", "bold");
      lab.tag(190, 342, "Internal shift \\(z\\) (\\(\\mathrm{Å}\\))", "muted");
      // Bottom right: optical frequency clamped vs relaxed
      const sGrid = Array.from({ length: 61 }, (_, i) => -0.03 + 0.06 * i / 60);
      const fCl = sGrid.map((ss) => r.freqClampedAt(ss)), fRx = sGrid.map((ss) => r.freqRelaxedAt(ss));
      const fLo = Math.floor(Math.min(...fCl, ...fRx) - 0.5), fHi = Math.ceil(Math.max(...fCl, ...fRx) + 0.5);
      const [x2, y2] = axes(g, [420, 130, 265, 175], { x: [-3, 3], y: [fLo, fHi],
        xticks: ticks(-3, 0, 3), yticks: ticks(fLo, Math.round((fLo + fHi) / 2), fHi), xlabel: "", ylabel: "" });
      curve(g, sGrid.map((ss, i) => [x2(100 * ss), y2(fCl[i])]), GREY, { "stroke-dasharray": "5 4", "stroke-width": 2.2 });
      curve(g, sGrid.map((ss, i) => [x2(100 * ss), y2(fRx[i])]), AQUA, { "stroke-width": 2.6 });
      draw(g, "circle", { cx: x2(strain), cy: y2(r.freq), r: 7, fill: ORANGE, stroke: INK, "stroke-width": 1.5 });
      lab.tag(552, 114, "Optical frequency \\(f_{\\mathrm{opt}}(s)\\) (\\(\\mathrm{THz}\\))", "bold");
      lab.tag(552, 342, "Strain \\(s\\) (\\(\\%\\))  ·  dashed: clamped, teal: relaxed", "muted");
      lab.renderTags();
      lab.eq(`\\(K_{\\mathrm{clamped}}=\\tfrac{K_1+K_2}{2}=${fixed(r.kMacroClamped, 2)},\\quad K_{\\mathrm{relaxed}}=\\tfrac{2K_1K_2}{K_1+K_2}=${fixed(r.kMacroRelaxed, 2)}\\ \\mathrm{eV/Å^2},\\quad \\gamma_{\\mathrm{clamped}}=${fixed(r.gammaClamped, 2)},\\quad \\gamma_{\\mathrm{relaxed}}=${fixed(r.gammaRelaxed, 2)}\\)`);
      lab.say(Math.abs(r.force) < 0.02
        ? Math.abs(r.k1 - r.k2) < 1e-9 ? "Equal springs share the strain equally. No internal shift is needed, and relaxation changes nothing."
        : `Equilibrium reached (\\(z \\approx ${fixed(r.zEq, 3)}\\ \\text{Å}\\)): the soft bond takes more of the length change (\\(\\delta_2=${fixed(r.d2, 3)}\\ \\text{Å}\\)) than the stiff bond (\\(\\delta_1=${fixed(r.d1, 3)}\\ \\text{Å}\\)), lowering both the elastic energy and \\(\\gamma\\).`
        : `At \\(z=${fixed(z, 3)}\\ \\text{Å}\\), the unequal bonds exert a net internal force \\(F_{\\mathrm{int}}=${fixed(r.force, 3)}\\ \\mathrm{eV/Å}\\) on every atom. Click Relax to satisfy \\(\\sum_2 \\Phi_{1,2} v_2 = 0\\) at \\(z^*=${fixed(r.zEq, 3)}\\ \\text{Å}\\).`);
    };
    lab.update();
  };

  // Chapter 6: Self-energy diagrams (bubble, tadpole, loop) and spectral peak
  labs.selfenergy = (root) => {
    const lab = new Lab(root, "Self-energy diagrams, bubble–loop cancellation and the spectral line", [720, 355]);
    lab.slider("temp", "Temperature \\(T\\) (\\(\\mathrm{K}\\))", [0, 800, 20], 300, String);
    lab.slider("psi4", "Quartic \\(\\Psi_4\\) (\\(\\mu\\mathrm{eV}\\))", [-50, 150, 5], 50, String);
    lab.choice("tad", "Tadpole", ["off", "on"], "off", ["Off (no free coordinate)", "On (free coordinate)"]);
    const g = lab.layer();
    lab.update = () => {
      clear(g);
      lab.clearTags();
      const { temp, psi4, tad } = lab.values;
      const r = P.selfenergy(temp, psi4, tad === "on");
      // Top strip: three crisp Feynman diagrams (Bubble, Tadpole, Loop)
      const diagBox = (x0, title, color) => {
        draw(g, "rect", { x: x0, y: 12, width: 214, height: 102, rx: 6, fill: "#f9fbfd", stroke: "#e2e8f0" });
        lab.tag(x0 + 107, 26, title, "bold");
        return color;
      };
      // 1. Bubble diagram
      diagBox(20, "Bubble \\(\\Delta^{\\mathrm{bubble}}\\)", BLUE);
      line(g, 48, 66, 103, 66, INK, { "stroke-width": 2.2 });
      draw(g, "circle", { cx: 127, cy: 66, r: 24, fill: "none", stroke: BLUE, "stroke-width": 2.2 });
      line(g, 151, 66, 206, 66, INK, { "stroke-width": 2.2 });
      draw(g, "circle", { cx: 103, cy: 66, r: 4.5, fill: INK });
      draw(g, "circle", { cx: 151, cy: 66, r: 4.5, fill: INK });
      lab.tag(127, 104, `\\(${fixed(r.bubble, 3)}\\ \\mathrm{THz}\\)`, "muted");
      // 2. Tadpole diagram
      diagBox(253, "Tadpole \\(\\Delta^{\\mathrm{tadpole}}\\)", ORANGE);
      line(g, 285, 84, 435, 84, INK, { "stroke-width": 2.2 });
      line(g, 360, 84, 360, 66, ORANGE, { "stroke-width": 2.2, "stroke-dasharray": tad === "on" ? "none" : "3 3" });
      draw(g, "circle", { cx: 360, cy: 54, r: 12, fill: "none", stroke: tad === "on" ? ORANGE : PALE, "stroke-width": 2.2 });
      draw(g, "circle", { cx: 360, cy: 84, r: 4.5, fill: INK });
      draw(g, "circle", { cx: 360, cy: 66, r: 4, fill: tad === "on" ? ORANGE : PALE });
      lab.tag(360, 104, `\\(${fixed(r.tadpole, 3)}\\ \\mathrm{THz}\\)`, "muted");
      // 3. Loop diagram
      diagBox(486, "Quartic loop \\(\\Delta^{\\mathrm{loop}}\\)", AQUA);
      line(g, 518, 84, 668, 84, INK, { "stroke-width": 2.2 });
      draw(g, "circle", { cx: 593, cy: 65, r: 19, fill: "none", stroke: AQUA, "stroke-width": 2.2 });
      draw(g, "circle", { cx: 593, cy: 84, r: 5, fill: INK });
      lab.tag(593, 104, `\\(${r.loop >= 0 ? "+" : ""}${fixed(r.loop, 3)}\\ \\mathrm{THz}\\)`, "muted");

      // Bottom left: spectral function A(f) with harmonic line, shift Delta, and FWHM = 2 Gamma
      const [X, Y] = axes(g, [58, 148, 370, 158], { x: [6, 14], y: [0, 1.3],
        xticks: ticks(6, 8, 10, 12, 14), yticks: [[0, "0"], [0.5, "0.5"], [1, "1.0"]], xlabel: "", ylabel: "" });
      const peak = r.spectral(r.shifted);
      const yScale = (val) => Y(val / peak);
      line(g, X(r.f0), Y(0), X(r.f0), Y(1.2), GREY, { "stroke-dasharray": "4 4", "stroke-width": 1.8 });
      const grid = Array.from({ length: 241 }, (_, i) => 6 + 8 * i / 240);
      const pts = grid.map((f) => [X(f), yScale(r.spectral(f))]);
      const fillPath = `M${X(6)} ${Y(0)} ` + pts.map(([a, b]) => `L${a.toFixed(1)} ${b.toFixed(1)}`).join(" ") + ` L${X(14)} ${Y(0)} Z`;
      draw(g, "path", { d: fillPath, fill: "#e3f0fd" });
      curve(g, pts, BLUE, { "stroke-width": 2.5 });
      // Mark FWHM = 2 Gamma at half-maximum
      const yHalf = yScale(0.5 * peak);
      arrow(g, X(r.shifted - r.gamma), yHalf, X(r.shifted + r.gamma), yHalf, ORANGE, 2.2);
      arrow(g, X(r.shifted + r.gamma), yHalf, X(r.shifted - r.gamma), yHalf, ORANGE, 2.2);
      // Mark frequency shift Delta
      arrow(g, X(r.f0), Y(1.16), X(r.shifted), Y(1.16), AQUA, 2.6);
      lab.tag(242, 340, "Frequency \\(f\\) (THz)  ·  dashed: harmonic \\(f_0\\), orange: \\(\\mathrm{FWHM}=2\\Gamma\\)", "muted");
      lab.tag(24, 134, "\\(A(f)/A_{\\max}\\)", "left muted");

      // Bottom right: signed contribution bars
      lab.tag(575, 138, "Shift contributions (THz)", "bold");
      const zeroX = 575, barScale = 75;
      line(g, zeroX, 156, zeroX, 304, GREY, { "stroke-width": 1.2 });
      [
        ["Bubble", r.bubble, BLUE],
        ["Tadpole", r.tadpole, ORANGE],
        ["Loop", r.loop, AQUA],
        ["Total \\(\\Delta\\)", r.total, INK],
      ].forEach(([name, val, col], i) => {
        const y = 176 + 34 * i, w = Math.max(-110, Math.min(110, barScale * val));
        lab.tag(452, y, name, "left muted");
        draw(g, "rect", { x: w >= 0 ? zeroX : zeroX + w, y: y - 8, width: Math.max(2, Math.abs(w)), height: 16, rx: 3, fill: col });
      });
      lab.renderTags();
      lab.eq(`\\(f_0=${fixed(r.f0, 1)},\\quad \\Delta_{\\mathrm{total}}=${r.total >= 0 ? "+" : ""}${fixed(r.total, 3)}\\ \\mathrm{THz},\\quad \\Gamma=${fixed(r.gamma, 3)}\\ \\mathrm{THz}\\ (\\mathrm{FWHM}=${fixed(r.fwhm, 3)}\\ \\mathrm{THz},\\ \\tau=${fixed(1 / (4 * Math.PI * r.gamma), 2)}\\ \\mathrm{ps})\\)`);
      lab.say(Math.abs(r.total) < 0.08
        ? "Near cancellation: the positive quartic loop almost cancels the negative cubic bubble, leaving a small net shift even though each term is large."
        : r.total > 0
        ? "The positive quartic loop outweighs the negative cubic bubble, hardening the mode at fixed volume. Without the quartic term the shift would have the wrong sign."
        : "The cubic terms soften the mode below \\(f_0\\). Raise \\(T\\) to see both \\(\\Gamma\\) and \\(|\\Delta|\\) grow linearly at high temperature, or raise \\(\\Psi_4\\) to see bubble–loop cancellation.");
    };
    lab.update();
  };

  // Chapter 6: RTA vs full LBTE collective phonon flow
  labs.lbte = (root) => {
    const lab = new Lab(root, "Normal and Umklapp collisions", [720, 345]);
    lab.slider("gn", "Normal rate \\(\\gamma_N\\) (\\(\\mathrm{ps}^{-1}\\))", [0, 12, 0.2], 4.0, (v) => fixed(v, 1));
    lab.slider("gu", "Umklapp rate \\(\\gamma_U\\) (\\(\\mathrm{ps}^{-1}\\))", [0.2, 4, 0.1], 0.5, (v) => fixed(v, 1));
    lab.slider("vr", "Velocity ratio \\(v_2/v_1\\)", [0, 1, 0.05], 0.5, (v) => fixed(v, 2));
    lab.button("Pure Umklapp", () => { lab.setters.gn(0); lab.setters.gu(1.0); lab.update(); });
    lab.button("Moderate", () => { lab.setters.gn(1.2); lab.setters.gu(1.0); lab.update(); });
    lab.button("Hydrodynamic", () => { lab.setters.gn(10.0); lab.setters.gu(0.4); lab.update(); });
    const g = lab.layer();
    lab.update = () => {
      clear(g);
      lab.clearTags();
      const { gn, gu, vr } = lab.values;
      const r = P.lbte(gn, gu, vr);
      // Left: kappa_LBTE and kappa_RTA vs gamma_N / gamma_U
      const ratioMax = 25, kMax = P.lbte(0, gu, vr).kappa * 1.1;
      const [X, Y] = axes(g, [60, 44, 340, 220], { x: [0, ratioMax], y: [0, kMax],
        xticks: ticks(0, 5, 10, 15, 20, 25), yticks: [[0, "0"], [kMax / 2, fixed(kMax / 2, 1)], [kMax, fixed(kMax, 1)]],
        xlabel: "", ylabel: "" });
      const grid = Array.from({ length: 126 }, (_, i) => ratioMax * i / 125);
      curve(g, grid.map((x) => [X(x), Y(P.lbte(x * gu, gu, vr).kappa)]), BLUE, { "stroke-width": 2.8 });
      curve(g, grid.map((x) => [X(x), Y(P.lbte(x * gu, gu, vr).rta)]), ORANGE, { "stroke-dasharray": "6 4", "stroke-width": 2.4 });
      const curX = Math.min(ratioMax, gn / gu);
      line(g, X(curX), Y(0), X(curX), Y(kMax), GREY, { "stroke-dasharray": "3 3" });
      draw(g, "circle", { cx: X(curX), cy: Y(r.kappa), r: 7, fill: BLUE, stroke: "white", "stroke-width": 2 });
      draw(g, "circle", { cx: X(curX), cy: Y(r.rta), r: 7, fill: ORANGE, stroke: "white", "stroke-width": 2 });
      lab.tag(230, 24, "Thermal conductivity vs. Normal/Umklapp ratio", "bold");
      lab.tag(230, 304, "\\(\\gamma_N / \\gamma_U\\)  ·  blue: full LBTE, dashed orange: RTA", "muted");
      lab.tag(24, 38, "\\(\\kappa\\)", "left muted");

      // Right: Eigenvalues of M = diag(4 pi Gamma) + A and conductivity bars
      const rx = 445;
      lab.tag(rx + 125, 24, "Collision matrix \\(M\\) modes", "bold");
      const bar = (y, text, val, maxV, col) => {
        lab.tag(rx, y - 10, text, "left");
        draw(g, "rect", { x: rx, y: y + 2, width: 245, height: 16, rx: 3, fill: "#edf1f5" });
        draw(g, "rect", { x: rx, y: y + 2, width: Math.min(245, 245 * val / maxV), height: 16, rx: 3, fill: col });
      };
      bar(72, `Drift \\(\\lambda_{\\parallel} = \\gamma_U = ${fixed(r.lamDrift, 2)}\\ \\mathrm{ps}^{-1}\\)`, r.lamDrift, 16, AQUA);
      bar(128, `Relative \\(\\lambda_{\\perp} = \\gamma_U + \\gamma_N = ${fixed(r.lamRel, 2)}\\ \\mathrm{ps}^{-1}\\)`, r.lamRel, 16, GREY);
      bar(196, `Full LBTE \\(\\kappa = B^T M^{-1} B = ${fixed(r.kappa, 2)}\\)`, r.kappa, kMax, BLUE);
      bar(252, `RTA \\(\\kappa_{\\mathrm{RTA}} = \\sum B_i^2 / M_{ii} = ${fixed(r.rta, 2)}\\)`, r.rta, kMax, ORANGE);
      lab.tag(rx + 125, 304, `Enhancement \\(\\kappa_{\\mathrm{LBTE}} / \\kappa_{\\mathrm{RTA}} = ${fixed(r.ratio, 2)}\\times\\)`, "bold");
      lab.renderTags();
      lab.eq(`\\(M = \\begin{pmatrix} ${fixed(r.M[0][0], 2)} & ${fixed(r.M[0][1], 2)} \\\\ ${fixed(r.M[1][0], 2)} & ${fixed(r.M[1][1], 2)} \\end{pmatrix}\\ \\mathrm{ps}^{-1},\\qquad \\kappa_{\\mathrm{LBTE}} = \\frac{B_\\parallel^2}{\\gamma_U} + \\frac{B_\\perp^2}{\\gamma_U + \\gamma_N} = ${fixed(r.kappa, 2)}\\)`);
      lab.say(gn < 1e-6
        ? "With \\(\\gamma_N = 0\\) the collision matrix \\(M\\) is diagonal and full LBTE equals RTA exactly."
        : r.ratio > 2
        ? `Strong Normal scattering drives \\(\\kappa_{\\mathrm{RTA}} \\to 0\\), while the collective drift mode feels only the Umklapp rate \\(\\lambda_\\parallel = \\gamma_U\\), keeping \\(\\kappa_{\\mathrm{LBTE}}\\) \\(${fixed(r.ratio, 1)}\\times\\) higher.`
        : `Normal scattering enters \\(M\\) with negative off-diagonal terms that cancel its contribution to the drift eigenvalue \\(\\lambda_\\parallel = \\gamma_U\\). Increase \\(\\gamma_N\\) or click Hydrodynamic to see the RTA break down.`);
    };
    lab.update();
  };

  // Chapter 1: a rigid translation costs nothing

  labs.acoustic = (root) => {
    const lab = new Lab(root, "A rigid shift produces no force", [720, 280]);
    lab.slider("common", "Common shift \\(s\\)", [-0.4, 0.4, 0.01], 0.15);
    lab.slider("relative", "Relative shift \\(r\\)", [-0.35, 0.35, 0.01], 0);
    const g = lab.layer();
    lab.update = () => {
      clear(g);
      const { common, relative } = lab.values;
      const force = P.acoustic(common, relative);
      const base = [180, 540], y = 130;
      const left = base[0] + 90 * (common - relative);
      const right = base[1] + 90 * (common + relative);
      line(g, 40, y, 680, y, PALE);
      line(g, left + 16, y, right - 16, y, GREY, { "stroke-width": 3 });
      draw(g, "circle", { cx: left, cy: y, r: 16, fill: BLUE });
      draw(g, "circle", { cx: right, cy: y, r: 16, fill: ORANGE });
      arrow(g, left, y + 48, left + 70 * force.left, y + 48, BLUE, 3);
      arrow(g, right, y + 48, right + 70 * force.right, y + 48, ORANGE, 3);
      label(g, left, y - 28, "1", { "text-anchor": "middle", fill: BLUE });
      label(g, right, y - 28, "2", { "text-anchor": "middle", fill: ORANGE });
      label(g, 360, 36, "arrows below: forces from the spring", { "text-anchor": "middle", fill: GREY, "font-size": 13 });
      lab.eq(`\\(F_1 = ${fixed(force.left, 2)},\\quad F_2 = ${fixed(force.right, 2)},\\quad F_1+F_2 = ${fixed(force.net, 2)}\\)`);
      lab.say(Math.abs(relative) < 1e-9
        ? "Both atoms moved by the same amount. The spring did not change length, so both forces are zero. That is the acoustic sum rule."
        : "The atoms moved differently, so the spring is " + (relative > 0 ? "stretched" : "compressed") + ". The two forces are equal and opposite, and their sum is still zero.");
    };
    lab.update();
  };

  // Chapter 4: which leg is allowed to be the anchor

  labs.anchors = (root) => {
    const lab = new Lab(root, "Weight of each leg as an anchor", [720, 340]);
    lab.slider("eps", "Third wavevector \\(\\varepsilon\\)", [0, 0.35, 0.01], 0);
    const g = lab.layer();
    lab.update = () => {
      clear(g);
      const e = lab.values.eps;
      const q = [0.3, -0.3 - e, e];
      const w = P.anchorWeights(q);
      q.forEach((value, i) => {
        const x = 70 + i * 150;
        label(g, x + 40, 28, `q${"₁₂₃"[i]} = ${fixed(value, 2)}`, { "text-anchor": "middle" });
        draw(g, "rect", { x, y: 48, width: 80, height: 160, rx: 4, fill: "#edf1f5" });
        draw(g, "rect", { x, y: 208 - 160 * w[i], width: 80, height: 160 * w[i], rx: 4, fill: i === 2 ? ORANGE : BLUE });
        label(g, x + 40, 236, fixed(w[i], 2), { "text-anchor": "middle" });
      });
      label(g, 500, 88, "At ε = 0", { fill: GREY, "font-size": 13 });
      label(g, 500, 116, "weighted  1/2, 1/2, 0", { "font-size": 13 });
      label(g, 500, 144, "equal  1/3 each", { "font-size": 13 });
      label(g, 500, 172, "first anchor  1, 0, 0", { "font-size": 13 });
      label(g, 500, 220, "A leg at Γ is a", { fill: GREY, "font-size": 13 });
      label(g, 500, 242, "poor anchor. Symmetric", { fill: GREY, "font-size": 13 });
      label(g, 500, 264, "packing also removes", { fill: GREY, "font-size": 13 });
      label(g, 500, 286, "the linear slope.", { fill: GREY, "font-size": 13 });
      lab.eq(`\\(w_i\\propto\\sin^2(\\pi q_i),\\qquad w=(${w.map((x) => fixed(x, 2)).join(",\\,")})\\)`);
      lab.say(e < 1e-9
        ? "The third leg sits at \\(\\Gamma\\). Its weight is zero, so the weighted average never uses it as the anchor. An equal average still gives it one third."
        : "Move \\(\\varepsilon\\) back to zero. The orange weight falls, because a leg near \\(\\Gamma\\) should not be the one from which the other images are measured.");
      lab.renderTags();
    };
    lab.update();
  };

  // Chapter 2: Projection operator and explicit symmetry coordinates on Eckold's 10-atom P4mm crystal
  labs.projection = (root) => {
    const lab = new Lab(root, "Projection operator on the ten-atom P4mm cell at Γ", [720, 390]);
    lab.choice("irrep", "Irrep", ["A1", "A2", "B1", "B2", "E1", "E2"], "A1",
      ["\\(A_1\\)", "\\(A_2\\)", "\\(B_1\\)", "\\(B_2\\)", "\\(E\\) (partner 1)", "\\(E\\) (partner 2)"]);
    lab.choice("seed", "Seed arrow", ["z1", "x1", "z2", "x3", "y3", "z3"], "x3",
      ["\\(z_1\\) (Ba)", "\\(x_1\\) (Ba)", "\\(z_2\\) (Ti)", "\\(x_3\\) (O)", "\\(y_3\\) (O)", "\\(z_3\\) (O)"]);
    const SEED_MAP = { z1: [0, 2], x1: [0, 0], z2: [1, 2], x3: [2, 0], y3: [2, 1], z3: [2, 2] };
    const g = lab.layer();
    lab.update = () => {
      clear(g);
      lab.clearTags();
      const [atomIdx, axisIdx] = SEED_MAP[lab.values.seed];
      const res = P.projectP4mm(lab.values.irrep, atomIdx, axisIdx);
      const scale = 250, x0 = 54, y0 = 316;
      const sx = (u) => x0 + u * scale, sy = (v) => y0 - v * scale;
      // Unit cell box and 4 mirror planes
      draw(g, "rect", { x: sx(0), y: sy(1), width: scale, height: scale, fill: "#fbfdff", stroke: GREY, "stroke-width": 1.6 });
      [[0.5, 0, 0.5, 1], [0, 0.5, 1, 0.5], [0, 0, 1, 1], [0, 1, 1, 0]].forEach(([a, b, c, d]) =>
        line(g, sx(a), sy(b), sx(c), sy(d), PALE, { "stroke-dasharray": "4 4", "stroke-width": 1.2 }));
      // Corner copies of atom 1 for visual clarity
      [[1, 0], [0, 1], [1, 1]].forEach(([cx, cy]) =>
        draw(g, "circle", { cx: sx(cx), cy: sy(cy), r: 6.5, fill: "#d9dee4" }));
      // Seed indicator on chosen atom
      const [sa, sb] = res.positions[atomIdx];
      draw(g, "circle", { cx: sx(sa), cy: sy(sb), r: 14, fill: "none", stroke: BLUE, "stroke-dasharray": "3 3", "stroke-width": 1.8 });
      if (axisIdx < 2) {
        const dx = axisIdx === 0 ? 36 : 0, dy = axisIdx === 1 ? -36 : 0;
        arrow(g, sx(sa), sy(sb), sx(sa) + dx, sy(sb) + dy, "#95b9e8", 2.2);
      }
      // Draw atoms and projected displacements
      const maxAmp = Math.max(1e-9, ...res.vectors.map((v) => Math.hypot(v[0], v[1], v[2])));
      res.positions.forEach(([px, py], k) => {
        const cx = sx(px), cy = sy(py), v = res.vectors[k];
        const col = k === 0 ? INK : k === 1 ? ORANGE : BLUE;
        const rad = k < 2 ? 8.5 : 6.5;
        draw(g, "circle", { cx, cy, r: rad, fill: col, stroke: "white", "stroke-width": 1.4 });
        const planar = Math.hypot(v[0], v[1]);
        if (planar > 1e-9) {
          const L = 40 * (planar / maxAmp);
          arrow(g, cx, cy, cx + L * v[0] / planar, cy - L * v[1] / planar, ORANGE, 2.8);
        }
        if (Math.abs(v[2]) > 1e-9) {
          const sign = v[2] > 0;
          draw(g, "circle", { cx, cy, r: rad + 5, fill: "none", stroke: sign ? AQUA : ORANGE, "stroke-width": 2.4 });
          lab.tag(cx + (k === 0 ? 18 : 14), cy - (k === 0 ? 18 : 12), sign ? "\\(+z\\)" : "\\(-z\\)", "bold");
        }
        if (k >= 2) {
          const ox = px < 0.5 ? -13 : 13, oy = py < 0.5 ? 14 : -14;
          label(g, cx + ox, cy + oy, String(k + 1), { "text-anchor": "middle", fill: GREY, "font-size": 10.5 });
        }
      });
      label(g, sx(0) - 14, sy(0) + 15, "1", { "text-anchor": "middle", fill: INK, "font-size": 11 });
      label(g, sx(0.5) + 15, sy(0.5) + 15, "2", { "text-anchor": "middle", fill: ORANGE, "font-size": 11 });
      lab.tag(sx(0.5), 22, "Projected atomic displacements (dashed ring: seed)", "bold");
      lab.tag(sx(0.5), 350, "Orange arrows: \\((u_x, u_y)\\)  ·  teal/orange halos: \\(\\pm u_z\\)", "muted");

      // Right panel: weights table + symbolic result + sparsity blocks of 30x30 U
      const rx = 360;
      lab.tag(rx, 24, `Weights \\(\\tau^{(${res.info.label})}_{\\lambda\\lambda}(g)\\) across \\(4mm\\)`, "left bold");
      res.ops.forEach((op, i) => {
        const bx = rx + i * 42, w = res.info.weights[i];
        const fill = w > 0 ? "#e3f0fd" : w < 0 ? "#fdeae0" : "#f2f4f7";
        const stroke = w > 0 ? BLUE : w < 0 ? ORANGE : PALE;
        draw(g, "rect", { x: bx, y: 42, width: 38, height: 48, rx: 4, fill, stroke, "stroke-width": 1.3 });
        lab.tag(bx + 19, 55, `\\(${op.name}\\)`, "muted");
        lab.tag(bx + 19, 77, `\\(${w > 0 ? "+1" : w < 0 ? "-1" : "0"}\\)`, "bold");
      });
      // Multiplicity & subspace summary box
      const activeBoxY = 110;
      draw(g, "rect", { x: rx, y: activeBoxY, width: 334, height: 100, rx: 6,
        fill: res.vanishes ? "#fff5f0" : "#f5faf8", stroke: res.vanishes ? ORANGE : AQUA, "stroke-width": 1.4 });
      const axisName = ["x", "y", "z"][axisIdx];
      let symFormula = `P^{(${res.info.label})}\\,${axisName}_{${atomIdx + 1}} = 0`;
      lab.tag(rx + 12, activeBoxY + 22, `Irrep \\(${res.info.label}\\): dim \\(d=${res.info.dim}\\), multiplicity \\(m=${res.info.mult}\\)`, "left bold");
      if (res.vanishes) {
        lab.tag(rx + 12, activeBoxY + 52, `\\(P^{(${res.info.label})}\\,${axisName}_{${atomIdx + 1}} = 0\\) `, "left bold");
        lab.tag(rx + 12, activeBoxY + 78, "This seed has zero overlap with the chosen irrep.", "left muted");
      } else {
        const scaleDen = res.info.dim === 2 ? 4 : 8;
        const terms = [];
        res.vectors.forEach((v, k) => {
          ["x", "y", "z"].forEach((ax, a) => {
            if (Math.abs(v[a]) > 1e-9) {
              const c = Math.round(v[a] * scaleDen);
              terms.push({ s: c > 0 ? "+" : "-", ax, k: k + 1, c: Math.abs(c) });
            }
          });
        });
        const common = terms.every((t) => t.c === terms[0].c) ? terms[0].c : 1;
        const pref = common === scaleDen ? "" : `\\tfrac{${common}}{${scaleDen}}\\,[`;
        const suf = common === scaleDen ? "" : "]";
        const expr = terms.map((t, idx) => `${idx === 0 ? (t.s === "-" ? "-" : "") : t.s}${t.ax}_{${t.k}}`).join("");
        symFormula = `P^{(${res.info.label})}\\,${axisName}_{${atomIdx + 1}} = ${pref}${expr}${suf}`;
        const activeAtoms = res.vectors.filter((v) => Math.hypot(v[0], v[1], v[2]) > 1e-9).length;
        const axisRest = Math.hypot(...res.vectors[0], ...res.vectors[1]) < 1e-9;
        lab.tag(rx + 12, activeBoxY + 52, `\\(${activeAtoms}\\) moving atom${activeAtoms > 1 ? "s" : ""}, norm \\(\\|Pv\\|=${fixed(res.norm, 3)}\\)`, "left");
        lab.tag(rx + 12, activeBoxY + 78, axisRest ? "Atoms 1 and 2 on the fourfold axis stay at rest." : "Axial atom moves along the symmetry-allowed direction.", "left muted");
      }
      // Compact 30-column symmetry-coordinate block strip (Eckold Fig. 2.1.3.7 structure)
      lab.tag(rx, 232, "Blocks of the \\(30\\times 30\\) matrix \\(U\\):", "left bold");
      const cols = [
        ["A1", "A_1", 5], ["A2", "A_2", 3], ["B1", "B_1", 3],
        ["B2", "B_2", 3], ["E1", "E(1)", 8], ["E2", "E(2)", 8],
      ];
      let cxOff = rx;
      cols.forEach(([key, lbl, count]) => {
        const w = count * 11, active = key === lab.values.irrep;
        draw(g, "rect", { x: cxOff, y: 248, width: w - 2, height: 48, rx: 3,
          fill: active ? BLUE : "#edf1f5", stroke: active ? INK : GREY, "stroke-width": active ? 2 : 1 });
        lab.tag(cxOff + (w - 2) / 2, 272, `\\(${lbl}\\)`, active ? "bold" : "muted");
        lab.tag(cxOff + (w - 2) / 2, 310, `\\(${count}\\)`, "muted");
        cxOff += w;
      });
      lab.tag(rx + 165, 336, "\\(5 + 3 + 3 + 3 + 8 + 8 = 30\\) coordinates", "muted");
      lab.renderTags();
      lab.eq(`\\(P^{(\\alpha)}_{\\lambda\\lambda} = \\frac{d_\\alpha}{|G|}\\sum_{g\\in 4mm}\\tau^{(\\alpha)*}_{\\lambda\\lambda}(g)\\,\\Gamma(g),\\qquad ${symFormula}\\)`);
      lab.say(res.vanishes
        ? `Applying \\(P^{(${res.info.label})}\\) to \\(${axisName}_{${atomIdx + 1}}\\) cancels to zero across the eight operations of \\(4mm\\). In particular, atoms 1 and 2 sit on the fourfold axis and can never move in any \\(A_2\\), \\(B_1\\), or \\(B_2\\) phonon.`
        : `The projection operator averages \\(\\Gamma(g)\\) over all 8 operations of \\(4mm\\) weighted by \\(\\tau^{(${res.info.label})}(g)\\), turning one local displacement \\(${axisName}_{${atomIdx + 1}}\\) into an exact symmetry coordinate of \\(${res.info.label}\\).`);
    };
    lab.update();
  };

  // Chapter 2: Crossing vs anticrossing and eigenvector exchange
  labs.crossing = (root) => {
    const lab = new Lab(root, "Crossing and avoided crossing", [720, 355]);
    lab.slider("coupling", "Coupling \\(C\\) (\\(\\mathrm{THz}^2\\))", [0, 18, 0.5], 8.0, (v) => fixed(v, 1));
    lab.slider("q", "Wavevector cursor \\(q\\)", [0.02, 0.48, 0.01], 0.14, (v) => fixed(v, 2));
    lab.button("Symmetry line (\\(C = 0\\))", () => { lab.setters.coupling(0); lab.update(); });
    lab.button("Tilted path (\\(C = 8\\))", () => { lab.setters.coupling(8); lab.update(); });
    lab.button("At crossing (\\(q = q^*\\))", () => { lab.setters.q(0.25); lab.update(); });
    const g = lab.layer();
    lab.update = () => {
      clear(g);
      lab.clearTags();
      const { coupling, q } = lab.values;
      const cur = P.crossing(q, coupling);
      // Left: dispersion f_-(q) and f_+(q) colored by L/T character
      const [X, Y] = axes(g, [58, 38, 345, 232], {
        x: [0, 0.5], y: [6.8, 11.4], xticks: [[0, "0"], [0.25, "q*"], [0.5, "0.5"]],
        yticks: ticks(7, 8, 9, 10, 11), xlabel: "", ylabel: "",
      });
      const qs = Array.from({ length: 121 }, (_, i) => 0.01 + 0.48 * i / 120);
      // Uncoupled dashed lines when C > 0
      if (coupling > 0.05) {
        curve(g, qs.map((x) => [X(x), Y(P.crossing(x, 0).fPureL)]), PALE, { "stroke-dasharray": "4 4", "stroke-width": 1.6 });
        curve(g, qs.map((x) => [X(x), Y(P.crossing(x, 0).fPureT)]), PALE, { "stroke-dasharray": "4 4", "stroke-width": 1.6 });
      }
      // Color-blended segments showing continuous eigenvector exchange!
      const blend = (wL) => {
        const r = Math.round(37 * wL + 244 * (1 - wL));
        const gr = Math.round(125 * wL + 114 * (1 - wL));
        const b = Math.round(224 * wL + 48 * (1 - wL));
        return `rgb(${r},${gr},${b})`;
      };
      for (let i = 0; i < qs.length - 1; i++) {
        const p1 = P.crossing(qs[i], coupling), p2 = P.crossing(qs[i + 1], coupling);
        const mid = P.crossing(0.5 * (qs[i] + qs[i + 1]), coupling);
        line(g, X(qs[i]), Y(p1.fLo), X(qs[i + 1]), Y(p2.fLo), blend(mid.loLongShare), { "stroke-width": 3.0 });
        line(g, X(qs[i]), Y(p1.fHi), X(qs[i + 1]), Y(p2.fHi), blend(mid.hiLongShare), { "stroke-width": 3.0 });
      }
      // Gap marker at q*
      if (coupling > 0.2) {
        const atS = P.crossing(cur.qStar, coupling);
        arrow(g, X(cur.qStar), Y(atS.fLo) - 2, X(cur.qStar), Y(atS.fHi) + 2, INK, 1.5);
        arrow(g, X(cur.qStar), Y(atS.fHi) + 2, X(cur.qStar), Y(atS.fLo) - 2, INK, 1.5);
        lab.tag(X(cur.qStar) + 12, Y(atS.fHi) - 18, `\\(\\Delta f = ${fixed(cur.gapAtStar, 2)}\\)`, "left muted");
      }
      // Wavevector cursor
      line(g, X(q), Y(6.8), X(q), Y(11.4), GREY, { "stroke-dasharray": "3 3", "stroke-width": 1.4 });
      draw(g, "circle", { cx: X(q), cy: Y(cur.fHi), r: 6.5, fill: blend(cur.hiLongShare), stroke: INK, "stroke-width": 1.5 });
      draw(g, "circle", { cx: X(q), cy: Y(cur.fLo), r: 6.5, fill: blend(cur.loLongShare), stroke: INK, "stroke-width": 1.5 });
      lab.tag(230, 18, "Branch colour = polarization (blue: L, orange: T)", "bold");
      lab.tag(230, 310, "Wavevector \\(q\\) along path  ·  \\(f\\) (THz)", "muted");

      // Right: Live eigenvector exchange boxes for Upper and Lower branches at cursor q
      const drawModeBox = (yTop, title, freq, vec, longShare) => {
        const bx = 438, bw = 262, bh = 118;
        draw(g, "rect", { x: bx, y: yTop, width: bw, height: bh, rx: 6, fill: "#f9fbfd", stroke: "#dce4ee" });
        lab.tag(bx + 12, yTop + 18, `${title}: \\(f = ${fixed(freq, 2)}\\ \\mathrm{THz}\\)`, "left bold");
        // Atomic polarization schematic (Na and Cl moving opposite along eigenvector)
        const cx = bx + 64, cy = yTop + 72, ux = 32 * vec[0], uy = -32 * vec[1];
        line(g, cx - 34, cy, cx + 34, cy, PALE, { "stroke-dasharray": "2 2" });
        line(g, cx, cy - 30, cx, cy + 30, PALE, { "stroke-dasharray": "2 2" });
        arrow(g, cx - 12, cy, cx - 12 + ux, cy + uy, BLUE, 2.5);
        arrow(g, cx + 12, cy, cx + 12 - ux, cy - uy, ORANGE, 2.5);
        draw(g, "circle", { cx: cx - 12, cy, r: 5.5, fill: BLUE });
        draw(g, "circle", { cx: cx + 12, cy, r: 5.5, fill: ORANGE });
        // Character bars
        const barX = bx + 128, barW = 118;
        lab.tag(barX, yTop + 48, `L share: \\(${Math.round(100 * longShare)}\\%\\)`, "left muted");
        draw(g, "rect", { x: barX, y: yTop + 56, width: barW, height: 10, rx: 2, fill: "#edf1f5" });
        draw(g, "rect", { x: barX, y: yTop + 56, width: barW * longShare, height: 10, rx: 2, fill: BLUE });
        lab.tag(barX, yTop + 84, `T share: \\(${Math.round(100 * (1 - longShare))}\\%\\)`, "left muted");
        draw(g, "rect", { x: barX, y: yTop + 92, width: barW, height: 10, rx: 2, fill: "#edf1f5" });
        draw(g, "rect", { x: barX, y: yTop + 92, width: barW * (1 - longShare), height: 10, rx: 2, fill: ORANGE });
      };
      drawModeBox(38, "Upper branch \\(f_+\\)", cur.fHi, cur.hiVec, cur.hiLongShare);
      drawModeBox(172, "Lower branch \\(f_-\\)", cur.fLo, cur.loVec, cur.loLongShare);
      lab.tag(569, 310, "Sweep \\(q\\) across \\(q^*\\) to watch character swap", "muted");
      lab.renderTags();
      lab.eq(`\\(H(q) = \\begin{pmatrix} ${fixed(cur.A, 1)} & ${fixed(cur.C, 1)} \\\\ ${fixed(cur.C, 1)} & ${fixed(cur.B, 1)} \\end{pmatrix}\\ \\mathrm{THz}^2,\\qquad \\Delta f(q^*) = ${fixed(cur.gapAtStar, 2)}\\ \\mathrm{THz}\\)`);
      lab.say(coupling < 1e-6
        ? "On the symmetry line (\\(C = 0\\)) the two branches belong to different irreps and cross cleanly at \\(q^* = 0.25\\) with zero mixing: each mode keeps pure longitudinal or transverse character."
        : Math.abs(q - cur.qStar) < 0.025
        ? `At \\(q \\approx q^*\\), symmetry allows the two branches to mix (\\(C = ${fixed(coupling, 1)}\\)). A gap \\(\\Delta f = ${fixed(cur.gapAtStar, 2)}\\ \\mathrm{THz}\\) opens, and both eigenstates are 50/50 hybrids.`
        : "With \\(C > 0\\) both modes share the same irrep and repel. Drag \\(q\\) from left to right across \\(q^*\\): the upper branch changes smoothly from orange (transverse) to blue (longitudinal).");
    };
    lab.update();
  };

  // Chapter 6: half width, amplitude and population

  labs.widths = (root) => {
    const lab = new Lab(root, "Half width and the population lifetime", [720, 320]);
    lab.slider("gamma", "Half width \\(\\Gamma\\) (\\(\\mathrm{THz}\\))", [0.02, 0.2, 0.005], 0.05);
    const g = lab.layer();
    lab.update = () => {
      clear(g);
      const row = P.widths(lab.values.gamma);
      const [X, Y] = axes(g, [50, 36, 280, 180], {
        x: [8, 12], y: [0, 1], xticks: [[8, "8"], [10, "10"], [12, "12"]],
        yticks: [[0, "0"]], xlabel: "frequency (THz)", ylabel: "",
      });
      const f0 = 10;
      const peak = 1 / (Math.PI * row.gamma);
      const ys = (f) => (1 / Math.PI) * row.gamma / ((f - f0) ** 2 + row.gamma ** 2);
      const grid = Array.from({ length: 161 }, (_, i) => 8 + 4 * i / 160);
      curve(g, grid.map((f) => [X(f), Y(ys(f) / peak)]), BLUE, { "stroke-width": 2.4 });
      line(g, X(f0 - row.gamma), Y(0.5), X(f0 + row.gamma), Y(0.5), ORANGE, { "stroke-width": 2.5 });
      lab.clearTags();
      lab.tag(X(f0 + row.gamma) + 10, Y(0.5), "\\(2\\Gamma\\)", "left");
      lab.renderTags();
      const [Xt, Yt] = axes(g, [400, 36, 270, 180], {
        x: [0, 2], y: [0, 1], xticks: [[0, "0"], [1, "1"], [2, "2"]],
        yticks: [[0, "0"], [1, "1"]], xlabel: "time (ps)", ylabel: "",
      });
      const times = Array.from({ length: 81 }, (_, i) => 2 * i / 80);
      curve(g, times.map((t) => [Xt(t), Yt(row.amplitude(t))]), AQUA, { "stroke-width": 2.4 });
      curve(g, times.map((t) => [Xt(t), Yt(row.population(t))]), ORANGE, { "stroke-width": 2.4 });
      label(g, 470, 22, "teal: amplitude", { fill: AQUA, "font-size": 13 });
      label(g, 600, 22, "orange: population", { fill: ORANGE, "font-size": 13 });
      lab.eq(`\\(\\mathrm{FWHM}=2\\Gamma=${fixed(row.fwhm, 3)}\\ \\mathrm{THz},\\qquad \\tau=1/(4\\pi\\Gamma)=${fixed(row.lifetime, 2)}\\ \\mathrm{ps}\\)`);
      lab.say("The orange mark is the full width at half maximum. The population is the square of the amplitude, so it falls twice as fast.");
    };
    lab.update();
  };

  const build = () => document.querySelectorAll(".lab[data-lab]").forEach((root) => labs[root.dataset.lab](root));
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", build); else build();
})();
