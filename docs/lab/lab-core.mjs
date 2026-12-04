// In-browser lab: the two private learners from the dissertation, run on the real
// Farrugia accounts. Plain JavaScript, no libraries. Mirrors repro/pipeline.py on
// binned data (32 bins per feature), so values differ slightly from the Python re-run.

export function decode(d) {
  const b = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
  const X = b(d.X), y = b(d.y);
  return { X, y, n: d.rows, d: d.features.length, nTrain: d.train_rows, bins: d.bins, features: d.features };
}

// ---------------------------------------------------------------- randomness
export function rng(seed) {
  let a = seed >>> 0 || 1;
  const next = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const u = () => { let v; do v = next(); while (v === 0); return v; };
  return {
    next,
    int: (n) => Math.floor(next() * n),
    laplace: (scale) => { const v = u() - 0.5; return -scale * Math.sign(v) * Math.log(1 - 2 * Math.abs(v)); },
    gumbel: () => -Math.log(-Math.log(u())),
    shuffle(arr) { for (let i = arr.length - 1; i > 0; i--) { const j = Math.floor(next() * (i + 1)); [arr[i], arr[j]] = [arr[j], arr[i]]; } return arr; },
  };
}

// ---------------------------------------------------------------- data
export function rebalance(D, target, r) {
  const pos = [], neg = [];
  for (let i = 0; i < D.nTrain; i++) (D.y[i] ? pos : neg).push(i);
  if (target === 'natural') return pos.concat(neg);
  const share = pos.length / D.nTrain;
  let P = pos, N = neg;
  if (target >= share) N = r.shuffle(neg.slice()).slice(0, Math.round(pos.length * (1 - target) / target));
  else P = r.shuffle(pos.slice()).slice(0, Math.round(neg.length * target / (1 - target)));
  return r.shuffle(P.concat(N));
}
export const testIdx = (D) => Array.from({ length: D.n - D.nTrain }, (_, k) => D.nTrain + k);

// ---------------------------------------------------------------- metrics
export function averagePrecision(y, s) {
  const o = Array.from(s.keys()).sort((a, b) => s[b] - s[a]);
  const P = y.reduce((a, v) => a + v, 0);
  let tp = 0, fp = 0, ap = 0, prevR = 0;
  const curve = [];
  for (let k = 0; k < o.length; k++) {
    y[o[k]] ? tp++ : fp++;
    if (k + 1 < o.length && s[o[k + 1]] === s[o[k]]) continue; // ties share one threshold
    const rec = tp / P, prec = tp / (tp + fp);
    ap += (rec - prevR) * prec;
    prevR = rec;
    curve.push([rec, prec]);
  }
  return { ap, curve };
}

// ---------------------------------------------------------------- DP booster
// Grislain and Gonzalvez (2021): noisy count histogram for split candidates,
// exponential mechanism on the gain (sensitivity 3 g*^2), Laplace leaves (2 g*/eps).
export function trainBooster(D, idx, eps, opt = {}) {
  const T = opt.trees ?? 20, depth = opt.depth ?? 4, lr = opt.lr ?? 0.3, lam = 1, g = 1, K = 16;
  const r = rng(opt.seed ?? 1), B = D.bins, d = D.d, X = D.X;
  const priv = eps != null;
  const sketchEps = priv ? 0.1 * eps / d : null;
  const cands = [];
  for (let j = 0; j < d; j++) {
    const h = new Float64Array(B);
    for (const i of idx) h[X[i * d + j]]++;
    if (priv) for (let b = 0; b < B; b++) h[b] = Math.max(0, h[b] + r.laplace(1 / sketchEps));
    const tot = h.reduce((a, v) => a + v, 0), cs = new Set();
    let acc = 0, q = 1;
    for (let b = 0; b < B - 1 && tot > 0; b++) {
      acc += h[b];
      while (q <= K && acc >= (q * tot) / (K + 1)) { cs.add(b); q++; }
    }
    cands.push([...cs]);
  }
  const epsTree = priv ? (0.9 * eps) / T : null, epsLevel = priv ? epsTree / 2 / depth : null, epsLeaf = priv ? epsTree / 2 : null;
  const f = new Float64Array(D.n).fill(0.5);
  const trees = [], splitCount = new Float64Array(d);
  let root = null;
  const build = (rows, gr, lvl, record) => {
    if (lvl === depth || rows.length < 2) {
      let s = 0; for (const i of rows) s += gr[i];
      if (priv) s += r.laplace((2 * g) / epsLeaf);
      return { v: Math.max(-g, Math.min(g, -s / (rows.length + lam))) };
    }
    let tot = 0; for (const i of rows) tot += gr[i];
    const opts = [];
    for (let j = 0; j < d; j++) {
      if (!cands[j].length) continue;
      const hs = new Float64Array(B), hc = new Float64Array(B);
      for (const i of rows) { const b = X[i * d + j]; hs[b] += gr[i]; hc[b]++; }
      let cs = 0, cc = 0, b0 = 0;
      for (const t of cands[j]) {
        for (; b0 <= t; b0++) { cs += hs[b0]; cc += hc[b0]; }
        const gain = (cs * cs) / (cc + lam) + ((tot - cs) ** 2) / (rows.length - cc + lam);
        opts.push({ j, t, gain });
      }
    }
    if (!opts.length) return build(rows, gr, depth, false);
    let best = 0, bestKey = -Infinity;
    const logits = opts.map((o) => (priv ? (epsLevel * o.gain) / (6 * g * g) : o.gain));
    for (let k = 0; k < opts.length; k++) {
      const key = priv ? logits[k] + r.gumbel() : logits[k];
      if (key > bestKey) { bestKey = key; best = k; }
    }
    if (record) {
      const m = Math.max(...logits);
      const w = logits.map((l) => (priv ? Math.exp(l - m) : 0));
      const z = w.reduce((a, v) => a + v, 0);
      root = { options: opts.map((o, k) => ({ feature: D.features[o.j], j: o.j, bin: o.t, gain: o.gain, p: priv ? w[k] / z : k === best ? 1 : 0 })), chosen: best };
    }
    const { j, t } = opts[best];
    splitCount[j]++;
    const L = [], R = [];
    for (const i of rows) (X[i * d + j] <= t ? L : R).push(i);
    return { j, t, l: build(L, gr, lvl + 1, false), r: build(R, gr, lvl + 1, false) };
  };
  const apply = (node, i) => { while (node.v === undefined) node = X[i * d + node.j] <= node.t ? node.l : node.r; return node.v; };
  const gr = new Float64Array(D.n);
  for (let k = 0; k < T; k++) {
    for (const i of idx) gr[i] = Math.max(-g, Math.min(g, f[i] - D.y[i]));
    const tree = build(idx, gr, 0, k === 0);
    trees.push(tree);
    for (const i of idx) f[i] += lr * apply(tree, i);
  }
  return {
    score: (i) => { let s = 0.5; for (const t of trees) s += lr * apply(t, i); return s; },
    splitCount, root,
  };
}

// ---------------------------------------------------------------- DP forest
// Fletcher and Islam style, as in diffprivlib 0.6: 10 trees on disjoint slices,
// random feature and random threshold at each node, depth 5, and one leaf label
// chosen by Permute-and-Flip on the class counts.
export function trainForest(D, idx, eps, opt = {}) {
  const T = 10, depth = 5, r = rng(opt.seed ?? 1), d = D.d, B = D.bins, X = D.X;
  const trees = [], splitCount = new Float64Array(d);
  const per = Math.ceil(idx.length / T);
  for (let k = 0; k < T; k++) {
    const rows = idx.slice(k * per, (k + 1) * per);
    const lo = new Float64Array(d), hi = new Float64Array(d).fill(B);
    const grow = (rs, lvl, lo, hi) => {
      if (lvl === depth) {
        let c1 = 0; for (const i of rs) c1 += D.y[i];
        const u = [rs.length - c1, c1];
        const um = Math.max(...u);
        for (const c of r.shuffle([0, 1])) if (r.next() <= Math.exp(eps * (u[c] - um))) return { v: c };
        return { v: u[1] > u[0] ? 1 : 0 };
      }
      const j = r.int(d), t = lo[j] + r.next() * (hi[j] - lo[j]);
      splitCount[j]++;
      const L = [], R = [];
      for (const i of rs) (X[i * d + j] + 0.5 <= t ? L : R).push(i);
      const hl = hi.slice(); hl[j] = t;
      const ll = lo.slice(); ll[j] = t;
      return { j, t, l: grow(L, lvl + 1, lo, hl), r: grow(R, lvl + 1, ll, hi) };
    };
    trees.push(grow(rows, 0, lo, hi));
  }
  const apply = (n, i) => { while (n.v === undefined) n = X[i * d + n.j] + 0.5 <= n.t ? n.l : n.r; return n.v; };
  return { score: (i) => trees.reduce((a, t) => a + apply(t, i), 0) / T, splitCount };
}

// Non-private forest for reference: bagged greedy Gini trees on sqrt(d) features.
export function trainForestNP(D, idx, opt = {}) {
  const T = opt.trees ?? 30, depth = 10, r = rng(opt.seed ?? 1), d = D.d, B = D.bins, X = D.X;
  const m = Math.max(1, Math.round(Math.sqrt(d)));
  const trees = [], splitCount = new Float64Array(d);
  const leaf = (rs) => { let c = 0; for (const i of rs) c += D.y[i]; return { v: rs.length ? c / rs.length : 0 }; };
  const grow = (rs, lvl) => {
    if (lvl === depth || rs.length < 4) return leaf(rs);
    let p = 0; for (const i of rs) p += D.y[i];
    if (p === 0 || p === rs.length) return leaf(rs);
    let best = null, bestG = 0;
    const feats = r.shuffle(Array.from({ length: d }, (_, j) => j)).slice(0, m);
    for (const j of feats) {
      const c = new Float64Array(B), c1 = new Float64Array(B);
      for (const i of rs) { const b = X[i * d + j]; c[b]++; c1[b] += D.y[i]; }
      let n = 0, n1 = 0;
      const N = rs.length, giniP = 1 - (p / N) ** 2 - (1 - p / N) ** 2;
      for (let t = 0; t < B - 1; t++) {
        n += c[t]; n1 += c1[t];
        if (n === 0 || n === N) continue;
        const gl = 1 - (n1 / n) ** 2 - (1 - n1 / n) ** 2;
        const nr = N - n, nr1 = p - n1, grr = 1 - (nr1 / nr) ** 2 - (1 - nr1 / nr) ** 2;
        const gain = giniP - (n / N) * gl - (nr / N) * grr;
        if (gain > bestG) { bestG = gain; best = { j, t }; }
      }
    }
    if (!best) return leaf(rs);
    splitCount[best.j]++;
    const L = [], R = [];
    for (const i of rs) (X[i * d + best.j] <= best.t ? L : R).push(i);
    return { j: best.j, t: best.t, l: grow(L, lvl + 1), r: grow(R, lvl + 1) };
  };
  for (let k = 0; k < T; k++) trees.push(grow(Array.from({ length: idx.length }, () => idx[r.int(idx.length)]), 0));
  const apply = (n, i) => { while (n.v === undefined) n = X[i * d + n.j] <= n.t ? n.l : n.r; return n.v; };
  return { score: (i) => trees.reduce((a, t) => a + apply(t, i), 0) / T, splitCount };
}

// ---------------------------------------------------------------- one experiment
export function run(D, { mechanism, eps, balance, seed }) {
  const r = rng(1000 + seed);
  const idx = rebalance(D, balance, r);
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const model = mechanism === 'booster' ? trainBooster(D, idx, eps, { seed })
    : mechanism === 'forest' ? (eps == null ? trainForestNP(D, idx, { seed }) : trainForest(D, idx, eps, { seed }))
    : null;
  const test = testIdx(D);
  const y = test.map((i) => D.y[i]), s = test.map((i) => model.score(i));
  const { ap, curve } = averagePrecision(y, s);
  const chance = y.reduce((a, v) => a + v, 0) / y.length;
  const top = Array.from(model.splitCount.keys()).sort((a, b) => model.splitCount[b] - model.splitCount[a]).slice(0, 15);
  let pos = 0; for (const i of idx) pos += D.y[i];
  // thin the curve for transfer
  const step = Math.max(1, Math.floor(curve.length / 120));
  return {
    mechanism, eps, balance, seed,
    trainRows: idx.length, trainFraudPct: (100 * pos) / idx.length,
    prAuc: ap, chance, lift: ap / chance,
    curve: curve.filter((_, k) => k % step === 0 || k === curve.length - 1),
    top, root: model.root ?? null,
    ms: (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0,
  };
}
