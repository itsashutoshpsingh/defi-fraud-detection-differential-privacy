/* Re-run charts and the in-browser lab. Reads the re-run summary embedded in the page
   (script#rerun) and runs the learners in a module worker (lab/worker.mjs). */
(function () {
  'use strict';
  var $ = function (id) { return document.getElementById(id); };
  var NS = 'http://www.w3.org/2000/svg';
  function el(n, a, p) { var e = document.createElementNS(NS, n); for (var k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; }
  function txt(n, a, s, p) { var e = el(n, a, p); e.textContent = s; return e; }
  function clear(s) { while (s.firstChild) s.removeChild(s.firstChild); }
  var f2 = function (v) { return Number(v).toFixed(2); };
  var RR = JSON.parse(($('rerun-data') || {}).textContent || '{}');
  var MECH = { booster: 'DP booster', forest: 'DP forest' };

  /* ---------- tiny chart helpers */
  function frame(svg, W, H, m, xs, ys, yTicks, yLabel) {
    clear(svg); svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
    var g = el('g', {}, svg);
    yTicks.forEach(function (t) {
      var y = ys(t); el('line', { x1: m.l, x2: W - m.r, y1: y, y2: y, 'class': 'gl' }, g);
      txt('text', { x: m.l - 8, y: y + 4, 'text-anchor': 'end', 'class': 'tk' }, String(t), g);
    });
    el('line', { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, 'class': 'ax' }, g);
    if (yLabel) txt('text', { x: 12, y: (m.t + H - m.b) / 2, transform: 'rotate(-90 12 ' + (m.t + H - m.b) / 2 + ')', 'text-anchor': 'middle', 'class': 'tk' }, yLabel, g);
    return g;
  }
  function key(ul, items) {
    if (!ul) return; ul.innerHTML = '';
    items.forEach(function (it) {
      var li = document.createElement('li'), s = document.createElementNS(NS, 'svg');
      s.setAttribute('viewBox', '0 0 18 14'); s.setAttribute('aria-hidden', 'true');
      if (it.kind === 'line') el('line', { x1: 0, x2: 18, y1: 7, y2: 7, 'class': it.cls + ' ln' + (it.dash ? ' dash' : '') }, s);
      if (it.kind === 'band') el('rect', { x: 0, y: 2, width: 18, height: 10, 'class': it.cls + ' band' }, s);
      if (it.kind === 'hollow') el('circle', { cx: 9, cy: 7, r: 4.5, 'class': it.cls + ' o', 'stroke-width': 2 }, s);
      if (it.kind === 'floor') el('line', { x1: 0, x2: 18, y1: 7, y2: 7, 'class': 'fl' }, s);
      li.appendChild(s); li.appendChild(document.createTextNode(it.label)); ul.appendChild(li);
    });
  }

  /* ---------- re-run charts */
  function rerunChart(svg, which) {
    if (!svg || !RR.grid) return;
    var W = 560, H = 300, m = { l: 44, r: 16, t: 14, b: 40 };
    var cats, data, rep, xlab;
    if (which === 'eps') {
      cats = ['0.5', '1.0', '3.0', '5.0', '10.0']; data = RR.grid.lift_by_epsilon_natural;
      rep = RR.reported.fig7; xlab = 'Privacy budget ε';
    } else {
      cats = ['natural', '0.2', '0.1', '0.05', '0.02', '0.5']; data = RR.grid.lift_by_balance_eps10;
      rep = RR.reported.fig8; xlab = 'Fraud share of the training partition';
    }
    var names = which === 'eps' ? ['0.5', '1', '3', '5', '10'] : ['Natural', '20%', '10%', '5%', '2%', 'Parity'];
    var xs = function (i) { return m.l + 20 + i * (W - m.l - m.r - 40) / (cats.length - 1); };
    var ys = function (v) { return H - m.b - (v / 5) * (H - m.t - m.b); };
    var g = frame(svg, W, H, m, xs, ys, [0, 1, 2, 3, 4, 5], 'Lift over chance');
    var fy = ys(1.3); el('line', { x1: m.l, x2: W - m.r, y1: fy, y2: fy, 'class': 'floor' }, g);
    names.forEach(function (n, i) { txt('text', { x: xs(i), y: H - m.b + 18, 'text-anchor': 'middle', 'class': 'tk' }, n, g); });
    txt('text', { x: (m.l + W - m.r) / 2, y: H - 4, 'text-anchor': 'middle', 'class': 'tk' }, xlab, g);
    ['booster', 'forest'].forEach(function (mech) {
      var cls = mech === 'booster' ? 'b' : 'f', d = data[mech];
      var up = cats.map(function (c, i) { return xs(i) + ',' + ys(d[c].max); });
      var dn = cats.map(function (c, i) { return xs(i) + ',' + ys(d[c].min); }).reverse();
      el('polygon', { points: up.concat(dn).join(' '), 'class': cls + ' band' }, g);
      el('polyline', { points: cats.map(function (c, i) { return xs(i) + ',' + ys(d[c].mean); }).join(' '), 'class': cls + ' ln' }, g);
      cats.forEach(function (c, i) {
        var dot = el('circle', { cx: xs(i), cy: ys(d[c].mean), r: 4.5, 'class': cls }, g);
        txt('title', {}, MECH[mech] + ', re-run: lift ' + f2(d[c].mean) + ' (seeds ' + f2(d[c].min) + ' to ' + f2(d[c].max) + ')', dot);
        var rv = rep[mech][i];
        var h = el('circle', { cx: xs(i), cy: ys(rv), r: 6.5, 'class': cls + ' o', 'stroke-width': 2 }, g);
        txt('title', {}, MECH[mech] + ', dissertation figure read: lift ' + f2(rv), h);
      });
    });
  }
  function rerunAll() {
    rerunChart($('rr1'), 'eps'); rerunChart($('rr2'), 'bal');
    var k = [{ kind: 'band', cls: 'b', label: 'DP booster, re-run (line: mean, band: 3 seeds)' },
      { kind: 'band', cls: 'f', label: 'DP forest, re-run' },
      { kind: 'hollow', cls: 'b', label: 'Booster, dissertation' }, { kind: 'hollow', cls: 'f', label: 'Forest, dissertation' },
      { kind: 'floor', label: '1.30 floor' }];
    key($('rrkey1'), k); key($('rrkey2'), k);
  }

  /* ---------- lab */
  var worker = null, busy = false, last = null, lastBase = null, reqId = 0;
  var epsIn = $('leps'), epsOut = $('lepsv'), trainBtn = $('ltrain'), sweepBtn = $('lsweep');
  function epsVal() { return Math.pow(10, +epsIn.value); }
  function fmtEps(e) { return e >= 10 ? e.toFixed(0) : e >= 1 ? e.toFixed(1) : e.toFixed(2); }
  function radio(name) { var r = document.querySelector('input[name="' + name + '"]:checked'); return r ? r.value : null; }
  function params() {
    var b = radio('lbal');
    return { mechanism: radio('lmech'), eps: +fmtEps(epsVal()), balance: b === 'natural' ? 'natural' : +b, seed: +radio('lseed') };
  }
  function balName(b) { return b === 'natural' ? 'natural balance' : b === 0.5 ? 'parity' : (b * 100) + '% fraud'; }

  function startWorker() {
    if (!$('labpanel')) return;
    try { worker = new Worker(new URL('lab/worker.mjs', document.baseURI), { type: 'module' }); }
    catch (e) { trainBtn.textContent = 'Lab not supported in this browser'; return; }
    worker.onmessage = function (ev) {
      var m = ev.data;
      if (m.type === 'ready') { trainBtn.disabled = false; trainBtn.textContent = 'Train'; sweepBtn.disabled = false; }
      else if (m.type === 'error') { trainBtn.textContent = 'Could not load the data'; }
      else if (m.type === 'result' && m.id === reqId) { busy = false; trainBtn.disabled = false; trainBtn.textContent = 'Train'; last = m.out; lastBase = m.base; showResult(); }
      else if (m.type === 'progress') { $('lsweepst').textContent = m.done + ' of ' + m.total + ' models'; }
      else if (m.type === 'sweep') { sweepBtn.disabled = false; $('lsweepst').textContent = 'Done.'; drawSweep(m.rows, m.mechanism || radio('lmech'), m.balance); }
    };
  }
  function train() {
    if (busy || !worker) return;
    busy = true; trainBtn.disabled = true; trainBtn.textContent = 'Training…';
    worker.postMessage({ type: 'run', id: ++reqId, params: params(), withBaseline: true });
  }
  function showResult() {
    var r = last, b = lastBase;
    $('lwhat').textContent = MECH[r.mechanism] + ' · ε ' + fmtEps(r.eps) + ' · ' + balName(r.balance) + ' · seed ' + (r.seed + 1);
    $('llift').textContent = 'Lift ' + f2(r.lift);
    var verdict = r.lift <= 1.3 ? 'At or below the 1.30 floor: nothing usable was learned.' : 'Above the 1.30 floor.';
    $('lsub').textContent = 'PR-AUC ' + r.prAuc.toFixed(3) + ' against chance ' + r.chance.toFixed(3) + '. ' + verdict;
    $('lbase').textContent = 'Lift ' + f2(b.lift) + ' (PR-AUC ' + b.prAuc.toFixed(3) + ')';
    var cost = 100 * (1 - r.lift / b.lift);
    $('lcost').textContent = (cost >= 0 ? cost.toFixed(1) + '% of non-private performance lost' : 'none: the private run scored ' + (-cost).toFixed(1) + '% higher by chance');
    $('lrows').textContent = r.trainRows.toLocaleString('en-GB') + ' accounts, ' + r.trainFraudPct.toFixed(1) + '% fraud · trained in ' + Math.round(r.ms) + ' ms';
    var shared = r.top.filter(function (j) { return b.top.indexOf(j) >= 0; }).length;
    $('lover').textContent = shared + ' of the private model\'s 15 most-used features are also in the non-private model\'s top 15 (chance 5.9).';
    drawPR(r, b);
    if (r.root) { rootOpts = r.root.options; drawEM(); }
  }
  function drawPR(r, b) {
    var svg = $('lpr'), W = 520, H = 300, m = { l: 44, r: 14, t: 12, b: 40 };
    var xs = function (v) { return m.l + v * (W - m.l - m.r); }, ys = function (v) { return H - m.b - v * (H - m.t - m.b); };
    var g = frame(svg, W, H, m, xs, ys, [0, 0.25, 0.5, 0.75, 1], 'Precision');
    [0, 0.25, 0.5, 0.75, 1].forEach(function (t) { txt('text', { x: xs(t), y: H - m.b + 18, 'text-anchor': 'middle', 'class': 'tk' }, String(t), g); });
    txt('text', { x: (m.l + W - m.r) / 2, y: H - 4, 'text-anchor': 'middle', 'class': 'tk' }, 'Recall: share of fraud caught', g);
    el('line', { x1: xs(0), x2: xs(1), y1: ys(r.chance), y2: ys(r.chance), 'class': 'floor' }, g);
    var cls = r.mechanism === 'booster' ? 'b' : 'f';
    var path = function (c) { return [[0, c.length ? c[0][1] : 1]].concat(c).map(function (p) { return xs(p[0]) + ',' + ys(p[1]); }).join(' '); };
    el('polyline', { points: path(b.curve), 'class': 'np ln dash' }, g);
    el('polyline', { points: path(r.curve), 'class': cls + ' ln' }, g);
    key($('lprkey'), [{ kind: 'line', cls: cls, label: MECH[r.mechanism] + ', ε ' + fmtEps(r.eps) },
      { kind: 'line', cls: 'np', dash: true, label: 'Same mechanism without privacy' }, { kind: 'floor', label: 'Chance' }]);
  }

  /* exponential mechanism view, recomputed live from the root candidates */
  var rootOpts = null;
  function drawEM() {
    var svg = $('lem'); if (!svg) return;
    if (!rootOpts) return;
    var eps = epsVal(), epsLevel = 0.9 * eps / 20 / 2 / 4;
    var logits = rootOpts.map(function (o) { return epsLevel * o.gain / 6; });
    var mx = Math.max.apply(null, logits), w = logits.map(function (l) { return Math.exp(l - mx); });
    var z = w.reduce(function (a, v) { return a + v; }, 0);
    var opts = rootOpts.map(function (o, i) { return { f: o.feature, bin: o.bin, gain: o.gain, p: w[i] / z }; })
      .sort(function (a, b) { return b.gain - a.gain; });
    var top = opts.slice(0, 12), rest = opts.slice(12).reduce(function (a, o) { return a + o.p; }, 0);
    var W = 560, rowH = 22, m = { l: 230, r: 60, t: 6, b: 8 }, H = m.t + m.b + rowH * (top.length + 1);
    clear(svg); svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
    var xs = function (p) { return m.l + p * (W - m.l - m.r); };
    var rows = top.concat([{ f: 'the other ' + (opts.length - 12) + ' candidates', p: rest, other: true }]);
    rows.forEach(function (o, i) {
      var y = m.t + i * rowH;
      var name = o.other ? o.f : (o.f.length > 30 ? o.f.slice(0, 29) + '…' : o.f) + ' ≤ bin ' + o.bin;
      txt('text', { x: m.l - 8, y: y + 15, 'text-anchor': 'end', 'class': i === 0 ? 'strong' : 'tk' }, name, svg);
      el('rect', { x: m.l, y: y + 4, width: Math.max(1, xs(o.p) - m.l), height: rowH - 8, rx: 2, 'class': o.other ? 'np' : 'b' }, svg);
      txt('text', { x: xs(o.p) + 6, y: y + 15, 'class': 'tk' }, (100 * o.p).toFixed(o.p < 0.01 ? 2 : 1) + '%', svg);
    });
    $('lemnote').textContent = 'At ε ' + fmtEps(eps) + ' each split level gets ε ' + epsLevel.toPrecision(2) + '. The best candidate (top row, highest gain) is picked with probability ' + (100 * top[0].p).toFixed(1) + '%; a uniform lottery over ' + opts.length + ' candidates would give ' + (100 / opts.length).toFixed(1) + '%.';
  }

  function sweep() {
    if (!worker) return;
    sweepBtn.disabled = true;
    var p = params(), eps = [0.1, 0.25, 0.5, 1, 2, 3, 5, 10];
    worker.postMessage({ type: 'sweep', id: ++reqId, mechanism: p.mechanism, balance: p.balance, eps: eps, seeds: [0, 1, 2] });
    reqId; sweepState = { mechanism: p.mechanism, balance: p.balance };
  }
  var sweepState = null;
  function drawSweep(rows) {
    var mech = sweepState.mechanism, bal = sweepState.balance;
    var svg = $('lsw'), W = 560, H = 300, m = { l: 44, r: 16, t: 12, b: 40 };
    var lx = function (e) { return Math.log10(e); }, x0 = lx(0.1), x1 = lx(10);
    var xs = function (e) { return m.l + 16 + (lx(e) - x0) / (x1 - x0) * (W - m.l - m.r - 32); };
    var ys = function (v) { return H - m.b - (v / 5) * (H - m.t - m.b); };
    var g = frame(svg, W, H, m, xs, ys, [0, 1, 2, 3, 4, 5], 'Lift over chance');
    [0.1, 0.5, 1, 3, 10].forEach(function (e) { txt('text', { x: xs(e), y: H - m.b + 18, 'text-anchor': 'middle', 'class': 'tk' }, String(e), g); });
    txt('text', { x: (m.l + W - m.r) / 2, y: H - 4, 'text-anchor': 'middle', 'class': 'tk' }, 'Privacy budget ε (log scale)', g);
    el('line', { x1: m.l, x2: W - m.r, y1: ys(1.3), y2: ys(1.3), 'class': 'floor' }, g);
    var cls = mech === 'booster' ? 'b' : 'f', by = {};
    rows.forEach(function (r) { (by[r.eps] = by[r.eps] || []).push(r.lift); el('circle', { cx: xs(r.eps), cy: ys(r.lift), r: 2.5, 'class': cls, opacity: 0.45 }, g); });
    var es = Object.keys(by).map(Number).sort(function (a, b) { return a - b; });
    el('polyline', { points: es.map(function (e) { var v = by[e]; return xs(e) + ',' + ys(v.reduce(function (a, x) { return a + x; }, 0) / v.length); }).join(' '), 'class': cls + ' ln' }, g);
    var items = [{ kind: 'line', cls: cls, label: MECH[mech] + ' in your browser, ' + balName(bal) + ' (dots: seeds)' }];
    if (bal === 'natural' && RR.grid) {
      var d = RR.grid.lift_by_epsilon_natural[mech];
      Object.keys(d).forEach(function (k) {
        var e = +k, c = el('circle', { cx: xs(e), cy: ys(d[k].mean), r: 6.5, 'class': cls + ' o', 'stroke-width': 2 }, g);
        txt('title', {}, 'Python re-run at ε ' + e + ': lift ' + f2(d[k].mean), c);
      });
      items.push({ kind: 'hollow', cls: cls, label: 'Python re-run, mean of 3 seeds' });
    }
    items.push({ kind: 'floor', label: '1.30 floor' });
    key($('lswkey'), items);
  }

  function wire() {
    if (!$('labpanel')) return;
    var sync = function () { epsOut.textContent = fmtEps(epsVal()); drawEM(); };
    epsIn.addEventListener('input', sync); sync();
    trainBtn.addEventListener('click', train);
    sweepBtn.addEventListener('click', sweep);
    startWorker();
  }
  rerunAll(); wire();
  window.addEventListener('themechange', rerunAll);
})();
