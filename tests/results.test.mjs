import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { summarise, embed } from '../scripts/build.mjs';

const root = new URL('..', import.meta.url);
const read = (p) => readFileSync(new URL(p, root), 'utf8');
const r = JSON.parse(read('data/results.json'));
const arms = r.arms.map((a) => a.id);
const chance = Object.fromEntries(r.arms.map((a) => [a.id, a.chance]));

test('the grid adds up to the stated 1,296 configurations', () => {
  const g = r.grid;
  const privatePerArm = g.private_mechanisms * g.epsilons.length * g.balances.length * g.seeds;
  const controlsPerArm = g.non_private_controls * g.balances.length * g.seeds;
  assert.equal(privatePerArm + controlsPerArm, g.stated_per_arm);
  assert.equal(g.arms * g.stated_per_arm, g.stated_total);
  assert.equal(g.stated_total, 1296);
  assert.equal(g.arms * g.epsilons.length * g.balances.length * g.seeds, g.stated_matched_pairs);
  assert.equal(r.mechanism_comparison.matched_pairs, g.stated_matched_pairs);
  assert.equal(arms.length, g.arms);
});

test('dataset counts are internally consistent', () => {
  const d = Object.fromEntries(r.datasets.map((x) => [x.id, x]));
  assert.equal(d.bccc.fraud + d.bccc.legit, d.bccc.rows);
  assert.equal(d.elliptic.rows + d.elliptic.rows_unlabelled, d.elliptic.rows_total);
  for (const x of [d.bccc, d.farrugia, d.elliptic]) {
    assert.equal(+(100 * x.fraud / x.rows).toFixed(3), x.fraud_rate_pct, x.id);
  }
  assert.equal(+(100 - d.bccc.fraud_rate_pct).toFixed(3), r.preparation.accuracy_of_all_legit_pct);
});

test('values sit in range', () => {
  for (const a of arms) {
    assert.ok(chance[a] > 0 && chance[a] < 1, a);
    // PR-AUC is at most 1, so lift can never exceed 1 / chance
    for (const v of Object.values(r.lift_eps10.rows[a])) assert.ok(v >= 0 && v <= 1 / chance[a], `${a} lift ${v}`);
  }
  for (const row of Object.values(r.privacy_cost_pct_eps10.rows)) for (const v of Object.values(row)) assert.ok(v >= 0 && v <= 100);
  for (const row of Object.values(r.kruskal_wallis.rows)) for (const t of Object.values(row)) {
    assert.ok(t.p > 0 && t.p <= 1);
    assert.ok(t.effect === null || (t.effect > 0 && t.effect <= 1));
  }
  for (const row of Object.values(r.explanation_overlap.rows)) for (const v of Object.values(row)) assert.ok(v >= 0 && v <= 15);
  for (const a of r.audit.rows) assert.ok(a.guess_accuracy > 0 && a.guess_accuracy < 1);
  for (const m of Object.values(r.membership.rows)) assert.ok(m.blind >= 0 && m.blind <= 1 && Math.abs(m.private_max_abs) <= 1);
  assert.deepEqual(Object.keys(r.lift_eps10.rows).sort(), [...arms].sort());
});

test('the headline claims follow from the tables', () => {
  const vr = Object.values(r.variance_ratio.rows);
  assert.ok(vr.every((v) => v.forest > 1), 'class balance governs the forest on every arm');
  assert.ok(vr.every((v) => v.booster < 1 && v.booster_fig9 < 1), 'the budget governs the booster on every arm');
  assert.equal(Math.min(...vr.map((v) => v.forest)), 20.6);
  assert.equal(Math.max(...vr.map((v) => v.forest)), 3644225.8);

  const kw = Object.values(r.kruskal_wallis.rows);
  const sig = (k) => kw.filter((x) => x[k].p < 0.05).length;
  assert.equal(sig('booster_budget'), 6);
  assert.equal(sig('forest_budget'), 1, 'forest budget fails significance on five of six arms');
  assert.equal(sig('forest_balance'), 5);
  assert.equal(sig('booster_balance'), 2);

  // Section 5.5 advantages are booster / forest lift at epsilon 10, natural balance
  for (const [a, adv] of Object.entries(r.mechanism_comparison.advantage_eps10_natural)) {
    const row = r.lift_eps10.rows[a];
    assert.equal(+(row.booster_natural / row.forest_natural).toFixed(1), adv, a);
  }
  const ci = r.mechanism_comparison.bootstrap_ci95;
  assert.ok(ci[0] <= r.mechanism_comparison.median_lift_advantage && r.mechanism_comparison.median_lift_advantage <= ci[1]);

  // Section 5.9: no attacker above 53.6% accuracy; highest private audited epsilon 0.014
  assert.ok(Math.max(...r.audit.rows.map((a) => a.guess_accuracy)) <= 0.536);
  assert.equal(Math.max(...r.audit.rows.filter((a) => a.mechanism !== 'non_private_forest').map((a) => a.audited_epsilon)), 0.014);

  // Section 5.10: random-split blind baselines near chance, temporal ones near 1
  const ms = Object.values(r.membership.rows);
  assert.ok(ms.filter((m) => m.status === 'interpretable').every((m) => m.blind >= 0.49 && m.blind <= 0.52));
  assert.ok(ms.filter((m) => m.status === 'invalid').every((m) => m.blind > 0.9));
  assert.equal(Math.max(...ms.filter((m) => m.status === 'interpretable').map((m) => m.private_max_abs)), 0.049);

  // Table 8: the 70% full-range cut is the 0.684 / 27.227 split used in Section 5.7
  const cut70 = r.split_effect.temporal_cuts.find((c) => c.train_share_pct === 70);
  assert.equal(cut70.train_fraud_full, r.split_effect.bccc_temporal_train_fraud_pct);
  assert.equal(cut70.test_fraud_full, r.split_effect.bccc_temporal_test_fraud_pct);
  assert.equal(+(cut70.test_fraud_full / 100).toFixed(5), chance.bccc_temporal);
});

test('the forest overlap inconsistency is real and recorded', () => {
  const above = Object.values(r.explanation_overlap.rows).filter((x) => x.forest_split > x.chance).length;
  assert.equal(above, 4);
  assert.ok(r.inconsistencies.some((i) => i.where.includes('Table 15')));
});

test('LINDDUN threats and controls are complete and traced', () => {
  const L = r.linddun;
  assert.equal(L.threats.length, 7);
  assert.equal(L.controls.length, 10);
  assert.equal(L.elements.length, 7);
  const ids = new Set(L.threats.map((t) => t.id));
  const els = new Set(L.elements.map((e) => e.id));
  for (const c of L.controls) for (const t of c.threats) assert.ok(ids.has(t), `${c.id} -> ${t}`);
  for (const t of L.threats) for (const e of t.elements) assert.ok(els.has(e), `${t.id} -> ${e}`);
  for (const t of L.threats) assert.ok(L.controls.some((c) => c.threats.includes(t.id)), `${t.id} has a control`);
  assert.deepEqual(L.controls.filter((c) => c.residual === 'High').map((c) => c.id), ['C4', 'C9', 'C10']);
});

test('figure reads cover every arm and agree with Table 11 and Section 5.2', () => {
  const F = r.figure_reads, f7 = F.fig7_budget_natural, f8 = F.fig8_balance_eps10;
  assert.deepEqual(f7.epsilons, r.grid.epsilons);
  assert.deepEqual([...f8.balances].sort(), [...r.grid.balances].sort());
  const nat = f8.balances.indexOf('natural'), par = f8.balances.indexOf('50%'), e10 = f7.epsilons.indexOf(10);
  // Table 11 is rounded to two decimals, so allow half a unit in the last place on top of the read precision
  const near = (read, table, pm, msg) => assert.ok(Math.abs(read - table) <= pm + 0.005, `${msg}: read ${read}, table ${table}`);
  for (const a of arms) {
    const t = r.lift_eps10.rows[a], g7 = f7.rows[a], g8 = f8.rows[a];
    assert.ok(g7.pm > 0 && g7.pm < 0.05 && g8.pm > 0 && g8.pm < 0.05, a);
    for (const m of ['booster', 'forest']) {
      assert.equal(g7[m].length, f7.epsilons.length);
      assert.equal(g8[m].length, f8.balances.length);
      for (const v of [...g7[m], ...g8[m]]) assert.ok(v > 0.9 && v <= 1 / chance[a], `${a} ${m} ${v}`);
      near(g7[m][e10], t[m + '_natural'], g7.pm, `${a} ${m} Figure 7 at epsilon 10`);
      near(g8[m][nat], t[m + '_natural'], g8.pm, `${a} ${m} Figure 8 natural`);
      near(g8[m][par], t[m + '_parity'], g8.pm, `${a} ${m} Figure 8 parity`);
    }
  }
  // Section 5.2: the stated change from epsilon 0.5 to 10 matches the read curve within two pixels
  for (const m of ['booster', 'forest']) for (const [a, d] of Object.entries(r.budget_change_natural[m])) {
    const c = f7.rows[a][m];
    assert.ok(Math.abs((c[e10] - c[0]) - d) <= 2 * f7.rows[a].pm + 0.005, `${a} ${m} change ${c[e10] - c[0]} against ${d}`);
  }
});

test('the deployment check passes three questions and fails the fourth', () => {
  const q = r.deployment_check.questions;
  assert.equal(q.length, 4);
  assert.deepEqual(q.map((x) => x.outcome), ['Pass', 'Pass', 'Pass', 'Fail']);
  for (const x of q) assert.ok(x.component && x.question.endsWith('?') && x.evidence);
});

test('the 2026 update has 3 to 5 sourced items', () => {
  const u = r.update_2026;
  assert.ok(u.length >= 3 && u.length <= 5);
  for (const i of u) {
    assert.match(i.url, /^https:\/\//);
    assert.match(i.accessed, /^2026-\d\d-\d\d$/);
    assert.ok(i.fact && i.meaning);
  }
});

test('summary.json and the page match the data', () => {
  assert.deepEqual(JSON.parse(read('results/summary.json')), summarise(r));
  const html = read('docs/index.html');
  assert.equal(embed(html, r), html, 'docs/index.html is stale: run node scripts/build.mjs');
  assert.ok(Buffer.byteLength(html) < 350 * 1024);
  const fonts = readdirSync(new URL('docs/fonts/', root)).filter((f) => f.endsWith('.woff2'))
    .reduce((n, f) => n + statSync(new URL('docs/fonts/' + f, root)).size, 0);
  assert.ok(Buffer.byteLength(html) + fonts < 450 * 1024, 'page and fonts stay under 450 KB');
  assert.doesNotMatch(html, /https?:\/\/(cdn|unpkg|fonts\.googleapis)/i, 'no CDNs');
  // the opening numbers are static text, so they must match the tables
  const m = r.mechanism_comparison, cost = Object.values(r.privacy_cost_pct_eps10.rows);
  const span = (k) => `${Math.min(...cost.map((c) => c[k])).toFixed(1)} to ${Math.max(...cost.map((c) => c[k])).toFixed(1)}%`;
  for (const s of [`<dt>${m.booster_higher_pct}%</dt>`, `of ${m.matched_pairs} matched cells`, `<dt>${span('booster_natural')}</dt>`, `against ${span('forest_natural')}`, `<dt>${r.grid.stated_total.toLocaleString('en-GB')}</dt>`, `<dt>${r.budget_change_natural.forest.bccc_random}</dt>`]) assert.ok(html.includes(s), s);
  assert.doesNotMatch(html, /<script[^>]+src="https?:|<link[^>]+rel="(?:stylesheet|preload|modulepreload)"[^>]*href="https?:/i, 'no external scripts or stylesheets');  // canonical and preview links are fine
});

test('no private identifiers or excluded framing in the published files', () => {
  // Stored as hashes so the identifiers themselves never appear in the repository.
  // The dissertation label (degree, institution) is shown by choice; the other identifiers stay banned.
  const banned = new Set(['a5724af3c3b1895e', 'fae13bde9adde37c']);
  const h = (w) => createHash('sha256').update(w).digest('hex').slice(0, 16);
  for (const p of ['data/results.json', 'results/summary.json', 'docs/index.html', 'README.md', 'LICENSE']) {
    const text = read(p);
    const hits = (text.toLowerCase().match(/[a-z0-9]+/g) || []).filter((w) => banned.has(h(w)));
    assert.deepEqual(hits, [], p);
    assert.doesNotMatch(text, /@[\w.-]+\.ac\.uk/i, p);
  }
});

// ---------------------------------------------------------------- re-run
import { rerunChecks, embedRerun } from '../scripts/build.mjs';

const x = JSON.parse(read('results/rerun/summary.json'));
const gridCsv = read('results/rerun/grid.csv').trim().split('\n');

test('the re-run grid has the same 216 configurations per arm as the dissertation', () => {
  const head = gridCsv[0].split(',');
  const rows = gridCsv.slice(1).map((l) => Object.fromEntries(l.split(',').map((v, i) => [head[i], v])));
  assert.equal(rows.length, r.grid.stated_per_arm);
  assert.equal(x.configurations, r.grid.stated_per_arm);
  const priv = rows.filter((row) => row.mechanism === 'booster' || row.mechanism === 'forest');
  assert.equal(priv.length, r.grid.private_mechanisms * r.grid.epsilons.length * r.grid.balances.length * r.grid.seeds);
  assert.equal(x.grid.matched.pairs, r.grid.epsilons.length * r.grid.balances.length * r.grid.seeds);
  for (const row of rows) {
    const lift = Number(row.lift), pr = Number(row.pr_auc);
    assert.ok(pr > 0 && pr <= 1, 'PR-AUC in range');
    assert.ok(Math.abs(lift - pr / x.grid.chance_pr_auc) < 0.01, 'lift is PR-AUC over chance');
  }
});

test('the re-run uses the dissertation dataset, by count and hash', () => {
  const prep = JSON.parse(read('results/rerun/preparation.json'));
  const d = Object.fromEntries(r.datasets.map((v) => [v.id, v]));
  assert.equal(prep.rows, d.farrugia.rows);
  assert.equal(prep.fraud, d.farrugia.fraud);
  assert.equal(x.dataset.sha256, 'e596d409269b7feb3b386331396e2ee7e5f0353365746a8d047cefe4085b1b52');
  // 38 kept features give the dissertation's chance overlap of 15 x 15 / 38 = 5.92
  assert.equal(+(15 * 15 / prep.kept_columns).toFixed(2), r.explanation_overlap.rows.farrugia_random.chance);
});

test('the page shows the current re-run comparison', () => {
  const html = read('docs/index.html');
  assert.equal(embedRerun(html, r, x), html, 'docs/index.html re-run block is stale: run node scripts/build.mjs');
  const checks = rerunChecks(r, x);
  assert.ok(html.includes(`id="rr-agree">${checks.filter((c) => c.agrees).length} of ${checks.length}<`));
  // the opening re-run numbers are static text
  const g = x.grid;
  assert.ok(html.includes(`${g.lift_by_balance_eps10.booster.natural.mean.toFixed(2)} <span class="vs">vs ${r.lift_eps10.rows.farrugia_random.booster_natural.toFixed(2)}`));
  assert.ok(html.includes(`${g.privacy_cost_pct_eps10.booster_natural.toFixed(1)}% <span class="vs">vs ${r.privacy_cost_pct_eps10.rows.farrugia_random.booster_natural.toFixed(1)}%`));
});

test('the lab data matches the prepared dataset', () => {
  const lab = JSON.parse(read('docs/lab/farrugia.json'));
  const prep = JSON.parse(read('results/rerun/preparation.json'));
  assert.equal(lab.rows, prep.rows);
  assert.equal(lab.features.length, prep.kept_columns);
  const y = Buffer.from(lab.y, 'base64');
  assert.equal(y.length, lab.rows);
  assert.equal(y.reduce((a, v) => a + v, 0), prep.fraud);
  assert.equal(Buffer.from(lab.X, 'base64').length, lab.rows * lab.features.length);
});
