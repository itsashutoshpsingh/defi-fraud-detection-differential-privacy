// Builds results/summary.json from data/results.json and embeds the data in docs/index.html.
// Run: node scripts/build.mjs   (tests fail if either output is stale)
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const read = (p) => readFileSync(root + p, 'utf8');

export function summarise(r) {
  const cost = Object.values(r.privacy_cost_pct_eps10.rows);
  const range = (k) => [Math.min(...cost.map((c) => c[k])), Math.max(...cost.map((c) => c[k]))];
  const [bLo, bHi] = range('booster_natural').map((v) => v.toFixed(1));
  const [fLo, fHi] = range('forest_natural').map((v) => v.toFixed(1));
  const kw = Object.values(r.kruskal_wallis.rows);
  const sig = (k) => kw.filter((row) => row[k].p < 0.05).length;
  const m = r.mechanism_comparison;
  const priv = r.audit.rows.filter((a) => a.mechanism !== 'non_private_forest');
  const np = r.audit.rows.find((a) => a.mechanism === 'non_private_forest');
  const highs = r.linddun.controls.filter((c) => c.residual === 'High').length;
  const fmt = (n) => n.toLocaleString('en-GB');
  return {
    project: 'defi-fraud-detection-differential-privacy',
    headline: `Across ${fmt(r.grid.stated_total)} configurations on public Ethereum and Bitcoin fraud data, which setting decides whether a differentially private detector works depends on the mechanism: the private gradient booster beat the private random forest in ${m.booster_higher_pct}% of ${m.matched_pairs} matched cells, and at epsilon 10 it lost ${bLo}% to ${bHi}% of non-private performance where the forest lost ${fLo}% to ${fHi}%.`,
    metrics: [
      { label: 'Configurations reported', value: fmt(r.grid.stated_total) },
      { label: 'Booster wins matched cells', value: `${m.booster_higher_pct}% of ${m.matched_pairs}` },
      { label: 'Median lift advantage', value: `${m.median_lift_advantage} (95% CI ${m.bootstrap_ci95[0]} to ${m.bootstrap_ci95[1]})` },
      { label: 'Privacy cost at epsilon 10, booster', value: `${bLo}% to ${bHi}%` },
      { label: 'Privacy cost at epsilon 10, forest', value: `${fLo}% to ${fHi}%` },
      { label: 'Arms where budget matters, forest', value: `${sig('forest_budget')} of ${kw.length}` },
      { label: 'Arms where budget matters, booster', value: `${sig('booster_budget')} of ${kw.length}` },
      { label: 'Highest audited epsilon, private', value: `${Math.max(...priv.map((a) => a.audited_epsilon))} (non-private ${np.audited_epsilon})` },
      { label: 'LINDDUN controls, high residual risk', value: `${highs} of ${r.linddun.controls.length}` },
    ],
    charts: [],
  };
}

export function embed(html, json) {
  const re = /(<script type="application\/json" id="results">)[\s\S]*?(<\/script>)/;
  if (!re.test(html)) throw new Error('docs/index.html has no results script block');
  return html.replace(re, (_, a, b) => a + JSON.stringify(json).replace(/</g, '\\u003c') + b);
}


// ---------------------------------------------------------------- re-run
// Compares the December 2026 re-run of the Farrugia arm (results/rerun/summary.json,
// written by repro/run.py) with the dissertation's Farrugia rows.
const ARM = 'farrugia_random';
const yesNo = (sig) => (sig ? 'significant' : 'not significant');
const pfmt = (p) => (p < 0.001 ? p.toExponential(1).replace('e-', ' × 10^-') : p.toFixed(3));

export function rerunChecks(r, x) {
  const g = x.grid, lift = r.lift_eps10.rows[ARM], cost = r.privacy_cost_pct_eps10.rows[ARM];
  const kw = r.kruskal_wallis.rows[ARM], vr = r.variance_ratio.rows[ARM], ov = r.explanation_overlap.rows[ARM];
  const mem = r.membership.rows[ARM], np = r.audit.rows.find((a) => a.mechanism === 'non_private_forest');
  const priv = r.audit.rows.filter((a) => a.mechanism !== 'non_private_forest');
  const xa = x.audit.filter((a) => !a.mechanism.endsWith('_np'));
  const xnp = x.audit.find((a) => a.mechanism === 'forest_np');
  const xm = x.membership, f = (v, d = 2) => Number(v).toFixed(d);
  const L = (m, b) => (b === 'natural' ? g.lift_by_balance_eps10[m].natural.mean : g.lift_by_balance_eps10[m]['0.5'].mean);
  // A lift agrees when the reported value sits inside the re-run's seed spread, give or take 0.15.
  const cell = (m, b) => g.lift_by_balance_eps10[m][b === 'natural' ? 'natural' : '0.5'];
  const near = (v, m, b) => v >= cell(m, b).min - 0.15 && v <= cell(m, b).max + 0.15;
  const rows = [
    ['Booster lift, ε 10, natural', f(lift.booster_natural), f(L('booster', 'natural')), near(lift.booster_natural, 'booster', 'natural')],
    ['Booster lift, ε 10, parity', f(lift.booster_parity), f(L('booster', 'parity')), near(lift.booster_parity, 'booster', 'parity')],
    ['Forest lift, ε 10, natural', f(lift.forest_natural), `${f(L('forest', 'natural'))} (seeds ${f(g.lift_by_balance_eps10.forest.natural.min)} to ${f(g.lift_by_balance_eps10.forest.natural.max)})`, near(lift.forest_natural, 'forest', 'natural')],
    ['Forest lift, ε 10, parity', f(lift.forest_parity), f(L('forest', 'parity')), near(lift.forest_parity, 'forest', 'parity')],
    ['Booster privacy cost, ε 10, natural', `${f(cost.booster_natural, 1)}%`, `${f(g.privacy_cost_pct_eps10.booster_natural, 1)}%`, g.privacy_cost_pct_eps10.booster_natural < 25],
    ['Booster privacy cost, ε 10, parity', `${f(cost.booster_parity, 1)}%`, `${f(g.privacy_cost_pct_eps10.booster_parity, 1)}%`, g.privacy_cost_pct_eps10.booster_parity < 25],
    ['Forest privacy cost, ε 10, natural', `${f(cost.forest_natural, 1)}%`, `${f(g.privacy_cost_pct_eps10.forest_natural, 1)}%`, g.privacy_cost_pct_eps10.forest_natural > 50],
    ['Forest privacy cost, ε 10, parity', `${f(cost.forest_parity, 1)}%`, `${f(g.privacy_cost_pct_eps10.forest_parity, 1)}%`, g.privacy_cost_pct_eps10.forest_parity > 50],
    ['Budget, booster (Kruskal-Wallis)', `${yesNo(kw.booster_budget.p < 0.05)}, ε² ${f(kw.booster_budget.effect)}`, `${yesNo(g.dials.booster.budget.p < 0.05)}, ε² ${f(g.dials.booster.budget.epsilon_sq)}`, (kw.booster_budget.p < 0.05) === (g.dials.booster.budget.p < 0.05)],
    ['Budget, forest', `${yesNo(kw.forest_budget.p < 0.05)}, p ${pfmt(kw.forest_budget.p)}`, `${yesNo(g.dials.forest.budget.p < 0.05)}, p ${pfmt(g.dials.forest.budget.p)}`, (kw.forest_budget.p < 0.05) === (g.dials.forest.budget.p < 0.05)],
    ['Balance, forest', `${yesNo(kw.forest_balance.p < 0.05)}, ε² ${f(kw.forest_balance.effect)}`, `${yesNo(g.dials.forest.balance.p < 0.05)}, ε² ${f(g.dials.forest.balance.epsilon_sq)}`, (kw.forest_balance.p < 0.05) === (g.dials.forest.balance.p < 0.05)],
    ['Balance, booster', `${yesNo(kw.booster_balance.p < 0.05)}, p ${pfmt(kw.booster_balance.p)}`, `${yesNo(g.dials.booster.balance.p < 0.05)}, p ${pfmt(g.dials.booster.balance.p)}`, (kw.booster_balance.p < 0.05) === (g.dials.booster.balance.p < 0.05)],
    ['Variance ratio, balance to budget', `forest ${vr.forest.toLocaleString('en-GB')}:1, booster ${vr.booster}:1`, `forest ${Math.round(g.dials.forest.variance_ratio_balance_to_budget).toLocaleString('en-GB')}:1, booster ${g.dials.booster.variance_ratio_balance_to_budget}:1`, (vr.forest > 1) === (g.dials.forest.variance_ratio_balance_to_budget > 1) && (vr.booster > 1) === (g.dials.booster.variance_ratio_balance_to_budget > 1)],
    ['Booster wins matched cells', `${r.mechanism_comparison.booster_higher_pct}% of ${r.mechanism_comparison.matched_pairs} (all arms pooled)`, `${g.matched.booster_higher_pct}% of ${g.matched.pairs} (this arm)`, g.matched.booster_higher_pct > 50],
    ['Top-15 features shared with non-private, booster (split / permutation)', `${f(ov.booster_split)} / ${f(ov.booster_perm)}, chance ${f(ov.chance)}`, `${f(x.explanation_overlap.booster.by_split_frequency)} / ${f(x.explanation_overlap.booster.by_permutation)}, chance ${f(x.explanation_overlap.booster.chance)}`, x.explanation_overlap.booster.by_split_frequency > x.explanation_overlap.booster.chance],
    ['Highest audited ε, any private model; non-private forest', `${Math.max(...priv.map((a) => a.audited_epsilon))}; ${np.audited_epsilon} (pooled)`, `${f(Math.max(...xa.map((a) => a.audited_epsilon_lower_bound)), 3)}; ${f(xnp.audited_epsilon_lower_bound, 3)}`, Math.max(...xa.map((a) => a.audited_epsilon_lower_bound)) < 0.1 && xnp.audited_epsilon_lower_bound > 0.1],
    ['Membership: blind baseline; non-private forest fraud / legit', `${mem.blind}; ${f(mem.np_fraud, 3)} / ${f(mem.np_legit, 3)}`, `${xm.blind_baseline_auc}; ${f(xm.forest_np.fraud, 3)} / ${f(xm.forest_np.legit, 3)}`, Math.abs(xm.blind_baseline_auc - 0.5) < 0.05 && xm.forest_np.fraud > 0 && xm.forest_np.legit > 0],
  ];
  return rows.map(([check, reported, rerun, agrees]) => ({ check, reported, rerun, agrees: !!agrees }));
}

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const sup = (s) => esc(s).replace(/10\^(-?\d+)/g, '10<sup>$1</sup>').replace(/-(\d)/g, '−$1');

export function rerunTable(checks) {
  const body = checks.map((c) => `<tr><th scope="row">${esc(c.check)}</th><td data-l="Dissertation">${sup(c.reported)}</td><td data-l="Re-run">${sup(c.rerun)}</td><td data-l="Verdict"><span class="tag ${c.agrees ? 't-mid' : 't-amb'}">${c.agrees ? 'Agrees' : 'Differs'}</span></td></tr>`).join('');
  return `<tbody>${body}</tbody>`;
}

export function rerunPayload(r, x) {
  const f7 = r.figure_reads.fig7_budget_natural.rows[ARM], f8 = r.figure_reads.fig8_balance_eps10.rows[ARM];
  // Figure 8 order is natural, 2, 5, 10, 20, 50%; the chart order is natural, 20, 10, 5, 2, parity.
  const re8 = (a) => [a[0], a[4], a[3], a[2], a[1], a[5]];
  return {
    grid: { lift_by_epsilon_natural: x.grid.lift_by_epsilon_natural, lift_by_balance_eps10: x.grid.lift_by_balance_eps10 },
    reported: { fig7: { booster: f7.booster, forest: f7.forest }, fig8: { booster: re8(f8.booster), forest: re8(f8.forest) } },
  };
}

export function embedRerun(html, r, x) {
  const checks = rerunChecks(r, x);
  const agree = checks.filter((c) => c.agrees).length;
  let out = html.replace(/<!--rerun-table-->[\s\S]*?<!--\/rerun-table-->/, `<!--rerun-table-->${rerunTable(checks)}<!--/rerun-table-->`);
  out = out.replace(/(<p class="v num" id="rr-agree">)[^<]*(<\/p>)/, `$1${agree} of ${checks.length}$2`);
  const re = /(<script type="application\/json" id="rerun-data">)[\s\S]*?(<\/script>)/;
  if (!re.test(out)) throw new Error('docs/index.html has no rerun script block');
  return out.replace(re, (_, a, b) => a + JSON.stringify(rerunPayload(r, x)).replace(/</g, '\\u003c') + b);
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const r = JSON.parse(read('data/results.json'));
  writeFileSync(root + 'results/summary.json', JSON.stringify(summarise(r), null, 2) + '\n');
  const x = JSON.parse(read('results/rerun/summary.json'));
  writeFileSync(root + 'docs/index.html', embedRerun(embed(read('docs/index.html'), r), r, x));
  console.log('wrote results/summary.json and docs/index.html');
}
