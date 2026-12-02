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

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const r = JSON.parse(read('data/results.json'));
  writeFileSync(root + 'results/summary.json', JSON.stringify(summarise(r), null, 2) + '\n');
  writeFileSync(root + 'docs/index.html', embed(read('docs/index.html'), r));
  console.log('wrote results/summary.json and docs/index.html');
}
