// Runs the lab off the main thread so the page stays responsive.
import { decode, run } from './lab-core.mjs';

let D = null;
const ready = fetch(new URL('./farrugia.json', import.meta.url))
  .then((r) => { if (!r.ok) throw new Error('data ' + r.status); return r.json(); })
  .then((j) => { D = decode(j); postMessage({ type: 'ready', rows: D.n, train: D.nTrain, features: D.features }); })
  .catch((e) => postMessage({ type: 'error', message: String(e) }));

onmessage = async (ev) => {
  await ready;
  if (!D) return;
  const m = ev.data;
  if (m.type === 'run') {
    const out = run(D, m.params);
    const base = m.withBaseline ? run(D, { ...m.params, eps: null }) : null;
    postMessage({ type: 'result', id: m.id, out, base });
  } else if (m.type === 'sweep') {
    const rows = [];
    let k = 0;
    const total = m.eps.length * m.seeds.length;
    for (const eps of m.eps) {
      for (const seed of m.seeds) {
        const r = run(D, { mechanism: m.mechanism, eps, balance: m.balance, seed });
        rows.push({ eps, seed, lift: r.lift });
        postMessage({ type: 'progress', id: m.id, done: ++k, total });
      }
    }
    postMessage({ type: 'sweep', id: m.id, rows });
  }
};
