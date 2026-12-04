import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { decode, run, rng, averagePrecision } from '../docs/lab/lab-core.mjs';

const D = decode(JSON.parse(readFileSync(new URL('../docs/lab/farrugia.json', import.meta.url), 'utf8')));

test('average precision matches a hand-worked case', () => {
  // ranks: 1 (pos), 2 (neg), 3 (pos): AP = 0.5 * 1 + 0.5 * 2/3
  assert.ok(Math.abs(averagePrecision([1, 0, 1], [0.9, 0.5, 0.1]).ap - (0.5 + 1 / 3)) < 1e-12);
});

test('the random generator is seeded and repeatable', () => {
  const a = rng(7), b = rng(7);
  for (let i = 0; i < 5; i++) assert.equal(a.next(), b.next());
});

test('the lab reproduces the shape of the re-run', () => {
  const x = JSON.parse(readFileSync(new URL('../results/rerun/summary.json', import.meta.url), 'utf8'));
  const boost = run(D, { mechanism: 'booster', eps: 10, balance: 'natural', seed: 0 });
  const forest = run(D, { mechanism: 'forest', eps: 10, balance: 'natural', seed: 0 });
  const forestParity = run(D, { mechanism: 'forest', eps: 10, balance: 0.5, seed: 0 });
  assert.ok(Math.abs(boost.lift - x.grid.lift_by_epsilon_natural.booster['10.0'].mean) < 0.3, `booster ${boost.lift}`);
  assert.ok(forest.lift < 1.7, `forest at the natural rate stays near chance: ${forest.lift}`);
  assert.ok(forestParity.lift > forest.lift, 'parity helps the forest');
  assert.ok(boost.lift > forestParity.lift, 'the booster wins');
  assert.equal(boost.trainRows, 6888);
});
