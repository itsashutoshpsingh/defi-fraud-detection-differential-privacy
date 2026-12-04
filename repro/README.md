# Re-run of the Farrugia arm

A from-scratch re-run of one of the dissertation's six dataset arms, written from its method chapter in December 2026. It uses new code, not the original experiment pipeline, so it tests the method rather than the implementation.

| File | What it does |
|---|---|
| `get_data.sh` | Clones the original authors' repository at commit `7c71cb8` and checks the SHA-256 of `Account_Stats/Complete_large.csv` (9,841 accounts, 2,179 illicit). |
| `pipeline.py` | Screening (identifiers, text, constant columns, two label-proxy signatures), training-only imputation, signed log1p, rebalancing by discarding rows, the private booster, the private forest, lift, the membership advantage, the blind baseline and the one-run audit bound. |
| `run.py` | The 216-configuration grid (2 mechanisms × 5 budgets × 6 balances × 3 seeds, plus 2 non-private controls × 6 balances × 3 seeds), the Kruskal-Wallis and variance-ratio tests, the matched comparison with a 5,000-resample bootstrap, the top-15 explanation overlap, the audit and the membership check. Writes `results/rerun/`. |
| `export_lab.py` | Writes `docs/lab/farrugia.json`, the binned data the in-browser lab trains on. |

```
python -m venv .venv && . .venv/bin/activate
pip install -r repro/requirements.txt          # Python 3.13
f=$(sh repro/get_data.sh | tail -1)
python repro/run.py --data "$f"                # about 10 minutes on 4 cores
python repro/export_lab.py --data "$f"
node scripts/build.mjs && node --test
```

## The learners

- **Private random forest:** diffprivlib 0.6.6 `RandomForestClassifier` (Fletcher and Islam): 10 trees on disjoint slices, random features and thresholds, depth 5, leaf labels by Permute-and-Flip. Bounds come from the training data, as in the dissertation. The non-private control is scikit-learn's random forest with 100 trees.
- **Private gradient booster** (`DPBooster`), after Grislain and Gonzalvez (2021): 20 trees of depth 4, learning rate 0.3, λ 1, squared loss with gradients clipped to [−1, 1]. Split candidates come from a Laplace-noised equal-width count histogram per feature (10% of ε, split across features); each split is chosen by the exponential mechanism on gain with sensitivity 3g*²; leaves are (Σg + Lap(2g*/ε)) / (n + λ), clipped to ±g*. The rest of ε is divided evenly over trees, and within a tree half goes to the split levels and half to the leaves (nodes of one level and the leaves are disjoint, so they compose in parallel). The non-private control is the same booster with no noise and greedy splits.

## Choices the dissertation does not pin down

- A stratified 70/30 split with seed 0: chance PR-AUC 0.22147, against 0.22350 in the dissertation.
- The audit uses 1,000 training rows as canaries, each kept with probability 1/2, with 100 guesses in and 100 out per seed, and Theorem 3 of Steinke, Nasr and Jagielski (2023) at δ = 0 and 95% confidence.
- Membership advantage is 2 × AUC − 1 within each class, where a member should score like its own label.
- Explanation overlap is measured at ε 10 and the natural balance, averaged over three seeds.

## What it found

16 of 17 checks agree with the dissertation; see `results/rerun/summary.json` and the live page's re-run section. The one that differs is whether class balance is significant for the booster, and the likely reason is in the dissertation's Figure 8: its readings below the natural fraud rate are identical to the natural rate, as if those balances left the training set unchanged.
