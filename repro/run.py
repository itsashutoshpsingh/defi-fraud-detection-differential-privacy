"""Run the 216-configuration grid, the audit and the explanation check on the
Farrugia arm, and write results/rerun/.

    python repro/run.py --data path/to/Complete_large.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import kruskal, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

sys.path.insert(0, os.path.dirname(__file__))
import pipeline as P  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "rerun")


def fit_cell(mech, eps, Xtr, ytr, seed):
    if mech == "booster":
        return P.DPBooster(eps, seed=seed).fit(Xtr, ytr)
    if mech == "forest":
        return P.dp_forest(eps, Xtr, seed).fit(Xtr, ytr)
    if mech == "booster_np":
        return P.DPBooster(None, seed=seed).fit(Xtr, ytr)
    if mech == "forest_np":
        return RandomForestClassifier(100, random_state=seed, n_jobs=-1).fit(Xtr, ytr)
    raise ValueError(mech)


def grid(prep):
    rows = []
    for seed, bal in product(P.SEEDS, P.BALANCES):
        rng = np.random.default_rng(1000 + seed)
        Xb, yb = P.rebalance(prep.X_train, prep.y_train, bal, rng)
        cells = [(m, e) for m in ("booster", "forest") for e in P.EPSILONS]
        cells += [("booster_np", None), ("forest_np", None)]
        for mech, eps in cells:
            t = time.time()
            model = fit_cell(mech, eps, Xb, yb, seed)
            s = P.scores(model, prep.X_test)
            rows.append({
                "mechanism": mech, "epsilon": eps, "balance": bal, "seed": seed,
                "train_rows": int(len(yb)), "train_fraud_pct": round(100 * yb.mean(), 3),
                "pr_auc": round(float(P.average_precision_score(prep.y_test, s)), 5),
                "lift": round(float(P.lift(prep.y_test, s)), 4),
                "seconds": round(time.time() - t, 2),
            })
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def analyse(df, prep):
    priv = df[df.mechanism.isin(["booster", "forest"])].copy()
    priv["bal"] = priv.balance.astype(str)
    out = {}
    # Matched comparison: same balance, epsilon and seed.
    piv = priv.pivot_table(index=["bal", "epsilon", "seed"], columns="mechanism", values="lift")
    diff = piv.booster - piv.forest
    rng = np.random.default_rng(7)
    boots = [np.median(rng.choice(diff.values, diff.size)) for _ in range(5000)]
    out["matched"] = {
        "pairs": int(diff.size), "booster_higher": int((diff > 0).sum()),
        "booster_higher_pct": round(100 * float((diff > 0).mean()), 1),
        "median_advantage": round(float(diff.median()), 3),
        "bootstrap_ci95": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
        "wilcoxon_p": float(wilcoxon(piv.booster, piv.forest).pvalue),
    }
    # Which dial binds: variance ratio and Kruskal-Wallis with epsilon-squared.
    kw = {}
    for mech in ("booster", "forest"):
        d = priv[priv.mechanism == mech]
        cell = d.groupby(["bal", "epsilon"]).lift.mean().unstack()
        var_bal = float(cell.mean(axis=1).var())
        var_eps = float(cell.mean(axis=0).var())
        res = {"variance_ratio_balance_to_budget": round(var_bal / var_eps, 2) if var_eps > 0 else None}
        for dial, col in (("budget", "epsilon"), ("balance", "bal")):
            groups = [g.lift.values for _, g in d.groupby(col)]
            H, p = kruskal(*groups)
            n, k = len(d), len(groups)
            res[dial] = {"H": round(float(H), 3), "p": float(p),
                         "epsilon_sq": round(float((H - k + 1) / (n - k)), 3)}
        kw[mech] = res
    out["dials"] = kw
    # Lift tables: by epsilon at natural balance, by balance at epsilon 10, with seed spread.
    def table(sub, key):
        g = sub.groupby(["mechanism", key]).lift.agg(["mean", "min", "max"]).round(3)
        return {m: {str(k): v for k, v in grp.droplevel(0).to_dict("index").items()}
                for m, grp in g.groupby(level=0)}
    out["lift_by_epsilon_natural"] = table(priv[priv.bal == "natural"], "epsilon")
    out["lift_by_balance_eps10"] = table(priv[priv.epsilon == 10], "bal")
    ctrl = df[df.mechanism.str.endswith("_np")].copy()
    ctrl["bal"] = ctrl.balance.astype(str)
    out["controls"] = table(ctrl, "bal")
    # Privacy cost at epsilon 10.
    cost = {}
    for mech in ("booster", "forest"):
        for bal in ("natural", "0.5"):
            p = priv[(priv.mechanism == mech) & (priv.epsilon == 10) & (priv.bal == bal)].lift.mean()
            c = ctrl[(ctrl.mechanism == mech + "_np") & (ctrl.bal == bal)].lift.mean()
            cost[f"{mech}_{'natural' if bal == 'natural' else 'parity'}"] = round(100 * (1 - p / c), 1)
    out["privacy_cost_pct_eps10"] = cost
    out["chance_pr_auc"] = prep.log["chance_pr_auc"]
    return out


def explanations(prep, seeds=P.SEEDS):
    """Top-15 feature overlap with the non-private model of the same mechanism, at epsilon 10."""
    d, k = len(prep.features), 15
    res = {}
    for mech in ("booster", "forest"):
        by_split, by_perm = [], []
        for seed in seeds:
            priv = fit_cell(mech, 10, prep.X_train, prep.y_train, seed)
            base = fit_cell(mech + "_np", None, prep.X_train, prep.y_train, seed)
            def split_rank(m):
                if isinstance(m, P.DPBooster):
                    c = m.split_counts(d)
                else:
                    c = np.zeros(d)
                    for est in m.estimators_:
                        f = est.tree_.feature
                        np.add.at(c, f[f >= 0], 1)
                return set(np.argsort(-c + 1e-9 * np.arange(d))[:k])
            def perm_rank(m):
                scorer = lambda est, X, y: P.average_precision_score(y, P.scores(est, X))
                pi = permutation_importance(m, prep.X_test, prep.y_test, scoring=scorer,
                                            n_repeats=3, random_state=seed)
                return set(np.argsort(-pi.importances_mean)[:k])
            by_split.append(len(split_rank(priv) & split_rank(base)))
            by_perm.append(len(perm_rank(priv) & perm_rank(base)))
        res[mech] = {"by_split_frequency": round(float(np.mean(by_split)), 2),
                     "by_permutation": round(float(np.mean(by_perm)), 2),
                     "chance": round(k * k / d, 2)}
    return res


def audit(prep, m=1000, guesses=100):
    """One-run audit: m training rows are canaries, each kept with probability 1/2.
    Guess the 'guesses' highest-scoring canaries in and the 'guesses' lowest out."""
    rows = []
    for mech, eps in [("forest", 0.5), ("forest", 1), ("forest", 10), ("booster", 0.5),
                      ("booster", 1), ("booster", 10), ("forest_np", None), ("booster_np", None)]:
        correct = total = 0
        for seed in P.SEEDS:
            rng = np.random.default_rng(500 + seed)
            canary = rng.choice(len(prep.y_train), m, replace=False)
            keep = rng.random(m) < 0.5
            mask = np.ones(len(prep.y_train), bool)
            mask[canary[~keep]] = False
            model = fit_cell(mech, eps, prep.X_train[mask], prep.y_train[mask], seed)
            s = P.scores(model, prep.X_train[canary])
            yc = prep.y_train[canary]
            conf = np.where(yc == 1, s, -s)  # members should look like their own label
            order = np.argsort(conf)
            guess_in, guess_out = order[-guesses:], order[:guesses]
            correct += int(keep[guess_in].sum() + (~keep[guess_out]).sum())
            total += 2 * guesses
        rows.append({"mechanism": mech, "epsilon": eps, "correct": correct, "guesses": total,
                     "guess_accuracy": round(correct / total, 4),
                     "audited_epsilon_lower_bound": P.one_run_audit_bound(correct, total)})
        print(rows[-1], flush=True)
    return rows


def membership(prep):
    out = {}
    for mech, eps in [("forest_np", None), ("booster_np", None), ("forest", 10), ("booster", 10)]:
        model = fit_cell(mech, eps, prep.X_train, prep.y_train, 0)
        out[f"{mech}{'' if eps is None else '_eps10'}"] = P.signed_advantage(
            P.scores(model, prep.X_train), prep.y_train, P.scores(model, prep.X_test), prep.y_test)
    out["blind_baseline_auc"] = P.blind_baseline(prep.X_train, prep.X_test)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--only", choices=["grid", "extras", "all"], default="all")
    a = ap.parse_args()
    digest = P.sha256(a.data)
    if digest != P.DATA_SHA256:
        sys.exit(f"unexpected dataset hash {digest}")
    os.makedirs(OUT, exist_ok=True)
    prep = P.prepare(a.data, seed=0)
    src = pd.read_csv(a.data)
    prep.log["duplicate_addresses_in_source"] = int(src["Address"].duplicated().sum())
    json.dump(prep.log, open(os.path.join(OUT, "preparation.json"), "w"), indent=2)
    print(json.dumps(prep.log, indent=2))
    summary_path = os.path.join(OUT, "summary.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    if a.only in ("grid", "all"):
        df = grid(prep)
        df.to_csv(os.path.join(OUT, "grid.csv"), index=False)
        summary["grid"] = analyse(df, prep)
        summary["configurations"] = int(len(df))
    if a.only in ("extras", "all"):
        summary["explanation_overlap"] = explanations(prep)
        summary["audit"] = audit(prep)
        summary["membership"] = membership(prep)
    summary["dataset"] = {"file": "Account_Stats/Complete_large.csv", "sha256": digest,
                          "source": "https://github.com/sfarrugia15/Ethereum_Fraud_Detection",
                          "commit": "7c71cb8d103e94e8d441463803b96a4b80de0f96"}
    json.dump(summary, open(summary_path, "w"), indent=2)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
