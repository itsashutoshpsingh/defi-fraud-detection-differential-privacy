"""Re-run of the dissertation's Farrugia arm: data preparation, the two private
learners, the 216-configuration grid, and the assurance measures.

Everything here is a fresh implementation written from the report's method
section (Sections 3.2 to 3.5). The original experiment code is not used.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

DATA_SHA256 = "e596d409269b7feb3b386331396e2ee7e5f0353365746a8d047cefe4085b1b52"
EPSILONS = [0.5, 1, 3, 5, 10]
BALANCES = ["natural", 0.50, 0.20, 0.10, 0.05, 0.02]  # fraud share of the training partition
SEEDS = [0, 1, 2]
LIFT_FLOOR = 1.30


# --------------------------------------------------------------------------- data

@dataclass
class Prepared:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    features: list[str]
    log: dict = field(default_factory=dict)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_farrugia(path: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    # The file carries one column name twice (ERC20 uniq sent addr); keep both, uniquely named.
    seen: dict[str, int] = {}
    cols = []
    for c in df.columns:
        seen[c] = seen.get(c, 0) + 1
        cols.append(c if seen[c] == 1 else f"{c} ({seen[c]})")
    df.columns = cols
    y = df.pop("FLAG").astype(int)
    return df, y


def screen(df: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Control C1 and C2: drop identifiers, text, row indices and label proxies."""
    log: dict = {"start_columns": int(df.shape[1])}
    ident = [c for c in df.columns if c.lower() in {"address", "index"}]
    log["dropped_identifier_or_row_index"] = {
        c: round(float(np.corrcoef(pd.factorize(df[c])[0], y)[0, 1]), 4) for c in ident
    }
    df = df.drop(columns=ident)
    text = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    log["dropped_text"] = text
    df = df.drop(columns=text)
    const = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    log["dropped_constant"] = const
    df = df.drop(columns=const)
    # Signature 1: constant within each class but different across classes.
    sig1 = [c for c in df.columns
            if df[c][y == 1].nunique() <= 1 and df[c][y == 0].nunique() <= 1]
    # Signature 2: |r| >= 0.98 with the label.
    r = df.apply(lambda s: s.fillna(s.median()).corr(y)).abs()
    sig2 = [c for c in df.columns if r[c] >= 0.98]
    log["proxy_signature_1"] = sig1
    log["proxy_signature_2"] = sig2
    log["max_abs_corr_with_label"] = {"column": str(r.idxmax()), "r": round(float(r.max()), 4)}
    df = df.drop(columns=sorted(set(sig1) | set(sig2)))
    log["kept_columns"] = int(df.shape[1])
    return df, log


def prepare(path: str, seed: int = 0, test_size: float = 0.30) -> Prepared:
    df, y = load_farrugia(path)
    df, log = screen(df, y)
    log["rows"] = int(len(y))
    log["fraud"] = int(y.sum())
    log["duplicate_addresses_in_source"] = None  # filled by caller that still sees Address
    Xtr, Xte, ytr, yte = train_test_split(df, y, test_size=test_size, stratify=y, random_state=seed)
    med = Xtr.median()
    Xtr, Xte = Xtr.fillna(med), Xte.fillna(med)  # imputation from the training partition only
    skew = Xtr.skew().abs()
    big = (Xtr.abs().max() > np.finfo(np.float32).max)
    heavy = [c for c in Xtr.columns if skew[c] > 10 or big[c]]
    for c in heavy:
        Xtr[c] = np.sign(Xtr[c]) * np.log1p(Xtr[c].abs())
        Xte[c] = np.sign(Xte[c]) * np.log1p(Xte[c].abs())
    log["signed_log1p_columns"] = len(heavy)
    log["largest_raw_value"] = float(df.abs().max().max())
    log["test_rows"] = int(len(yte))
    log["test_fraud"] = int(yte.sum())
    log["chance_pr_auc"] = round(float(yte.mean()), 5)
    return Prepared(Xtr.to_numpy(float), Xte.to_numpy(float), ytr.to_numpy(int),
                    yte.to_numpy(int), list(df.columns), log)


def rebalance(X: np.ndarray, y: np.ndarray, target, rng: np.random.Generator):
    """Control C6: reach the target fraud share by discarding rows, never by synthesis."""
    if target == "natural":
        return X, y
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    share = len(pos) / len(y)
    if target >= share:  # too few fraud rows: drop legitimate rows
        n_neg = int(round(len(pos) * (1 - target) / target))
        neg = rng.choice(neg, n_neg, replace=False)
    else:  # too many fraud rows: drop fraud rows
        n_pos = int(round(len(neg) * target / (1 - target)))
        pos = rng.choice(pos, n_pos, replace=False)
    idx = rng.permutation(np.concatenate([pos, neg]))
    return X[idx], y[idx]


# --------------------------------------------------------------------- learners

class DPBooster:
    """Differentially private gradient boosting after Grislain and Gonzalvez (2021).

    * Split candidates: a Laplace-noised equal-width count histogram per feature
      between bounds taken from the training data (as in the report, the bounds
      themselves are not charged to the budget), turned into quantile cut points.
    * Split choice: exponential mechanism on the gain with sensitivity 3 g*^2.
    * Leaf values: (sum g + Lap(2 g*/eps)) / (n + lambda), clipped to +-g*.
    * Squared loss on labels in {0, 1}; gradients are clipped to [-g*, g*].
    * Budget: 10% to the candidate sketch, the rest split evenly over trees; in
      each tree half goes to splits (one share per level, nodes of a level are
      disjoint) and half to leaves (disjoint, so parallel composition).
    """

    def __init__(self, epsilon: float | None, n_trees=20, depth=4, lr=0.3, lam=1.0,
                 g_star=1.0, bins=32, n_candidates=16, sketch_share=0.10, seed=0):
        self.epsilon, self.n_trees, self.depth, self.lr = epsilon, n_trees, depth, lr
        self.lam, self.g, self.bins, self.k = lam, g_star, bins, n_candidates
        self.sketch_share, self.rng = sketch_share, np.random.default_rng(seed)

    # -- helpers
    def _lap(self, scale, size=None):
        return self.rng.laplace(0.0, scale, size) if self.epsilon is not None else 0.0

    def _candidates(self, X):
        lo, hi = X.min(0), X.max(0)
        eps_feat = None
        if self.epsilon is not None:
            eps_feat = self.sketch_share * self.epsilon / X.shape[1]
        cands = []
        for j in range(X.shape[1]):
            if hi[j] <= lo[j]:
                cands.append(np.array([lo[j]]))
                continue
            edges = np.linspace(lo[j], hi[j], self.bins + 1)
            counts, _ = np.histogram(X[:, j], edges)
            counts = counts.astype(float)
            if eps_feat is not None:
                counts = np.clip(counts + self.rng.laplace(0, 1 / eps_feat, counts.size), 0, None)
            cdf = np.cumsum(counts)
            if cdf[-1] <= 0:
                cands.append(edges[1:-1])
                continue
            qs = np.linspace(0, cdf[-1], self.k + 2)[1:-1]
            pos = np.searchsorted(cdf, qs)
            cands.append(np.unique(edges[1:][np.clip(pos, 0, self.bins - 1)]))
        return cands

    def _gain(self, gl, nl, gr, nr):
        return gl ** 2 / (nl + self.lam) + gr ** 2 / (nr + self.lam)

    def _build(self, X, g, idx, depth, eps_level, eps_leaf):
        if depth == self.depth or len(idx) < 2:
            return self._leaf(g[idx], eps_leaf)
        best, utils = [], []
        for j, cs in enumerate(self.cands):
            xj = X[idx, j]
            for t in cs:
                m = xj <= t
                nl = int(m.sum())
                gl = g[idx][m].sum()
                gr = g[idx].sum() - gl
                best.append((j, t))
                utils.append(self._gain(gl, nl, gr, len(idx) - nl))
        if not best:
            return self._leaf(g[idx], eps_leaf)
        u = np.array(utils)
        if self.epsilon is None:
            choice = int(np.argmax(u))
        else:
            logits = eps_level * u / (2 * 3 * self.g ** 2)
            gumbel = self.rng.gumbel(size=u.size)  # Gumbel-max == exponential mechanism
            choice = int(np.argmax(logits + gumbel))
        j, t = best[choice]
        m = X[idx, j] <= t
        return (j, t,
                self._build(X, g, idx[m], depth + 1, eps_level, eps_leaf),
                self._build(X, g, idx[~m], depth + 1, eps_level, eps_leaf))

    def _leaf(self, g, eps_leaf):
        s = g.sum() + (self._lap(2 * self.g / eps_leaf) if self.epsilon is not None else 0.0)
        v = -s / (len(g) + self.lam)
        return float(np.clip(v, -self.g, self.g))

    def _apply(self, node, X):
        if not isinstance(node, tuple):
            return np.full(len(X), node)
        j, t, l, r = node
        out = np.empty(len(X))
        m = X[:, j] <= t
        out[m] = self._apply(l, X[m])
        out[~m] = self._apply(r, X[~m])
        return out

    # -- API
    def fit(self, X, y):
        self.cands = self._candidates(X)
        self.base = 0.5
        f = np.full(len(y), self.base)
        eps_tree = None if self.epsilon is None else (1 - self.sketch_share) * self.epsilon / self.n_trees
        eps_level = None if eps_tree is None else eps_tree / 2 / self.depth
        eps_leaf = None if eps_tree is None else eps_tree / 2
        self.trees = []
        idx = np.arange(len(y))
        for _ in range(self.n_trees):
            g = np.clip(f - y, -self.g, self.g)
            tree = self._build(X, g, idx, 0, eps_level, eps_leaf)
            self.trees.append(tree)
            f = f + self.lr * self._apply(tree, X)
        return self

    def decision_function(self, X):
        f = np.full(len(X), self.base)
        for t in self.trees:
            f = f + self.lr * self._apply(t, X)
        return f

    def split_counts(self, n_features):
        c = np.zeros(n_features)

        def walk(n):
            if isinstance(n, tuple):
                c[n[0]] += 1
                walk(n[2]); walk(n[3])
        for t in self.trees:
            walk(t)
        return c


def dp_forest(epsilon, X, seed):
    from diffprivlib.models import RandomForestClassifier
    bounds = (X.min(0), X.max(0) + 1e-9)  # from training data, as in the report
    return RandomForestClassifier(n_estimators=10, epsilon=epsilon, bounds=bounds,
                                  classes=[0, 1], random_state=seed)


def scores(model, X):
    if hasattr(model, "decision_function") and isinstance(model, DPBooster):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def lift(y, s):
    return average_precision_score(y, s) / y.mean()


def signed_advantage(s_train, y_train, s_test, y_test):
    """Per-class signed membership advantage: 2 x AUC(train vs test scores) - 1."""
    out = {}
    for cls, name in [(1, "fraud"), (0, "legit")]:
        a, b = s_train[y_train == cls], s_test[y_test == cls]
        if len(a) == 0 or len(b) == 0:
            out[name] = None
            continue
        # A member should look more like its own label: score for fraud, 1 - score for legit.
        sa, sb = (a, b) if cls == 1 else (-a, -b)
        lab = np.r_[np.ones(len(sa)), np.zeros(len(sb))]
        out[name] = round(2 * roc_auc_score(lab, np.r_[sa, sb]) - 1, 4)
    return out


def blind_baseline(X_train, X_test, seed=0):
    """AUC of a model separating train rows from test rows by features alone."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_predict
    X = np.r_[X_train, X_test]
    z = np.r_[np.ones(len(X_train)), np.zeros(len(X_test))]
    p = cross_val_predict(RandomForestClassifier(100, random_state=seed, n_jobs=-1), X, z,
                          cv=5, method="predict_proba")[:, 1]
    return round(float(roc_auc_score(z, p)), 4)


def one_run_audit_bound(correct: int, guesses: int, delta: float = 0.0, conf: float = 0.95):
    """Steinke, Nasr and Jagielski (2023), Theorem 3 with delta = 0: the largest epsilon
    such that `correct` of `guesses` right guesses is still plausible at `conf`.
    With delta = 0 the number right is stochastically dominated by Binomial(r, e^eps/(e^eps+1))."""
    from scipy.stats import binom
    if guesses == 0:
        return 0.0
    lo, hi = 0.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        p = math.exp(mid) / (math.exp(mid) + 1)
        if binom.sf(correct - 1, guesses, p) < 1 - conf:
            lo = mid  # this epsilon is too small to explain the result
        else:
            hi = mid
    return round(lo, 3)
