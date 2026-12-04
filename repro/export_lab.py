"""Write docs/lab/farrugia.json: the prepared Farrugia arm, binned for the in-browser lab.

Each feature is cut into 32 equal-width bins between the training minimum and maximum
(after the same screening, imputation and signed log1p as the re-run), so every value
is one byte. The split is the re-run's seed-0 stratified 70/30 split.

    python repro/export_lab.py --data path/to/Complete_large.csv
"""
import argparse
import base64
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import pipeline as P  # noqa: E402

BINS = 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    if P.sha256(a.data) != P.DATA_SHA256:
        sys.exit("unexpected dataset hash")
    p = P.prepare(a.data, seed=0)
    lo, hi = p.X_train.min(0), p.X_train.max(0)
    span = np.where(hi > lo, hi - lo, 1.0)

    def binned(X):
        b = np.floor((X - lo) / span * BINS)
        return np.clip(b, 0, BINS - 1).astype(np.uint8)

    X = np.r_[binned(p.X_train), binned(p.X_test)]
    y = np.r_[p.y_train, p.y_test].astype(np.uint8)
    out = {
        "source": "Farrugia, Ellul and Azzopardi (2020), Account_Stats/Complete_large.csv, "
                  "github.com/sfarrugia15/Ethereum_Fraud_Detection @ 7c71cb8",
        "sha256": P.DATA_SHA256,
        "rows": int(len(y)), "train_rows": int(len(p.y_train)), "bins": BINS,
        "features": p.features,
        "X": base64.b64encode(X.tobytes()).decode(),  # row-major, rows x features
        "y": base64.b64encode(y.tobytes()).decode(),
        "preparation": p.log,
    }
    dest = os.path.join(os.path.dirname(__file__), "..", "docs", "lab", "farrugia.json")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(dest, os.path.getsize(dest), "bytes")


if __name__ == "__main__":
    main()
