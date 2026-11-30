"""Export the trained type model (scikit-learn HistGradientBoostingClassifier) to plain JSON, so the
seller can run it with the standard library only (agent/gbm.py), then verify the two agree.

    python tools/export_type_model.py --model models/type_model_intents.joblib --out models/type_model.json
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

KIT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KIT))
from agent.gbm import GBM  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="models/type_model_intents.joblib")
    ap.add_argument("--out", default="models/type_model.json")
    ap.add_argument("--check", default="data/train_intents.csv", help="rows to compare predictions on")
    args = ap.parse_args()

    bundle = joblib.load(KIT / args.model)
    m, feats = bundle["model"], bundle["features"]
    if type(m).__name__ != "HistGradientBoostingClassifier" or type(m._loss).__name__ != "HalfMultinomialLoss":
        raise SystemExit("only multi-class HistGradientBoostingClassifier models can be exported")
    trees = []
    for per_iter in m._predictors:
        trees.append([[n["feature_idx"].tolist(), n["num_threshold"].tolist(), n["left"].tolist(), n["right"].tolist(),
                       n["missing_go_to_left"].astype(int).tolist(), n["is_leaf"].astype(int).tolist(),
                       n["value"].tolist()] for n in (p.nodes for p in per_iter)])
    out = {"features": feats, "classes": [str(c) for c in m.classes_],
           "baseline": np.ravel(m._baseline_prediction).tolist(), "trees": trees,
           "source": args.model, "n_iter": int(m.n_iter_)}
    with open(KIT / args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    print(f"exported {m.n_iter_} iterations x {m.n_trees_per_iteration_} trees, {len(feats)} features -> {args.out}")

    # verify: pure-Python probabilities must equal scikit-learn's
    rows = pd.read_csv(KIT / args.check, usecols=feats).sample(3000, random_state=0)
    X = rows[feats].to_numpy(float)
    ref = m.predict_proba(X)
    gbm = GBM(KIT / args.out)
    mine = np.array([gbm.proba(list(x)) for x in X])
    diff = np.abs(ref - mine).max()
    print(f"max difference vs scikit-learn on {len(X)} rows: {diff:.2e}  ->  {'OK' if diff < 1e-9 else 'MISMATCH'}")
    if diff >= 1e-9:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
