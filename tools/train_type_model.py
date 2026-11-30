"""Train the buyer-reply model: given a seller offer and the negotiation so far, predict the type of
the buyer's next message (accept / counter / walk_away). Multi-class classification.

    python tools/train_type_model.py

Steps
  1. Preprocess: every .jsonl negotiation log -> one row per seller offer (features from build_table.py),
     plus a few engineered features. Saved to data/train.csv for inspection.
  2. Split by negotiation (never by row), 80/20. The Qwen negotiations (data/llm_agentic.jsonl) are kept
     out of training entirely: they are the closest thing we have to the hidden LLM buyers.
  3. Train and compare: logistic regression and gradient boosting, each with and without class weights,
     against a baseline that always predicts "counter".
  4. Report accuracy, macro-F1, log loss and per-class recall, overall and per data source; save every
     model, the metrics and the feature importances to models/.

Only numeric features are used here. Intent features from the buyer's text come in a later version.
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TOOLS = Path(__file__).resolve().parent
KIT = TOOLS.parent
sys.path[:0] = [str(KIT), str(TOOLS)]
from build_table import FEATURES, rows_for  # noqa: E402
from harness import load_policy, load_store  # noqa: E402

CLASSES = ["accept", "counter", "walk_away"]
DEFAULT_INPUTS = ["data/example_seed*.jsonl", "data/llm_phrase_seed*.jsonl", "data/llm_agentic.jsonl"]
HOLDOUT_SETS = {"agentic"}           # buyer sets never trained on


# ------------------------------------------------------------------ 1. preprocess

def load_rows(patterns):
    store, policy = load_store(KIT / "store.csv"), load_policy(KIT / "policy.json")
    files = sorted({f for p in patterns for f in glob.glob(str(KIT / p))})
    if not files:
        raise SystemExit(f"no files matched {patterns}")
    rows = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.extend(rows_for(json.loads(line), store, policy, Path(f).name))
    df = pd.DataFrame(rows)
    df = df[df["label"].isin(CLASSES)].reset_index(drop=True)
    print(f"preprocessed {df['neg_id'].nunique():,} negotiations from {len(files)} files -> {len(df):,} rows")
    return df


def engineer(df):
    """Extra features: positions relative to the floor, and a few interactions."""
    room = (1 - df["floor_ratio"]).clip(lower=1e-6)
    df["offer_minus_floor"] = df["offer_ratio"] - df["floor_ratio"]
    df["bid_minus_floor"] = df["bid_ratio"] - df["floor_ratio"]
    df["bid_vs_floor_room"] = df["bid_minus_floor"] / room          # < 0: buyer still below our floor
    df["gap_over_room"] = df["gap"] / room
    df["gap_x_round"] = df["gap"] * df["round"]
    df["log_list_total"] = np.log1p(df["list_total"])
    df["is_opening"] = (df["buyer_type"] == "request").astype(int)
    return df


ENGINEERED = ["offer_minus_floor", "bid_minus_floor", "bid_vs_floor_room", "gap_over_room", "gap_x_round",
              "log_list_total", "is_opening"]
MODEL_FEATURES = [f for f in FEATURES if f != "list_total"] + ENGINEERED


# ------------------------------------------------------------------ 3. models

def models():
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)),
        "logreg_balanced": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0,
                                                                              class_weight="balanced")),
        "gboost": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=31,
                                                 early_stopping=True, validation_fraction=0.1, random_state=0),
        "gboost_balanced": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=31,
                                                          early_stopping=True, validation_fraction=0.1,
                                                          class_weight="balanced", random_state=0),
    }


def scores(y, proba):
    pred = np.array(CLASSES)[proba.argmax(1)]
    rep = classification_report(y, pred, labels=CLASSES, output_dict=True, zero_division=0)
    return {"n": int(len(y)), "accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0),
            "log_loss": log_loss(y, proba, labels=CLASSES) if len(set(y)) > 1 else float("nan"),
            **{f"recall_{c}": rep[c]["recall"] for c in CLASSES},
            **{f"precision_{c}": rep[c]["precision"] for c in CLASSES},
            "confusion": confusion_matrix(y, pred, labels=CLASSES).tolist()}


def baseline_proba(y_train, n):
    """Always predict 'counter', with the training class frequencies as probabilities."""
    freq = np.array([(y_train == c).mean() for c in CLASSES])
    return np.tile(freq, (n, 1))


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inputs", nargs="+", default=DEFAULT_INPUTS)
    ap.add_argument("--out", default="models")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--llm-weight", type=float, default=1.0,
                    help="sample weight for rows from LLM-style buyers (phrase bank, agentic) vs the starter bots")
    ap.add_argument("--tag", default="", help="extra suffix for the saved model files")
    ap.add_argument("--intents", choices=["none", "rules"], default="none",
                    help="add 12 intent flags from the buyer's latest text (keyword-rule detector)")
    args = ap.parse_args()
    out = KIT / args.out
    out.mkdir(exist_ok=True)

    df = engineer(load_rows(args.inputs))
    feats, suffix = list(MODEL_FEATURES), ""
    if args.intents == "rules":
        from intent_rules import INTENTS, rule_intents
        found = df["buyer_text"].fillna("").map(rule_intents)
        for name in INTENTS:
            df[f"int_{name}"] = found.map(lambda xs, n=name: int(n in xs))
        feats += [f"int_{n}" for n in INTENTS]
        suffix = "_intents"
        print(f"added {len(INTENTS)} intent features from the keyword rules")
    suffix += args.tag
    df.to_csv(KIT / "data" / f"train{suffix}.csv", index=False)
    print(f"saved data/train{suffix}.csv\n")
    print(df.groupby(["buyer_set", "label"]).size().unstack(fill_value=0), "\n")

    # 2. split by negotiation; LLM-agentic negotiations are test-only
    held = df[df["buyer_set"].isin(HOLDOUT_SETS)]
    pool = df[~df["buyer_set"].isin(HOLDOUT_SETS)]
    tr_idx, te_idx = next(GroupShuffleSplit(1, test_size=args.test_size, random_state=0)
                          .split(pool, groups=pool["neg_id"]))
    train, test = pool.iloc[tr_idx], pool.iloc[te_idx]
    assert not set(train["neg_id"]) & set(test["neg_id"]), "a negotiation is in both train and test"
    print(f"train {len(train):,} rows ({train['neg_id'].nunique():,} negotiations) | "
          f"test {len(test):,} rows ({test['neg_id'].nunique():,}) | "
          f"held-out LLM agentic {len(held):,} rows ({held['neg_id'].nunique():,})\n")

    Xtr, ytr = train[feats].to_numpy(float), train["label"].to_numpy()
    evalsets = {"test (all)": test, **{f"test: {s}": g for s, g in test.groupby("buyer_set")}}
    if len(held):
        evalsets["held-out: agentic LLM"] = held

    results, fitted = {}, {}
    results["baseline_always_counter"] = {name: scores(g["label"].to_numpy(), baseline_proba(ytr, len(g)))
                                          for name, g in evalsets.items()}
    for name, model in models().items():
        t0 = time.time()
        weights = np.where(train["buyer_set"].to_numpy() == "bots", 1.0, args.llm_weight)
        if isinstance(model, HistGradientBoostingClassifier):
            model.fit(Xtr, ytr, sample_weight=weights)
        else:
            model.fit(Xtr, ytr, logisticregression__sample_weight=weights)
        assert list(model.classes_) == CLASSES
        fitted[name] = model
        results[name] = {k: scores(g["label"].to_numpy(), model.predict_proba(g[feats].to_numpy(float)))
                         for k, g in evalsets.items()}
        results[name]["train_seconds"] = round(time.time() - t0, 1)
        joblib.dump({"model": model, "features": feats, "classes": CLASSES}, out / f"type_model_{name}{suffix}.joblib")

    # 4. report
    for split in evalsets:
        print(f"== {split}  ({results['baseline_always_counter'][split]['n']:,} rows)")
        print(f"   {'model':24} {'acc':>6} {'macroF1':>8} {'logloss':>8} {'rec:accept':>11} {'rec:counter':>12} {'rec:walk':>9}")
        for name, res in results.items():
            s = res[split]
            print(f"   {name:24} {s['accuracy']:6.3f} {s['macro_f1']:8.3f} {s['log_loss']:8.3f} "
                  f"{s['recall_accept']:11.3f} {s['recall_counter']:12.3f} {s['recall_walk_away']:9.3f}")
        print()

    best = max(fitted, key=lambda n: results[n]["test (all)"]["macro_f1"])
    calibrated = min(fitted, key=lambda n: results[n]["test (all)"]["log_loss"])
    print(f"best by macro-F1:  {best}")
    print(f"best by log loss:  {calibrated}   (most trustworthy probabilities, for the seller's expected-value decisions)\n")
    print(f"confusion matrix, {best}, test (all)   rows = true, columns = predicted {CLASSES}")
    for c, row in zip(CLASSES, results[best]["test (all)"]["confusion"]):
        print(f"   {c:10} {row}")

    # feature importance (permutation, on a sample of the test set)
    sample = test.sample(min(15000, len(test)), random_state=0)
    imp = permutation_importance(fitted[best], sample[feats].to_numpy(float), sample["label"].to_numpy(),
                                 scoring="f1_macro", n_repeats=3, random_state=0, n_jobs=1)
    ranking = sorted(zip(feats, imp.importances_mean), key=lambda x: -x[1])
    print(f"\ntop features ({best}, drop in macro-F1 when shuffled):")
    for f, v in ranking[:12]:
        print(f"   {f:22} {v:.4f}")

    joblib.dump({"model": fitted[best], "features": feats, "classes": CLASSES}, out / f"type_model{suffix}.joblib")
    with open(out / f"type_model{suffix}_metrics.json", "w", encoding="utf-8") as fh:
        json.dump({"features": feats, "classes": CLASSES, "best_by_macro_f1": best,
                   "best_by_log_loss": calibrated, "results": results,
                   "feature_importance": {f: float(v) for f, v in ranking}}, fh, indent=2)
    print(f"\nsaved models/type_model{suffix}.joblib ({best}), every model as models/type_model_<name>{suffix}.joblib, "
          f"and models/type_model{suffix}_metrics.json")


if __name__ == "__main__":
    main()
