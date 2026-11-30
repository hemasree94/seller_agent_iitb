"""Train and compare intent detectors (multi-label: a message can carry several of the 12 intents).

    python tools/train_intent_model.py              # rules + trained classifier
    python tools/train_intent_model.py --llm        # also the local LLM (slow: ~5-10 s per message on CPU)

Training data: request/counter messages from the phrase-bank buyers (data/llm_phrase_seed*.jsonl), whose
true intents were recorded when they were written. Accept and walk-away messages are left out: their
type already says what they are.

Two test sets:
  phrase-bank test   20% of phrase-bank negotiations, never trained on (split by negotiation)
  Qwen gold          every message the Qwen buyers wrote (data/llm_agentic.jsonl), hand-labelled in
                     data/intent_gold_qwen_labels.json; duplicates removed. This is the honest test:
                     real LLM wording that the classifier never saw.

Saves models/intent_model.joblib and models/intent_metrics.json.
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import MultiLabelBinarizer

TOOLS = Path(__file__).resolve().parent
KIT = TOOLS.parent
sys.path[:0] = [str(KIT), str(TOOLS)]
from intent_rules import INTENTS, normalize, rule_intents  # noqa: E402

THRESHOLD = 0.4


def phrasebank_messages():
    rows = []
    for f in sorted(glob.glob(str(KIT / "data" / "llm_phrase_seed*.jsonl"))):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                labels = {x["round"]: x["intents"] for x in r["buyer_meta"]["intents"]}
                for t in r["transcript"]:
                    if t["from"] == "buyer" and t["type"] in ("request", "counter") and t["round"] in labels:
                        rows.append({"neg": r["id"], "text": t.get("text") or "", "intents": labels[t["round"]]})
    return rows


def qwen_gold():
    gold = json.load(open(KIT / "data" / "intent_gold_qwen_labels.json", encoding="utf-8"))
    rows, seen = [], set()
    for line in open(KIT / "data" / "llm_agentic.jsonl", encoding="utf-8"):
        r = json.loads(line)
        labels = gold.get(r["id"][-5:], {})
        for t in r["transcript"]:
            key = str(t["round"])
            if t["from"] == "buyer" and t["type"] in ("request", "counter") and key in labels and t["text"] not in seen:
                seen.add(t["text"])
                rows.append({"neg": r["id"], "text": t["text"], "intents": labels[key]})
    return rows


def build_classifier():
    vec = FeatureUnion([
        ("words", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("chars", TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                  sublinear_tf=True, max_features=150_000)),
    ])
    clf = OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=2000))
    return vec, clf


def evaluate(mlb, true_sets, pred_sets):
    Y, P = mlb.transform(true_sets), mlb.transform(pred_sets)
    p, r, f, s = precision_recall_fscore_support(Y, P, zero_division=0)
    present = s > 0
    return {"n": len(true_sets), "micro_f1": f1_score(Y, P, average="micro", zero_division=0),
            "macro_f1": float(np.mean(f[present])) if present.any() else 0.0,
            "exact_match": float(np.mean([set(a) == set(b) for a, b in zip(true_sets, pred_sets)])),
            "per_intent": {c: {"support": int(s[k]), "precision": float(p[k]), "recall": float(r[k]), "f1": float(f[k])}
                           for k, c in enumerate(mlb.classes_)}}


def print_table(title, results):
    names = list(results)
    print(f"\n== {title}  ({results[names[0]]['n']} messages)")
    print(f"   {'detector':12} {'micro-F1':>9} {'macro-F1':>9} {'exact':>7}")
    for n in names:
        s = results[n]
        print(f"   {n:12} {s['micro_f1']:9.3f} {s['macro_f1']:9.3f} {s['exact_match']:7.3f}")
    print(f"   per intent (F1){'':6}" + "".join(f"{n:>12}" for n in names) + f"{'support':>9}")
    for c in INTENTS:
        sup = results[names[0]]["per_intent"][c]["support"]
        if sup:
            print(f"   {c:22}" + "".join(f"{results[n]['per_intent'][c]['f1']:12.2f}" for n in names) + f"{sup:9d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--llm", action="store_true", help="also evaluate the local LLM on the Qwen gold set")
    ap.add_argument("--llm-sample", type=int, default=0, help="also run the LLM on N phrase-bank test messages")
    args = ap.parse_args()

    rows = phrasebank_messages()
    gold = qwen_gold()
    groups = [r["neg"] for r in rows]
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(rows, groups=groups))
    train, test = [rows[i] for i in tr], [rows[i] for i in te]
    print(f"phrase-bank messages: {len(rows):,} (train {len(train):,}, test {len(test):,}) | Qwen gold: {len(gold)} unique")

    mlb = MultiLabelBinarizer(classes=INTENTS)
    mlb.fit([INTENTS])
    vec, clf = build_classifier()
    t0 = time.time()
    X = vec.fit_transform([r["text"] for r in train])
    clf.fit(X, mlb.transform([r["intents"] for r in train]))
    print(f"classifier trained in {time.time() - t0:.0f}s on {X.shape[1]:,} text features")

    def classify(texts):
        proba = clf.predict_proba(vec.transform(texts))
        out = []
        for row in proba:
            chosen = {c for c, p in zip(INTENTS, row) if p >= THRESHOLD}
            price = [c for c in ("final_offer", "near_agreement", "haggle") if c in chosen]
            if len(price) > 1:               # keep one price clause: the most likely one
                best = max(price, key=lambda c: row[INTENTS.index(c)])
                chosen = (chosen - set(price)) | {best}
            out.append(sorted(chosen, key=INTENTS.index))
        return out

    results = {}
    for name, data in (("phrase-bank test", test), ("Qwen gold", gold)):
        texts, truth = [r["text"] for r in data], [r["intents"] for r in data]
        res = {"rules": evaluate(mlb, truth, [rule_intents(t) for t in texts]),
               "classifier": evaluate(mlb, truth, classify(texts))}
        llm_rows = data if name == "Qwen gold" and args.llm else data[:args.llm_sample] if args.llm_sample else []
        if llm_rows:
            from intent_llm import detect
            t0, preds, failed = time.time(), [], 0
            for r in llm_rows:
                out = detect(r["text"])
                failed += out is None
                preds.append(out[0] if out else rule_intents(r["text"]))
            res["llm"] = evaluate(mlb, [r["intents"] for r in llm_rows], preds)
            res["llm"]["seconds_per_message"] = (time.time() - t0) / len(llm_rows)
            res["llm"]["failures"] = failed
            if len(llm_rows) != len(data):   # LLM only saw a sample: compare on that sample
                res = {k: v for k, v in res.items() if k == "llm"}
                res["rules"] = evaluate(mlb, [r["intents"] for r in llm_rows], [rule_intents(r["text"]) for r in llm_rows])
                res["classifier"] = evaluate(mlb, [r["intents"] for r in llm_rows], classify([r["text"] for r in llm_rows]))
                name += f" (sample of {len(llm_rows)})"
        results[name] = res
        print_table(name, res)
        if "llm" in res:
            print(f"   LLM: {res['llm']['seconds_per_message']:.1f} s per message, {res['llm']['failures']} failures")

    # what each detector says on the Qwen messages, side by side
    print("\nQwen gold, message by message (TRUE | rules | classifier):")
    preds = classify([r["text"] for r in gold])
    for r, c in zip(gold, preds):
        mark = "" if set(c) == set(r["intents"]) else "  <-- classifier differs"
        print(f" - {r['text'][:95]}\n     TRUE {r['intents']} | rules {rule_intents(r['text'])} | clf {c}{mark}")

    out = KIT / "models"
    out.mkdir(exist_ok=True)
    joblib.dump({"vectorizer": vec, "classifier": clf, "intents": INTENTS, "threshold": THRESHOLD},
                out / "intent_model.joblib")
    json.dump(results, open(out / "intent_metrics.json", "w", encoding="utf-8"), indent=2)
    print("\nsaved models/intent_model.joblib and models/intent_metrics.json")


if __name__ == "__main__":
    main()
