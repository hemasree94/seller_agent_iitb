"""Score our seller and the starter baseline on identical scenarios, with evaluate.py's own scoring.

    python tools/benchmark.py            -> prints a table and writes models/benchmark.json (shown in the demo UI)

Buyer sets: the three starter bots on the default run (seed 0, 210 negotiations), and the 12 LLM-style
phrase-bank personas on a seed never used for training or tuning (seed 11, 600 negotiations).
"""
import json
import statistics
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(KIT), str(KIT / "tools")]
import buyers as starter  # noqa: E402
import example_seller  # noqa: E402
import myseller  # noqa: E402
from eval_buyers_phrasebank import BUYERS as PHRASE  # noqa: E402
from evaluate import run, summarise  # noqa: E402
from harness import load_policy, load_store  # noqa: E402

SETS = [("3 starter bots (default run, seed 0)", starter.BUYERS, 210, 0),
        ("12 LLM-style personas (unseen seed 11)", PHRASE, 600, 11)]
SELLERS = [("our seller", myseller.Seller), ("starter baseline", example_seller.Seller)]


def main():
    store, policy = load_store(), load_policy()
    rows = []
    for label, classes, n, seed in SETS:
        scenarios = starter.make_scenarios(store, policy, n, seed, classes)
        for name, cls in SELLERS:
            results, _, times = run(cls, scenarios, classes, store, policy)
            s = summarise(results)
            rows.append({"buyers": label, "seller": name, "score": s["score"], "deal_rate": s["deal_rate"],
                         "feasible_deal_rate": s["feasible_deal_rate"], "margin_kept": s["margin_kept"],
                         "value": s["value"], "deadlocks": s["deadlocks"], "policy": s["policy"], "truth": s["truth"],
                         "latency_ms": 1000 * statistics.mean(times)})
            r = rows[-1]
            print(f"{label:42} {name:17} score {r['score']:5.1f}  deals {r['deal_rate']:.3f}  "
                  f"value {r['value']:.3f}  deadlocks {r['deadlocks']:3d}  policy {r['policy']}  truth {r['truth']}  "
                  f"{r['latency_ms']:.1f} ms/turn", flush=True)
    out = {"rows": rows, "note": "The hidden leaderboard buyers are LLM agents; the LLM-style personas are our closest "
                                 "local stand-in. The seeds reported here (0 and 11) were not used for tuning."}
    (KIT / "models" / "benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote models/benchmark.json")


if __name__ == "__main__":
    main()
