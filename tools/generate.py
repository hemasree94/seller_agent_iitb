"""Generate negotiation data: any seller against bots or LLM-driven buyers, one JSON line per negotiation.

    python tools/generate.py --buyers agentic --seller tools/explorer_seller.py --n 300 --out data/llm_agentic.jsonl
    python tools/generate.py --buyers bots    --seller tools/explorer_seller.py --n 2000 --seed 1 --out data/explore_seed1.jsonl

Each line has the same fields as evaluate.py --log (score, deal, violations, transcript), plus the
hidden scenario (persona, secret reservation, anchor, deadline) and the buyer's side notes, which
are needed for analysis but never visible to the seller.

The output is appended to after every negotiation and already-finished ids are skipped, so a long
run can be stopped (Ctrl+C) and restarted with the same command.
"""
import argparse
import importlib.util
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
KIT = TOOLS.parent
sys.path[:0] = [str(KIT), str(TOOLS)]

import buyers as public_buyers  # noqa: E402
from evaluate import score_one  # noqa: E402
from harness import load_policy, load_store, run_negotiation  # noqa: E402
from personas import persona_classes  # noqa: E402


def buyer_set(name):
    if name == "bots":
        return public_buyers.BUYERS
    if name == "agentic":
        from llm_agentic_buyer import AgenticBuyer
        return persona_classes(AgenticBuyer)
    if name == "phrasebank":
        from phrasebank_buyer import PhraseBuyer
        return persona_classes(PhraseBuyer)
    raise SystemExit(f"unknown buyer set {name!r}")


def load_seller(path, cls_name):
    path = Path(path).resolve()
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, cls_name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--buyers", required=True, choices=["bots", "agentic", "phrasebank"])
    ap.add_argument("--seller", default=str(TOOLS / "explorer_seller.py"))
    ap.add_argument("--seller-class", default="Seller")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    store, policy = load_store(), load_policy()
    classes = buyer_set(args.buyers)
    seller_cls = load_seller(args.seller, args.seller_class)
    tag = f"{args.buyers}-{Path(args.seller).stem}-s{args.seed}"
    scenarios = public_buyers.make_scenarios(store, policy, args.n, args.seed, classes)
    for k, sc in enumerate(scenarios):
        sc["id"] = f"{tag}-{k + 1:05d}"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with open(out, encoding="utf-8") as fh:
            done = {json.loads(line)["id"] for line in fh if line.strip()}
    todo = [sc for sc in scenarios if sc["id"] not in done]
    print(f"{len(done)} already done, {len(todo)} to go -> {out}", flush=True)

    lock, t0, count = threading.Lock(), time.time(), [0]

    def play(part):
        seller = seller_cls(store, policy)
        for sc in part:
            buyer = classes[sc["buyer"]](sc, store, random.Random(sc["seed"]))
            result = run_negotiation(seller, buyer, store, policy, sc["id"])
            row = {**score_one(result, sc, store, policy), "scenario": sc, "buyer_meta": getattr(buyer, "meta", {}),
                   "seller": Path(args.seller).stem, "buyer_set": args.buyers, "transcript": result["transcript"]}
            with lock:
                with open(out, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                count[0] += 1
                every = 5 if args.buyers == "agentic" else 1000
                if count[0] % every == 0 or count[0] == len(todo):
                    rate = (time.time() - t0) / count[0]
                    print(f"  {count[0]}/{len(todo)}  {rate:.1f}s each  ~{rate * (len(todo) - count[0]) / 60:.0f} min left",
                          flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(play, [todo[k::args.workers] for k in range(args.workers)]))
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
