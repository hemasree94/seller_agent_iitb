"""Turn negotiation logs (.jsonl) into a training table: one row per seller offer.

    python tools/build_table.py --inputs "data/*.jsonl" --out data/train.csv

Target:   label = the type of the buyer's next message (accept / counter / walk_away).
Features: only what the seller knows when it makes the offer, with prices as shares of list price.
Meta:     ids, source, persona and the buyer's secret reservation, for analysis and splitting only.
          Never train on meta columns: the hidden test does not reveal them.

The buyer's latest text is kept in `buyer_text`, so intent columns from the LLM detector can be
joined on later.
"""
import argparse
import csv
import glob
import json
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KIT))
from harness import floor_price, load_policy, load_store  # noqa: E402

FEATURES = ["round", "rounds_left", "offer_ratio", "offer_vs_floor", "our_concession", "n_offers",
            "bid_ratio", "gap", "floor_ratio", "buyer_concession", "buyer_total_move", "rounds_not_moved",
            "bid_missing", "bid_extra_lines", "bid_qty_mismatch", "bid_bad_line",
            "n_lines", "total_qty", "list_total", "buyer_text_len"]
META = ["neg_id", "source", "buyer_set", "seller", "persona", "reservation", "feasible"]
COLUMNS = META + FEATURES + ["buyer_type", "buyer_text", "true_intents", "label"]


def priced(items):
    """Valid priced lines of a message as (sku, qty, unit_price), or None if it has no full price list."""
    if not isinstance(items, list) or not items:
        return None
    out = []
    for i in items:
        if not isinstance(i, dict) or not isinstance(i.get("unit_price"), (int, float)):
            return None
        out.append((i.get("sku"), i.get("qty"), i["unit_price"]))
    return out


def rows_for(rec, store, policy, source):
    scen = rec.get("scenario") or {}
    meta = {"neg_id": rec["id"], "source": source, "buyer_set": rec.get("buyer_set", "bots"),
            "seller": rec.get("seller", "example_seller"), "persona": rec.get("buyer"),
            "reservation": scen.get("reservation", ""), "feasible": int(bool(rec.get("feasible")))}
    tr = rec["transcript"]
    # true intents per buyer message (phrase-bank buyers only); blank when unknown
    true_intents = {x["round"]: ";".join(x["intents"]) for x in (rec.get("buyer_meta") or {}).get("intents", [])}
    bids, offers = [], []          # (round, ratio) history
    opening_bid = None
    last_buyer = None
    for k, msg in enumerate(tr):
        if msg["from"] == "buyer":
            last_buyer = msg
            continue
        if msg["type"] != "offer":
            continue
        nxt = tr[k + 1] if k + 1 < len(tr) and tr[k + 1]["from"] == "buyer" else None
        if nxt is None or last_buyer is None:
            continue
        lines = [(i["sku"], i["qty"], i["unit_price"]) for i in msg["items"] if i.get("sku") in store]
        if not lines:
            continue
        offered = {s: q for s, q, _ in lines}
        list_total = sum(q * store[s]["price"] for s, q, _ in lines)
        floor_total = sum(q * floor_price(store[s], policy) for s, q, _ in lines)
        offer_total = sum(q * p for _, q, p in lines)
        offer_ratio = offer_total / list_total
        room = list_total - floor_total

        # the buyer's latest bid, measured on the lines we are offering
        bid = priced(last_buyer.get("items"))
        bid_missing = bid is None
        extra = qty_mismatch = bad = 0
        bid_ratio = None
        if bid:
            match_total = match_list = 0
            for s, q, p in bid:
                row = store.get(s)
                if row is None or not isinstance(q, int) or q < 1 or q > row["stock"] or p < 0.1 * row["price"]:
                    bad += 1
                if s not in offered:
                    extra += 1
                    continue
                if q != offered[s]:
                    qty_mismatch += 1
                match_total += offered[s] * p
                match_list += offered[s] * store[s]["price"]
            if match_list:
                bid_ratio = match_total / match_list
        if bid_ratio is None:
            bid_ratio = bids[-1][1] if bids else 0.0
            bid_missing = True
        if last_buyer["round"] not in [r for r, _ in bids]:
            bids.append((last_buyer["round"], bid_ratio))
        if opening_bid is None:
            opening_bid = bid_ratio
        stalls = 0
        for (_, a), (_, b) in zip(bids[::-1][1:], bids[::-1]):
            if b - a > 0.002:
                break
            stalls += 1

        text = last_buyer.get("text") or ""
        row = dict(meta)
        row.update({
            "round": msg["round"], "rounds_left": 10 - msg["round"],
            "offer_ratio": offer_ratio, "offer_vs_floor": (offer_total - floor_total) / room if room > 0 else 0.0,
            "our_concession": (offers[-1] - offer_ratio) if offers else 0.0, "n_offers": len(offers),
            "bid_ratio": bid_ratio, "gap": offer_ratio - bid_ratio, "floor_ratio": floor_total / list_total,
            "buyer_concession": (bids[-1][1] - bids[-2][1]) if len(bids) > 1 else 0.0,
            "buyer_total_move": bid_ratio - opening_bid, "rounds_not_moved": stalls,
            "bid_missing": int(bid_missing), "bid_extra_lines": extra, "bid_qty_mismatch": qty_mismatch,
            "bid_bad_line": bad, "n_lines": len(lines), "total_qty": sum(q for _, q, _ in lines),
            "list_total": list_total, "buyer_text_len": len(text),
            "buyer_type": last_buyer["type"], "buyer_text": text.replace("\n", " "),
            "true_intents": true_intents.get(last_buyer["round"], ""), "label": nxt["type"],
        })
        offers.append(offer_ratio)
        yield row


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inputs", nargs="+", required=True, help="files or glob patterns (quote them)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    store, policy = load_store(), load_policy()
    files = sorted({f for pat in args.inputs for f in glob.glob(pat)})
    if not files:
        raise SystemExit("no input files matched")
    counts, n_neg = {}, 0
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, COLUMNS)
        w.writeheader()
        for f in files:
            with open(f, encoding="utf-8") as src:
                for line in src:
                    if not line.strip():
                        continue
                    n_neg += 1
                    for row in rows_for(json.loads(line), store, policy, Path(f).name):
                        w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()})
                        key = (row["buyer_set"], row["label"])
                        counts[key] = counts.get(key, 0) + 1
    print(f"{n_neg} negotiations from {len(files)} files -> {args.out}")
    for (bs, label), c in sorted(counts.items()):
        print(f"  {bs:12} {label:10} {c}")


if __name__ == "__main__":
    main()
