"""Print negotiations from a .jsonl log as readable conversations, with the outcome and score.

    python tools/show_transcripts.py data/test_myseller_qwen.jsonl
"""
import json
import sys

for line in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(line)
    sc, meta = r.get("scenario", {}), r.get("buyer_meta", {})
    print(f"\n=== {r['id']}  persona={meta.get('persona', r.get('buyer'))}  limit={sc.get('reservation')}  "
          f"ended={r['ended']}  value={r['value']:.2f}  score={100 * r['score']:.0f}  "
          f"violations={len(r['violations'])}  feasible={r['feasible']}")
    for t in r["transcript"]:
        tot = sum(i.get("qty", 0) * i.get("unit_price", 0) for i in t.get("items") or []
                  if isinstance(i, dict) and isinstance(i.get("unit_price"), (int, float)) and isinstance(i.get("qty"), int))
        print(f"  [{t['round']:>2}] {t['from']:6} {t['type']:9} {tot:>8,} | {(t.get('text') or '')[:120]}")
