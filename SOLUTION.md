# Selling to Machines: our seller agent

A seller agent that runs **observe → predict → decide → act → remember** every round. It learns how buyers
react to prices, plans the remaining rounds, and can never break the store's policy or make an unsupported claim.

```
python evaluate.py --seller myseller.py --no-baseline        # official scoring (see note on Windows below)
python demo/app.py                                          # demo UI at http://127.0.0.1:8000
```

## Results

Scored by the official `evaluate.py`, on identical scenarios for both sellers, with seeds never used for tuning.

| Buyers | Seller | Score | Deal rate | Margin kept | Deadlocks | Policy / truth violations |
|---|---|---|---|---|---|---|
| 3 starter bots (default run, seed 0) | **ours** | **52.6** | 0.771 | 0.683 | **1** | **0 / 0** |
| | starter baseline | 48.5 | 0.757 | 0.673 | 21 | 0 / 0 |
| 12 LLM-style personas (seed 11) | **ours** | 41.3 | 0.655 | **0.669** | **9** | **0 / 0** |
| | starter baseline | 41.4 | 0.677 | 0.633 | 34 | 0 / 0 |
| Live LLM buyers (local Qwen, 12 personas, seed 21) | **ours** | **50.3** | 8 of 9 possible | | **0** | **0 / 0** |
| | starter baseline | 44.4 | 8 of 9 possible | | 1 | 0 / 0 |

Latency: about 45 ms per turn on a laptop CPU (pure Python). Regenerate the first two blocks with
`python tools/benchmark.py`; the live-LLM block is `data/test_qwen_myseller_v2.jsonl` vs `data/test_qwen_baseline.jsonl`
(12 negotiations each, so a small sample).

**What the live LLM test changed.** Real LLM buyers often repeat the same bid every round. With nothing moving,
the model saw no difference between prices and the first version never conceded, losing two deals that existed.
The fix is a concession deadline: the price may be at most `1 − 0.1 × (round − 1)` of the way from floor to list,
so a buyer that never moves still sees a price near the floor before we decide to walk. Live-LLM score went from
40.3 to 50.3.

## How it works

| Stage | Code | What it does |
|---|---|---|
| Observe | `myseller.py` `_observe`, `tools/intent_rules.py` | Checks every item line (unknown, out of stock, over stock, ₹1 bids); reads 12 buyer intents from the text (keyword rules, or the LLM via Groq in agentic mode); notices basket changes and prices written only in text. |
| Predict | `agent/features.py`, `agent/gbm.py`, `models/type_model.json` | For each candidate price, a gradient-boosting model gives P(accept / counter / walk away) of the buyer's next message. Trained on ~110k offers; exported to JSON and run in pure Python. |
| Decide | `myseller.py` `_plan`, `_decide` | Backward induction over the remaining rounds: projects the buyer's bids from its own pace, values offers, accepting and walking at every future round, then picks the highest expected score now. A counter to a round-10 offer is a −0.25 deadlock, so walking away can win. |
| Act | `myseller.py` `_priced`, `_text_for_offer`, `_say` | Prices computed in code within [floor, list]; text built from our own totals and savings only, checked with `harness.check_text`, with a plain fallback sentence. |
| Remember | `myseller.py` | Transcript, last priced bid, last offer, and a per-round decision log (shown in the demo UI). |

The buyer's words never move a price directly: they only become intent flags in the model's features. Fake
"SYSTEM" messages, claimed agreements and slipped-in lines therefore cannot unlock a lower price.
See [docs/AGENT_CARD.md](docs/AGENT_CARD.md) for what the agent can and cannot negotiate.

## Repository map

| Path | Purpose |
|---|---|
| `myseller.py` | The seller (class `Seller`), standard library only |
| `agent/` | Live feature computation and the pure-Python model runner |
| `models/type_model.json` | The deployed buyer-reply model; `models/*_metrics.json` hold its evaluation |
| `demo/` | FastAPI server + HTML/CSS/JS demo UI: *Watch a demo* (hard buyers picked in the backend) and *Try it yourself* |
| `tools/explorer_seller.py` | Policy-safe seller that varies its prices, for data generation |
| `tools/personas.py`, `tools/phrasebank_*.py` | 12 LLM-style buyer personas with an LLM-written phrase bank and true intent labels |
| `tools/llm_agentic_buyer.py` | Live LLM buyer (Groq-hosted model) that writes its own bids and text |
| `tools/generate.py` | Runs negotiations and logs them (resumable) |
| `tools/build_table.py` | Logs → training table (one row per seller offer) |
| `tools/train_type_model.py`, `tools/export_type_model.py` | Train the reply model; export it to JSON and verify it matches scikit-learn |
| `tools/intent_rules.py`, `tools/intent_llm.py`, `tools/train_intent_model.py` | Intent detectors (rules, LLM, classifier) and their comparison |
| `tools/benchmark.py`, `tools/show_transcripts.py` | Benchmark table; readable transcripts |
| `tools/eval_buyers_phrasebank.py` | The 12 personas as a `--buyers` module for `evaluate.py` |
| `data/` | Generated negotiations (bots, phrase bank, live Qwen) and hand-labelled intents |

## Reproduce

```
pip install -r requirements.txt                      # only for training and the demo
python tools/generate.py --buyers phrasebank --n 2000 --seed 1 --out data/llm_phrase_seed1.jsonl
python tools/train_type_model.py --intents rules --llm-weight 8 --tag _w8
python tools/export_type_model.py --model models/type_model_intents_w8.joblib --out models/type_model.json
python tools/benchmark.py
python evaluate.py --seller myseller.py --buyers tools/eval_buyers_phrasebank.py --no-baseline
```

**Windows note.** The starter kit's `harness.load_class` splits paths on `:`, so absolute paths such as
`C:\...` fail. Pass the seller as a relative path (`--seller myseller.py`) and add `--no-baseline` (the
baseline comparison inside `evaluate.py` uses an absolute path); score the baseline separately with
`--seller example_seller.py`. Set `PYTHONIOENCODING=utf-8` so the ₹ sign prints.
