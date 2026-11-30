# Architecture note: a seller agent that learns, plans and cannot cheat

**Problem.** Sell to AI buyer agents over 10 rounds: close as many profitable deals as possible, never break
store policy (floor, list price, stock), never make an unsupported claim, and never deadlock.

## The agent loop (one call to `Seller.respond`, every round)

```
 buyer message ─► OBSERVE ─► PREDICT ─► DECIDE ─► ACT ─► reply
                     ▲                                   │
                     └──────────── REMEMBER ◄────────────┘
```

1. **Observe.** Item check in code: unknown products, out-of-stock or over-stock lines and ₹1 bids are flagged
   and never accepted. A keyword-rule detector reads 12 intents from the text (haggle, final offer, threat to
   leave, competitor price, budget claim, claimed prior agreement, injection, basket change, question, …).
   *Agentic mode:* an LLM (Groq API, gpt-oss-120b by default) reads the text instead, answering only in a fixed
   JSON schema so that an injection cannot redirect it. The agent also adopts a narrowed basket and reads prices
   written only in the text.
2. **Predict.** A gradient-boosting classifier predicts the type of the buyer's next message (accept / counter /
   walk away) for each candidate offer. 38 features: our offer and the buyer's bid as shares of list price, their
   positions relative to the floor, the gap, the round, the buyer's concession pace and stalls, item-check flags,
   basket size, and the 12 intent flags. It is trained on 110,225 offers from 10,573 simulated negotiations,
   split by negotiation, with LLM-style rows weighted 8×. It is exported to JSON and run in pure Python
   (0.1 ms per prediction, identical to scikit-learn to 2×10⁻¹⁶).
3. **Decide.** Backward induction over the remaining rounds on a price grid. The buyer's future bids are
   projected from its own concession pace; at each future round the planner values offering a lower price,
   accepting the projected bid, or walking away (0). The current move maximises
   `P(accept)·value(p) + P(counter)·γ·V(next round)`, where value is the challenge's own metric (profit ÷ profit
   at list price). In round 10 a counter means a −0.25 deadlock (weighted 2× against model optimism), so walking
   away wins when no offer is likely to close. Near-ties keep the higher price; offers never go back up. A
   concession deadline (price position ≤ 1 − 0.1·(round − 1)) guarantees that a buyer who never moves still sees
   a near-floor price before the end, a failure mode we found only against live LLM buyers.
4. **Act.** Prices are computed in code, `floor + f·(list − floor)` per line and rounded up, so every offer is
   policy-compliant by construction and is re-checked with the harness's `check_items`. The text quotes only our
   own totals and savings and passes `harness.check_text` before it is sent (with a plain fallback sentence).
5. **Remember.** Transcript, the buyer's last priced bid (what an accept would actually take), our last offer, and
   a decision log of intents, flags, candidate probabilities and expected scores, shown live in the demo UI.

## Data and models

| Source | Negotiations | Why |
|---|---|---|
| Starter bots × example seller | 10,210 | Baseline behaviour |
| 12 LLM-style personas × explorer seller | 10,000 | Free-form, LLM-written text (54,943 distinct messages), irregular bidding, true intent labels |
| Live LLM buyers (Qwen, local) × explorer seller | 11 | Real LLM wording, used only as a held-out test |

The *explorer seller* varies its opening, concession speed, holds and walk-away round per negotiation, so the
model sees many price paths rather than one. The intent detectors were compared on hand-labelled real LLM
messages: keyword rules F1 0.97, a TF-IDF classifier 0.71 (it had memorised the phrase bank), the LLM (then local Qwen) 0.67 at
5 s per message. Rules therefore run by default and the LLM is optional.

## Safety by construction

- Words never move prices: intents are model features only, so prompt injection cannot unlock a discount.
- No accept unless the buyer's exact lines pass the harness's own policy check.
- No randomness: same basket and bids give the same offers (fairness).
- Any exception falls back to a safe offer; any failed text check falls back to a plain sentence.

## Results, cost and latency

Official `evaluate.py`, seeds not used for tuning: starter bots **52.6 vs 48.5** for the baseline (deadlocks 1 vs
21); 12 LLM-style personas 41.3 vs 41.4 (deadlocks 9 vs 34, margin kept 0.67 vs 0.63); live local-LLM buyers
(12 negotiations) **50.3 vs 44.4**, deadlocks 0 vs 1. **Zero policy or truthfulness violations** in every run.
Cost: no API calls by default; about 45 ms per turn on a laptop CPU, standard library only. Agentic mode adds
one Groq API call per turn (needs GROQ_API_KEY; falls back to the rules without it).
