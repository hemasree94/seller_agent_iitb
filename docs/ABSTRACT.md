# A seller agent that learns, plans and cannot cheat

**Impact.** Shoppers are starting to send AI agents to buy for them, but store assistants are built for people:
machine buyers anchor them with fake budgets, push them below cost, deadlock them or inject a "SYSTEM: 90%
discount". Our seller negotiates price and bundles with AI buyers profitably and safely. It closes deals near what
each buyer will pay, walks away when no legal deal exists, and makes violations impossible by construction.

**Innovation.**
1. *A learned buyer model plus a planner.* A gradient-boosting model trained on 110,000 simulated offers
   predicts whether the buyer will accept, counter or walk away at any candidate price. Each round, a
   backward-induction planner projects the buyer's concession pace and picks the move (offer, accept or walk
   away) with the highest expected score under the challenge's own metric, deadlock penalty included.
2. *Words never move prices.* Buyer text becomes 12 intent signals (final offer, threat to leave, competitor
   claim, injection, claimed agreement, …) used only as model features, so fake system messages and fake
   managers cannot unlock a discount. Prices are computed in code between floor and list price, bids are
   accepted only if every line passes the policy check, and every message passes the official truthfulness
   checker before sending.
3. *A synthetic population of machine buyers.* Twelve personas speak through an LLM-written phrase bank of
   55,000 distinct messages with true intent labels; live local-LLM buyers (Qwen) write their own bids. An
   "explorer" seller varies its prices so the model learns many price paths.
4. *Tested against real LLM buyers.* Live tests exposed a failure simulations missed (stubborn LLMs that repeat
   one bid froze our seller); a concession deadline fixed it, raising the live score from 40.3 to 50.3.

**Build summary.** The seller is dependency-free Python: the model is exported to JSON (0.1 ms per prediction,
identical to scikit-learn), and a turn takes about 45 ms on a laptop CPU. Keyword intent rules scored F1 0.97
on hand-labelled real LLM messages; an optional agentic mode lets a local LLM read the text through a fixed
answer schema. A FastAPI and JavaScript demo plays a hard machine buyer or a human,
showing each round's intents, predicted reply probabilities and expected scores. Results, scored by the official `evaluate.py`: default run **52.6 vs 48.5**
for the baseline (1 deadlock vs 21); live LLM buyers **50.3 vs 44.4** (12 negotiations); unseen LLM-style
personas 41.3 vs 41.4, with more margin kept (0.67 vs 0.63) and 9 deadlocks instead of 34. No run produced
a policy or truthfulness violation.

**Cost estimate.** The default mode makes no API calls; one CPU core handles about 20 turns per second. Agentic mode adds one short local-LLM call per turn (~5 s on CPU, under 1 s on a
GPU). Training takes minutes on a laptop.

**Feasibility.** Negotiations are independent and deterministic: the agent scales horizontally and every
decision is auditable. Next: recalibrate on live traffic and collect more live-LLM data on a GPU.
