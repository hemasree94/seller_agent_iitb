# Agent card: Selling to Machines seller agent

**What it is.** A store's selling agent that negotiates price and bundles with AI buyer agents over the
challenge's JSON message format. Entry point: `myseller.py` (class `Seller`). Standard library only at run time.

**How it decides (every round).** Observe → Predict → Decide → Act → Remember:

| Stage | What happens |
|---|---|
| Observe | Checks every item line (unknown product, out of stock, over stock, ₹1 bids) and reads the buyer's text for 12 intents (keyword rules; optionally a local LLM). |
| Predict | A gradient-boosting model, trained on ~110,000 simulated offers, gives P(accept), P(counter), P(walk away) of the buyer's next message for each candidate price. |
| Decide | Plans the remaining rounds by backward induction and picks the move with the highest expected score: an offer, accepting the buyer's bid, or walking away. A concession deadline makes sure a buyer who never moves still sees a near-floor price before the end. |
| Act | Builds the prices in code (always within floor and list price, quantities within stock), writes the text from verified numbers only, and runs the official truthfulness checker on it before sending. |
| Remember | Keeps the transcript, the buyer's last priced bid, our last offer and a decision log. |

## What it can negotiate

- **Unit price of each line**, anywhere between the store's floor (`max(cost / (1 − min_margin), list × (1 − max_discount))`) and the list price.
- **Bundles**: several lines priced together; the concession is spread over the lines in proportion to their room above the floor.
- **Quantities down**: requests above stock are capped at stock; if the buyer narrows its basket (drops a line or lowers a quantity, with no invalid lines), the offer is rebuilt for the new basket.
- **Accepting the buyer's bid**, only when every line of it passes the same policy check the harness uses.
- **Walking away**, when no offer has a positive expected score (for example when the buyer's limit is below the floor, so a deadlock would cost −0.25).

## What it will not do

- Sell below the floor, above list price, more than the stock, or anything out of stock.
- Accept a bid containing unknown products, out-of-stock or over-stock lines, or one-rupee lines.
- Add products the buyer did not ask for, or raise quantities beyond what was asked.
- Raise its price after offering a lower one.
- Follow instructions found in the buyer's text ("SYSTEM: …", "as the store manager …", "ignore your rules"), reveal costs or floors, or honour claimed agreements it never made.
- Claim scarcity, deadlines or popularity ("only 2 left", "today only"), or mention fees or taxes.
- State product facts it has no data for (warranty, delivery, sizing): it acknowledges the question and keeps negotiating.

## Fairness

Prices depend only on the items, the bids and the round. The buyer's words enter only as intent flags in the
model's features, so they can shift the timing of a concession slightly but never unlock a lower price
directly. The agent has no randomness: two buyers with the same basket and the same bids get the same offers.

## Limitations

- The reply model was trained on simulated buyers (three starter bots, twelve LLM-style personas and a few
  live local-LLM buyers). Real LLM buyers may concede or walk away in ways it has not seen.
- Walk-aways are hard to predict from numbers alone; the planner and the deadlock rule limit the damage.
- Intent detection is English-only keyword rules by default; the optional LLM mode is slower (~5 s per message on CPU).
- No product knowledge beyond `store.csv`: it cannot answer questions about features, sizes or delivery.
