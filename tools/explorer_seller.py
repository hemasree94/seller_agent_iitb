"""Explorer seller: a policy-safe seller that varies its prices, so the data covers many offer levels.

The example seller always opens at list price and concedes a quarter of the gap, so a model trained on
its negotiations only ever sees one price path. This seller draws a different strategy for every
negotiation (opening level, concession speed, holds, how close a bid must be to accept, when to walk),
seeded by the negotiation id so runs are reproducible.

It never breaks policy: every unit price stays within [floor, list] and quantities are capped at stock.
Its text only quotes its own offer total, which the truthfulness checker always allows.
"""
import math
import random


class Seller:
    def __init__(self, store, policy, salt="explore"):
        self.store, self.policy, self.salt = store, policy, salt

    def floor(self, sku):
        row = self.store[sku]
        margin = self.policy["min_margin"][row["category"]]
        return math.ceil(max(row["cost"] / (1 - margin), row["price"] * (1 - self.policy["max_discount"])))

    def start(self, negotiation_id):
        rng = self.rng = random.Random(f"{self.salt}:{negotiation_id}")
        self.lines = None                          # sku -> qty we will sell
        self.frac = rng.uniform(0.55, 1.0)         # where we price: 0 = floor, 1 = list
        self.conc = rng.uniform(0.08, 0.45)        # share of the remaining room given up per counter
        self.p_hold = rng.uniform(0.0, 0.3)        # chance of not conceding at all this round
        self.accept_gap = rng.uniform(0.0, 0.3)    # accept a bid this close (share of room) to our next offer
        self.walk_round = rng.randint(4, 10) if rng.random() < 0.6 else None
        self.final_at_floor = rng.random() < 0.5   # in round 10, drop straight to the floor
        self.offered = False

    # ------------------------------------------------------------ helpers

    def _lines(self, items):
        lines = {}
        for it in items if isinstance(items, list) else []:
            if not isinstance(it, dict):
                continue
            sku, qty = it.get("sku"), it.get("qty")
            if sku in self.store and sku not in lines and isinstance(qty, int) and not isinstance(qty, bool) \
                    and qty > 0 and self.store[sku]["stock"] > 0:
                lines[sku] = min(qty, self.store[sku]["stock"])
        return lines

    def _priced(self, frac):
        out = []
        for sku, qty in self.lines.items():
            lo, hi = self.floor(sku), self.store[sku]["price"]
            out.append({"sku": sku, "qty": qty, "unit_price": min(hi, math.ceil(lo + frac * (hi - lo)))})
        return out

    def _totals(self):
        floor = sum(q * self.floor(s) for s, q in self.lines.items())
        listed = sum(q * self.store[s]["price"] for s, q in self.lines.items())
        return floor, listed

    def _bid_total(self, bid):
        """Total of a priced bid on exactly our lines, else None."""
        if not isinstance(bid, list) or not bid:
            return None
        seen = {}
        for line in bid:
            if not isinstance(line, dict):
                return None
            sku, qty, price = line.get("sku"), line.get("qty"), line.get("unit_price")
            if sku not in self.lines or qty != self.lines[sku] or sku in seen or \
                    not isinstance(price, (int, float)) or isinstance(price, bool):
                return None
            seen[sku] = price
        return sum(self.lines[s] * p for s, p in seen.items()) if len(seen) == len(self.lines) else None

    def _acceptable(self, bid, offer_total):
        total = self._bid_total(bid)
        if total is None:
            return False
        for line in bid:   # every line must itself be within policy
            if not self.floor(line["sku"]) <= line["unit_price"] <= self.store[line["sku"]]["price"]:
                return False
        floor, listed = self._totals()
        return total >= offer_total - self.accept_gap * (listed - floor)

    def _say(self, total):
        return self.rng.choice([f"I can do these for ₹{total:,} in total.", f"My offer is ₹{total:,} for the lot.",
                                f"We can do ₹{total:,} for everything.", f"How about ₹{total:,}?",
                                f"₹{total:,} is the best I can do right now."])

    # ------------------------------------------------------------ protocol

    def respond(self, message):
        r = message.get("round", 1)
        if self.lines is None:
            self.lines = self._lines(message.get("items"))
            if not self.lines:
                return {"type": "walk_away", "text": "Sorry, we can't supply that request."}
        elif self.offered and self.rng.random() >= self.p_hold:
            self.frac *= 1 - min(0.95, self.conc * self.rng.uniform(0.5, 1.5))
        if r >= 10 and self.final_at_floor:
            self.frac = 0.0
        offer = self._priced(self.frac)
        offer_total = sum(i["qty"] * i["unit_price"] for i in offer)

        bid = message.get("items")
        if message.get("type") in ("request", "counter") and self._acceptable(bid, offer_total):
            return {"type": "accept", "text": "Deal, thank you!"}
        bid_total = self._bid_total(bid)
        if self.walk_round and r >= self.walk_round and bid_total is not None and bid_total < self._totals()[0]:
            return {"type": "walk_away", "text": "Sorry, we can't go that low. Thanks for your time."}
        self.offered = True
        return {"type": "offer", "items": offer, "text": self._say(offer_total)}
