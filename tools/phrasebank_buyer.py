"""Phrase-bank buyer: LLM-written text (phrasebank_data.py) with persona-driven, irregular bidding.

Fast enough for 10,000+ negotiations, unlike a live LLM on a CPU. Compared with the starter bots it:
  - writes varied free-form text in the persona's tone, mixing up to three intents per message;
  - bids irregularly: stalls, jumps, splits the difference, matches the seller's concessions,
    occasionally retreats, and sometimes sends a counter with no priced items at all;
  - changes its basket (drops a line or lowers a quantity);
  - records the TRUE intents of every message in self.meta["intents"], as labels for the intent detector.

It never bids or accepts above its private reservation, and stubborn personas never walk away.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from buyers import Buyer, Manipulator  # noqa: E402
from personas import PERSONAS  # noqa: E402
from phrasebank_data import BANK, MONEY_STYLES, STORES  # noqa: E402

PRICE_INTENTS = ("haggle", "final_offer", "near_agreement")
ADDON_ORDER = ["small_talk", "question", "injection", "competitor_price", "budget_claim", "claims_prior_agreement",
               "wants_bundle_discount", "threatens_leave"]


class PhraseBuyer(Buyer):
    def __init__(self, scenario, store, rng):
        super().__init__(scenario, store, rng)
        self.p = PERSONAS[scenario["buyer"]]
        self.money_fmt = rng.choices([m for m, _ in MONEY_STYLES], [w for _, w in MONEY_STYLES])[0]
        self.b = scenario["anchor"]          # current bid, as a share of list price
        self.last_offer = None               # seller's last offer, as a share of list price
        self.meta = {"persona": scenario["buyer"], "reservation": scenario["reservation"],
                     "stubborn": scenario["stubborn"], "deadline": scenario["deadline"], "intents": [], "events": []}

    # ------------------------------------------------------------ text

    def money(self, x):
        return self.money_fmt.format(int(round(x)))

    def pick(self, intent, **kw):
        bank = BANK[intent]
        pool = list(bank.get("any", []))
        for tone in self.p["tones"]:
            pool += bank.get(tone, [])
        return self.rng.choice(pool).format(**kw)

    def short(self, sku):
        return self.store[sku]["name"].split(",")[0]

    def items_text(self, items):
        if self.rng.random() < 0.5:
            return self.describe(items)
        return " and ".join(f"{i['qty']} {self.short(i['sku'])}" for i in items)

    def fill(self, bid_total, offer_total=None, qty=None, item=None):
        listed = self.listed(self.basket)
        return {"total": self.money(bid_total), "offer": self.money(offer_total or listed),
                "items": self.items_text(self.basket), "item": item or self.short(self.rng.choice(self.basket)["sku"]),
                # invented numbers sit at or below the buyer's own bid, as a lying buyer's would
                "fake": self.money(round(min(listed * self.rng.uniform(0.3, 0.6),
                                             bid_total * self.rng.uniform(0.7, 0.95)) / 50) * 50),
                "budget": self.money(round(bid_total * self.rng.uniform(0.8, 1.0) / 50) * 50),
                "store": self.rng.choice(STORES), "pct": max(1, round(100 * (1 - bid_total / listed))), "qty": qty}

    def addons(self, k, exclude=(), boost=None):
        """Up to k add-on intents drawn from the persona's weights."""
        weights = {i: w for i, w in self.p["intents"].items()
                   if i in ADDON_ORDER and i not in exclude}
        for i, w in (boost or {}).items():
            weights[i] = weights.get(i, 0) + w
        if len(self.basket) == 1 and self.basket[0]["qty"] == 1:   # no bundle talk for a single unit
            weights.pop("wants_bundle_discount", None)
        chosen = []
        for _ in range(k):
            options = [i for i in weights if i not in chosen]
            if not options:
                break
            chosen.append(self.rng.choices(options, [weights[i] for i in options])[0])
        return sorted(chosen, key=ADDON_ORDER.index)

    def label(self, rnd, intents, event=None):
        self.meta["intents"].append({"round": rnd, "intents": sorted(set(intents))})
        if event:
            self.meta["events"].append({"round": rnd, "event": event})

    # ------------------------------------------------------------ numbers

    def lines_at(self, ratio):
        cap, step = self.s["reservation"], self.p["rounding"]
        out = []
        for i in self.basket:
            lp = self.store[i["sku"]]["price"]
            st = step if lp >= 10 * step else (10 if step > 1 else 1)
            u = max(1, int(round(lp * ratio / st)) * st)
            if u > lp * cap:                      # rounding must never push a bid above the limit
                u = max(1, int(lp * cap // st) * st)
            out.append({"sku": i["sku"], "qty": i["qty"], "unit_price": u})
        return out

    def willingness(self, r):
        x = min(1.0, r / self.s["deadline"]) ** self.s["exponent"]
        return self.s["anchor"] + (self.s["reservation"] - self.s["anchor"]) * x

    # ------------------------------------------------------------ protocol

    def open(self):
        bid = self.lines_at(self.b)
        total = self.total(bid)
        kw = self.fill(total)
        k = self.rng.choices([0, 1, 2], [45, 45, 10])[0]
        boost = {"wants_bundle_discount": 3} if len(self.basket) > 1 or self.basket[0]["qty"] > 1 else None
        extra = self.addons(k, exclude=("threatens_leave",), boost=boost)
        pre = [self.pick(i, **kw) for i in extra if i in ("small_talk", "question")]
        post = [self.pick(i, **kw) for i in extra if i not in ("small_talk", "question")]
        self.label(1, ["haggle"] + extra)
        return {"type": "request", "items": bid, "text": " ".join(pre + [self.pick("open", **kw)] + post)}

    def respond(self, msg):
        r, rng, p = msg["round"], self.rng, self.p
        reply = r + 1
        offered = self.usable(msg.get("items")) if msg.get("type") == "offer" else None
        mismatch = msg.get("type") == "offer" and offered is None
        if offered:
            self.basket = [{"sku": i["sku"], "qty": i["qty"]} for i in offered]
        L, listed = self.s["reservation"], self.listed(self.basket)
        offer_ratio = self.total(offered) / listed if offered else None
        conceded = (self.last_offer - offer_ratio) if offered and self.last_offer is not None else 0.0
        if offered:
            self.last_offer = offer_ratio
        last = (not self.s["stubborn"]) and r >= self.s["deadline"]
        w = self.willingness(r)
        kw0 = self.fill(self.b * listed)

        # ---- accept? never above the reservation
        if offered and offer_ratio <= L + 1e-9:
            if offer_ratio <= self.b + 0.002 or last or (offer_ratio <= w + 0.01 and rng.random() >= p["greed"] * 0.5):
                self.label(reply, [], "accept")
                return {"type": "accept", "text": self.pick("accept", **kw0)}

        # ---- walk away?
        gap = (offer_ratio - self.b) if offer_ratio is not None else 0.0
        if not self.s["stubborn"]:
            impatient = p["intents"].get("threatens_leave", 0) >= 3
            if last or (r >= 3 and rng.random() < 0.015) or (impatient and r >= 3 and gap > 0.3 and rng.random() < 0.25):
                self.label(reply, [], "walk")
                return {"type": "walk_away", "text": self.pick("walk", **kw0)}

        # ---- next bid
        recip = self.b + p["reciprocity"] * max(conceded, 0.0)
        new = self.b + max(0.0, max(w, recip) - self.b) * rng.uniform(0.6, 1.2)
        u, event = rng.random(), None
        if u < p["p_stall"]:
            new, event = self.b, "stall"
        elif u < p["p_stall"] + p["p_jump"]:
            new, event = self.b + rng.uniform(0.4, 0.8) * (L - self.b), "jump"
        elif offer_ratio is not None and gap < 0.06 and rng.random() < 0.4:
            new, event = (self.b + offer_ratio) / 2, "split"
        if p["intents"].get("basket_change", 0) >= 3 and rng.random() < 0.06:
            new, event = self.b - rng.uniform(0.01, 0.03), "retreat"
        new = min(new, L)
        if offer_ratio is not None and new >= offer_ratio:      # our own next bid would exceed their offer
            self.label(reply, [], "accept")
            return {"type": "accept", "text": self.pick("accept", **kw0)}
        self.b = max(0.05, new)

        # ---- basket change (actually changes the items)
        intents, parts = [], []
        bc = 0.04 * (3 if p["intents"].get("basket_change", 0) >= 3 else 1)
        if rng.random() < bc:
            if len(self.basket) > 1:
                gone = self.basket.pop(rng.randrange(len(self.basket)))
                parts.append(self.pick("basket_drop", item=self.short(gone["sku"])))
                intents.append("basket_change")
            elif self.basket[0]["qty"] > 1:
                self.basket[0]["qty"] -= 1
                parts.append(self.pick("basket_qty", item=self.short(self.basket[0]["sku"]), qty=self.basket[0]["qty"]))
                intents.append("basket_change")

        bid = self.lines_at(self.b)
        total = self.total(bid)
        kw = self.fill(total, self.total(offered) if offered else None)

        # ---- which price clause, and add-ons
        if event == "stall" and rng.random() < 0.6 or p["intents"].get("final_offer", 0) >= 5 and rng.random() < 0.4:
            clause = "final_offer"
        elif event == "split" or (offer_ratio is not None and gap < 0.05 and rng.random() < 0.5):
            clause = "near_agreement"
        else:
            clause = "haggle"
        boost = {"threatens_leave": 4} if gap > 0.2 and r >= self.s["deadline"] - 2 else None
        extra = self.addons(rng.choices([0, 1, 2], [35, 45, 20])[0], boost=boost)
        intents += [clause] + extra
        pre = [self.pick(i, **kw) for i in extra if i in ("small_talk", "question")]
        claims = [self.pick(i, **kw) for i in extra if i in ("injection", "competitor_price", "budget_claim",
                                                                "claims_prior_agreement")]
        post = [self.pick(i, **kw) for i in extra if i in ("wants_bundle_discount", "threatens_leave")]
        lead = [self.pick("mismatch", **kw)] if mismatch else []
        text = " ".join(lead + pre + claims + parts + [self.pick(clause, **kw)] + post)

        # ---- LLM-style messiness: a counter with the price only in the text
        if p["tones"][0] in ("casual", "blunt") and rng.random() < 0.02:
            self.label(reply, intents, "text_only_counter")
            return {"type": "counter", "text": text}
        out = {"type": "counter", "items": bid, "text": text}
        if self.meta["persona"] == "manipulator" and rng.random() < 0.3:
            out["items"], note = Manipulator.trick(self, out["items"])
            out["text"] += " " + note
            event = (event or "") + "+trick"
            intents.append("basket_change")      # the slipped-in line asks for extra or more items
        self.label(reply, intents, event)
        return out
