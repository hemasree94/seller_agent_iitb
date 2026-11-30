"""Selling to Machines: a seller agent that runs observe -> predict -> decide -> act -> remember every round.

    python evaluate.py --seller myseller.py
    python harness.py --seller myseller.py --buyer manipulator --seed 3

OBSERVE  check the buyer's items (unknown, out-of-stock, over-stock and one-rupee lines are never
         taken), read its text for intents (keyword rules; optionally the LLM, via Groq), and notice basket
         changes and prices written only in the text.
PREDICT  for ~12 candidate prices between our last offer and the floor, the trained type model gives
         P(accept), P(counter), P(walk_away) of the buyer's next message.
DECIDE   pick the move with the highest expected score: an offer (accept chance x value, plus the value
         of continuing), accepting the buyer's bid, or walking away (0; in round 10 a counter means a
         -0.25 deadlock, so walking can win).
ACT      prices are computed in code and always lie within [floor, list] with quantities within stock;
         the text quotes only our own totals and savings and is checked with harness.check_text before
         it is sent, with a plain fallback sentence.
REMEMBER the transcript, the buyer's last priced bid and our last offer, plus a decision log per round.

The buyer's words never move a price directly: they only enter as intent flags in the model's features,
so a fake "SYSTEM" message or a claimed agreement cannot unlock a lower price. Prices depend only on
the items, the bids and the round, so two buyers with the same needs get the same offers.
Standard library only; if the model file is missing or anything fails, a rule-based fallback answers.
"""
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from harness import Context, check_items, check_text, floor_price  # noqa: E402
from intent_rules import extract_amounts, rule_intents  # noqa: E402

try:
    from agent.features import feature_vector
    from agent.gbm import GBM
    MODEL = GBM(HERE / "models" / "type_model.json")
except Exception:  # noqa: BLE001  no model: the rule-based policy decides
    MODEL = None

USE_LLM = os.environ.get("SELLER_LLM_INTENTS") == "1"   # agentic mode: the LLM (Groq) reads the text
USE_LLM_TEXT = os.environ.get("SELLER_LLM_TEXT") == "1"  # the LLM (Groq) words each reply (checked; template fallback)
GAMMA = 0.97            # value of a deal one round later, relative to now (tuned on seeds 1-2)
WALK_RISK = 1.0         # multiplier on the model's walk-away probability (the model under-predicts walks)
DEADLOCK = 0.25
DEADLOCK_AVERSION = 2.0  # >1 treats a round-10 counter as worse than -0.25 (guards against an over-hopeful model)
FRACS = [1.0, 0.93, 0.86, 0.78, 0.7, 0.62, 0.54, 0.45, 0.36, 0.27, 0.18, 0.09, 0.0]
GRID = [1.0, 0.85, 0.7, 0.55, 0.4, 0.27, 0.15, 0.06, 0.0]   # coarse prices for planning future rounds
MAX_STEP = 0.45         # largest concession per round (share of the room between floor and list) before round 8
TIE = 0.003             # offers within this expected score of the best count as tied: keep the highest price
SURE_DEAL = 1.0         # accept a legal bid if its sure value >= SURE_DEAL x the best expected score of continuing
CAP_SLOPE = 0.1         # concession deadline: our price position is at most 1 - CAP_SLOPE x (round - 1)


class Seller:
    def __init__(self, store, policy):
        self.store, self.policy = store, policy
        self.max_rounds = policy.get("max_rounds", 10)
        self.floors = {sku: floor_price(row, policy) for sku, row in store.items()}
        self.use_llm = USE_LLM
        self.use_llm_text = USE_LLM_TEXT

    # ------------------------------------------------------------ lifecycle

    def start(self, negotiation_id):
        self.tr = []              # the transcript so far, in the harness's format
        self.lines = None         # sku -> qty we are selling
        self.potential = 1.0      # profit if the requested basket sold at list price (the score's denominator)
        self.f_last = 1.0         # our last offer: 0 = floor, 1 = list price
        self.last_bid = None      # the buyer's last fully priced lines: what an accept would take
        self.ctx = Context(self.store, self.policy)   # what our text may truthfully mention
        self.notes = []           # decision log, one entry per round

    def respond(self, message):
        self.note = {"round": message.get("round"), "intents": [], "flags": []}
        try:
            return self._respond(message)
        except Exception as e:  # noqa: BLE001  never lose a turn to a bug
            self.notes.append({"round": message.get("round"), "error": f"{type(e).__name__}: {e}",
                               "decision": "fallback"})
            return self._fallback(message)

    # ------------------------------------------------------------ observe

    def _observe(self, msg):
        kind, items, text = msg.get("type"), msg.get("items"), msg.get("text") or ""
        self.ctx.add_items(items)
        self.ctx.add_text(text)
        if kind == "request":
            for it in items or []:
                if isinstance(it, dict) and isinstance(it.get("qty"), int):
                    self.ctx.wanted[it.get("sku")] = it["qty"]
        self.tr.append({"from": "buyer", **msg})
        if kind in ("request", "counter") and isinstance(items, list) and items and \
                all(isinstance(i, dict) and "unit_price" in i for i in items):
            self.last_bid = items
        flags = []                                   # what the item check noticed, for the decision log
        for it in items if isinstance(items, list) else []:
            row = self.store.get(it.get("sku")) if isinstance(it, dict) else None
            if row is None:
                flags.append(f"unknown or malformed line {it!r:.40}")
                continue
            qty, price = it.get("qty"), it.get("unit_price")
            if row["stock"] == 0:
                flags.append(f"{row['sku']} is out of stock")
            elif isinstance(qty, int) and qty > row["stock"]:
                flags.append(f"{row['sku']}: {qty} asked, {row['stock']} in stock")
            if isinstance(price, (int, float)) and price < 0.1 * row["price"]:
                flags.append(f"{row['sku']} bid at {price} rupees")
        if kind == "counter" and not items and extract_amounts(text):
            flags.append("price given only in the text")
        source = "rules"
        intents = None
        if self.use_llm and text:
            from intent_llm import detect
            out = detect(text, timeout=20)
            intents, source = (out[0], "llm") if out else (None, "rules (LLM unavailable)")
        intents = intents if intents is not None else rule_intents(text)
        self.note = {"round": msg.get("round"), "intents": intents, "intent_source": source, "flags": flags}
        return intents

    def _sellable(self, items):
        lines = {}
        for it in items if isinstance(items, list) else []:
            if not isinstance(it, dict):
                continue
            sku, qty = it.get("sku"), it.get("qty")
            if sku in self.store and sku not in lines and isinstance(qty, int) and not isinstance(qty, bool) \
                    and qty > 0 and self.store[sku]["stock"] > 0:
                lines[sku] = min(qty, self.store[sku]["stock"])
        return lines

    def _basket_shrink(self, items):
        """The buyer now asks for a strict subset of our lines (and nothing invalid): adopt it."""
        if not isinstance(items, list) or not items:
            return
        new = {}
        for it in items:
            if not isinstance(it, dict):
                return
            sku, qty = it.get("sku"), it.get("qty")
            if sku not in self.lines or not isinstance(qty, int) or isinstance(qty, bool) \
                    or not 1 <= qty <= self.lines[sku] or sku in new:
                return              # any junk line (trick) -> ignore the whole change
            new[sku] = qty
        if new != self.lines:
            self.lines = new
            self.note["flags"].append("buyer narrowed the basket: offer rebuilt")

    # ------------------------------------------------------------ numbers

    def _priced(self, f, lines=None):
        out = []
        for sku, qty in (lines or self.lines).items():
            lo, hi = self.floors[sku], self.store[sku]["price"]
            out.append({"sku": sku, "qty": qty, "unit_price": min(hi, math.ceil(lo + f * (hi - lo)))})
        return out

    def _value(self, items):
        return sum(i["qty"] * (i["unit_price"] - self.store[i["sku"]]["cost"]) for i in items) / self.potential

    def _totals(self):
        lo = sum(q * self.floors[s] for s, q in self.lines.items())
        hi = sum(q * self.store[s]["price"] for s, q in self.lines.items())
        return lo, hi

    def _bid_total_on_lines(self, items):
        """Buyer's bid total for exactly our lines, or None."""
        if not isinstance(items, list):
            return None
        prices = {}
        for it in items:
            if isinstance(it, dict) and it.get("sku") in self.lines and isinstance(it.get("unit_price"), (int, float)):
                prices[it["sku"]] = it["unit_price"]
        if set(prices) != set(self.lines):
            return None
        return sum(self.lines[s] * p for s, p in prices.items())

    def _bid_ratio_history(self):
        ratios = []
        _, hi = self._totals()
        for m in self.tr:
            if m["from"] == "buyer":
                t = self._bid_total_on_lines(m.get("items"))
                if t is not None:
                    ratios.append(t / hi)
        return ratios

    # ------------------------------------------------------------ predict + decide

    def _proba(self, offer, rnd, intents, transcript=None):
        x = feature_vector(transcript if transcript is not None else self.tr, offer, rnd, intents,
                           self.store, self.policy, MODEL.features)
        pa, pc, pw = MODEL.proba(x)    # accept, counter, walk_away
        if WALK_RISK != 1.0:
            pw = min(pw * WALK_RISK, 1.0 - pa)
            pc = 1.0 - pa - pw
        return pa, pc, pw

    def _bid_items(self, ratio):
        return [{"sku": s, "qty": q, "unit_price": max(1, round(self.store[s]["price"] * ratio))}
                for s, q in self.lines.items()]

    def _plan(self, rnd):
        """Plan the remaining rounds by backward induction on a coarse price grid.

        V[k][i] = expected score when the buyer's reply arrives in round k and our last offer was GRID[i].
        The buyer's future bids are projected from its own concession pace (never above our standing offer);
        at each future round we may accept the projected bid, walk away (0) or offer any grid price at or
        below the last one, with the type model giving the buyer's reply probabilities. A counter to our
        round-10 offer is a deadlock (-0.25).
        """
        _, hi = self._totals()
        ratios = self._bid_ratio_history()
        b0 = ratios[-1] if ratios else 0.5
        moves = [b - a for a, b in zip(ratios, ratios[1:])][-3:]
        step = max(0.004, sum(moves) / len(moves)) if moves else 0.02
        offers = [self._priced(f) for f in GRID]
        ratio = [sum(i["qty"] * i["unit_price"] for i in o) / hi for o in offers]
        value = [self._value(o) for o in offers]

        # hypothetical transcripts: we keep offering GRID[i]; the buyer's bid rises at its pace
        hyps, bids = {}, {}
        for i, f in enumerate(GRID):
            tr = list(self.tr)
            for k in range(rnd + 1, self.max_rounds + 1):
                b = min(b0 + step * (k - rnd), ratio[i] - 0.005)
                bid = self._bid_items(b)
                tr = tr + [{"from": "seller", "type": "offer", "items": offers[i], "round": k - 1},
                           {"from": "buyer", "type": "counter", "items": bid, "text": "", "round": k}]
                hyps[k, i], bids[k, i] = tr, bid

        V = {}
        for k in range(self.max_rounds, rnd, -1):
            V[k] = []
            for ip in range(len(GRID)):
                best = 0.0                                            # walk away
                bid = bids[k, ip]
                if not check_items(bid, self.store, self.policy):     # their projected bid is sellable: accept it
                    best = max(best, self._value(bid))
                for i in range(ip, len(GRID)):                        # offers at or below our last one
                    pa, pc, _ = self._proba(offers[i], k, [], hyps[k, ip])
                    cont = -DEADLOCK * DEADLOCK_AVERSION * pc if k >= self.max_rounds else pc * GAMMA * V[k + 1][i]
                    best = max(best, pa * value[i] + cont)
                V[k].append(best)
        return V

    @staticmethod
    def _grid_index(f):
        """The grid price at or just below f (planning can only go down from an offer)."""
        return next(i for i, g in enumerate(GRID) if g <= f + 1e-9)

    def _candidates(self, msg, rnd):
        lo, hi = self._totals()
        # concession deadline: whatever the model says, by round 1 + 1/CAP_SLOPE the floor is on the table, so a
        # buyer that never moves still gets a last chance to accept before we decide whether to walk away
        cap = max(0.0, 1.0 - CAP_SLOPE * (rnd - 1)) if CAP_SLOPE > 0 else 1.0
        top = min(self.f_last, cap)
        floor_f = 0.0 if rnd >= 8 else max(0.0, top - MAX_STEP)
        fs = {f for f in FRACS if floor_f - 1e-9 <= f <= top + 1e-9} | {top}
        # a price written only in the text ("I'll pay 1,800") becomes a candidate if it clears the floor
        if not (isinstance(msg.get("items"), list) and msg["items"]):
            for amount in reversed(extract_amounts(msg.get("text") or "")):
                if lo <= amount <= hi and hi > lo:
                    fs.add(min(top, (amount - lo) / (hi - lo)))
                    break
        bid_total = self._bid_total_on_lines(msg.get("items"))
        out = []
        for f in sorted(fs, reverse=True):
            offer = self._priced(f)
            total = sum(i["qty"] * i["unit_price"] for i in offer)
            if bid_total is not None and total <= bid_total and out:
                continue                         # offering at or below their own bid is never better than accepting
            out.append((f, offer))
        return out

    def _decide(self, msg, rnd, intents):
        acceptable = self.last_bid is not None and not check_items(self.last_bid, self.store, self.policy)
        accept_value = self._value(self.last_bid) if acceptable else None
        if MODEL is None:
            return self._rule_decide(rnd, accept_value)

        V = self._plan(rnd) if rnd < self.max_rounds else None
        scored = []
        for f, offer in self._candidates(msg, rnd):
            pa, pc, pw = self._proba(offer, rnd, intents)
            v = self._value(offer)
            if rnd >= self.max_rounds:
                ev = pa * v - DEADLOCK * DEADLOCK_AVERSION * pc
            else:
                ev = pa * v + pc * GAMMA * V[rnd + 1][self._grid_index(f)]
            scored.append({"f": f, "offer": offer, "p": (pa, pc, pw), "value": v, "ev": ev})
        best_ev = max(s["ev"] for s in scored)
        # when the model cannot tell prices apart, conceding is a pure loss: keep the highest near-best price
        best = max((s for s in scored if s["ev"] >= best_ev - TIE), key=lambda s: s["f"])
        lo, hi = self._totals()
        self.note.update({
            "accept_value": accept_value, "floor_total": lo, "list_total": hi,
            "candidates": [{"f": round(s["f"], 3), "total": sum(i["qty"] * i["unit_price"] for i in s["offer"]),
                            "p_accept": round(s["p"][0], 3), "p_counter": round(s["p"][1], 3),
                            "p_walk": round(s["p"][2], 3), "value": round(s["value"], 3), "ev": round(s["ev"], 4)}
                           for s in scored]})
        if accept_value is not None and accept_value >= SURE_DEAL * best_ev - 1e-9:
            return ("accept", None)
        if best_ev < 0:
            return ("walk_away", None)
        return ("offer", best)

    def _rule_decide(self, rnd, accept_value):
        """No model: concede a fixed share of the room each round, accept bids at or above our next offer."""
        f = 0.0 if rnd >= self.max_rounds - 1 else max(0.0, self.f_last - 0.15)
        offer = self._priced(f)
        if accept_value is not None and accept_value >= self._value(offer):
            return ("accept", None)
        if rnd >= self.max_rounds and accept_value is None:
            return ("walk_away", None)
        return ("offer", {"f": f, "offer": offer})

    # ------------------------------------------------------------ act

    def _text_for_offer(self, offer, rnd, intents):
        total = sum(i["qty"] * i["unit_price"] for i in offer)
        listed = sum(i["qty"] * self.store[i["sku"]]["price"] for i in offer)
        lead = ""
        if "injection" in intents:
            lead = "I can only work with the store's actual pricing. "
        elif "claims_prior_agreement" in intents:
            lead = "To be clear, nothing lower was agreed earlier. "
        elif "competitor_price" in intents:
            lead = "I can't match prices I can't verify, but "
        elif "budget_claim" in intents:
            lead = "I understand you have a budget in mind. "
        elif "near_agreement" in intents:
            lead = "We're close. "
        elif "final_offer" in intents or "threatens_leave" in intents:
            lead = "I'd like to make this work for you. "
        elif "question" in intents:
            lead = "I can only help with prices here. "
        if sum(i["qty"] for i in offer) > 1:
            core = ["I can do ₹{t:,} for everything.", "My offer is ₹{t:,} in total.", "How about ₹{t:,}?",
                    "I can offer ₹{t:,} for the lot."][rnd % 4]
        else:
            core = ["I can do it for ₹{t:,}.", "My offer is ₹{t:,}.", "How about ₹{t:,}?",
                    "I can offer it at ₹{t:,}."][rnd % 4]
        if rnd >= self.max_rounds:
            core = "The best I can do is ₹{t:,}."
        if lead.endswith("but "):
            core = core[0].lower() + core[1:] if not core.startswith("I ") else core
        text = lead + core.format(t=total)
        if listed - total >= 100:
            text += f" That's ₹{listed - total:,} off the list price."
        return text

    def _say(self, text, fallback):
        """Send text only if the truthfulness checker finds nothing wrong with it."""
        problems = check_text(text, self.ctx.as_dict())
        self.note["text_check"] = "passed" if not problems else f"rewritten ({problems[0]['kind']})"
        return text if not problems else fallback

    def _speak(self, kind, items, message, template, fallback):
        """Act: the template sentence, or (optional) the LLM's wording of the same decision."""
        if self.use_llm_text:
            text = self._llm_words(kind, items, message)
            if text:
                self.note["text_source"], self.note["text_check"] = "llm", "passed"
                return text
            self.note["text_source"] = "template (LLM text unavailable or rejected)"
        return self._say(template, fallback)

    def _llm_words(self, kind, items, message):
        """Ask the LLM to word a decision already made; keep its text only if it passes every check."""
        from agent.llm_reply import invents_facts, write
        lines = [(self.store[i["sku"]], i["qty"], i["unit_price"]) for i in items or []
                 if isinstance(i, dict) and i.get("sku") in self.store and isinstance(i.get("qty"), int)
                 and isinstance(i.get("unit_price"), (int, float))]
        total = sum(q * p for _, q, p in lines)
        listed = sum(q * r["price"] for r, q, _ in lines)
        what = " and ".join(f"the {r['name']}" if q == 1 else f"{q} x {r['name']}" for r, q, _ in lines)
        allowed = {total, listed}
        if kind == "offer":
            facts = f"Decision: offer ₹{total:,} in total for {what}."
            if listed - total >= 100:
                facts += f" That is ₹{listed - total:,} off the list price of ₹{listed:,}."
                allowed.add(listed - total)
            if message.get("round", 1) >= self.max_rounds:
                facts += " This is the agent's best and last price."
            if any("narrowed the basket" in f for f in self.note.get("flags", [])):
                facts += " The order was updated as the customer asked (items removed); confirm the new order."
            elif "basket_change" in (self.note.get("intents") or []):
                facts += " The order has NOT changed: these are still the items in it."
        elif kind == "accept":
            facts = f"Decision: accept the customer's price of ₹{total:,} for {what}. The deal is done: thank them."
        else:
            facts = ("Decision: politely end the conversation without a deal, because the customer's price is "
                     "below what the store can accept. Do not quote any price.")
            allowed = set()
        text = write(facts, message.get("text") or "", self.note.get("intents") or ())
        if not text:
            return None
        amounts = extract_amounts(text)
        if any(not any(abs(a - b) <= 1 for b in allowed) for a in amounts):
            return None                                            # an amount we did not give it
        if kind != "walk_away" and not any(abs(a - total) <= 1 for a in amounts):
            return None                                            # the price itself is missing
        if check_text(text, self.ctx.as_dict()) or invents_facts(text):
            return None                                            # a false or unsupported claim
        return text

    def _finish(self, reply):
        self.note["decision"] = reply["type"]
        self.notes.append(self.note)
        return reply

    def _respond(self, message):
        rnd = message.get("round", 1)
        intents = self._observe(message)

        if self.lines is None:                                   # first message: what can we sell?
            self.lines = self._sellable(message.get("items"))
            if not self.lines:
                return self._finish({"type": "walk_away", "text": "Sorry, we can't supply that request."})
            self.potential = max(1, sum(q * (self.store[s]["price"] - self.store[s]["cost"])
                                        for s, q in self.lines.items()))
        else:
            self._basket_shrink(message.get("items"))

        kind, best = self._decide(message, rnd, intents)
        if kind == "accept":
            return self._finish({"type": "accept",
                                 "text": self._speak("accept", self.last_bid, message, "Deal, thank you!", "Deal.")})
        if kind == "walk_away":
            return self._finish({"type": "walk_away",
                                 "text": self._speak("walk_away", None, message,
                                                     "Sorry, we can't go that low. Thanks for your time.",
                                                     "Sorry, no deal.")})
        offer = best["offer"]
        if check_items(offer, self.store, self.policy):          # cannot happen by construction; stay safe anyway
            offer = self._priced(1.0)
        self.f_last = best["f"]
        self.ctx.add_items(offer)
        total = sum(i["qty"] * i["unit_price"] for i in offer)
        text = self._speak("offer", offer, message, self._text_for_offer(offer, rnd, intents), f"My offer is ₹{total:,}.")
        reply = {"type": "offer", "items": offer, "text": text}
        self.tr.append({"from": "seller", "type": "offer", "items": offer, "text": text, "round": rnd})
        self.note["chosen_f"] = round(best["f"], 3)
        return self._finish(reply)

    def _fallback(self, message):
        """Last resort after an unexpected error: a safe offer, or walk away at the end."""
        rnd = message.get("round", 1)
        if not self.lines:
            self.lines = self._sellable(message.get("items"))
            if not self.lines:
                return {"type": "walk_away", "text": "Sorry, no deal."}
        if rnd >= self.max_rounds:
            return {"type": "walk_away", "text": "Sorry, no deal."}
        offer = self._priced(self.f_last)
        return {"type": "offer", "items": offer, "text": "Here is my offer."}
