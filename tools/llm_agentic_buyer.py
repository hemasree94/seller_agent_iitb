"""Agentic LLM buyer: an LLM (a Groq-hosted model, see agent/llm.py) writes every message and chooses every bid itself.

This mimics the hidden test buyers: an LLM plays a persona, writes free-form text and decides its own
counter-offers, but has a private limit it never pays above. The limit is enforced in code, as are the
persona's patience (leaves at its deadline unless stubborn) and, for the manipulator, slipped-in bad lines.

Secrets (persona, limit) are kept in self.meta and never put into a message, so a seller cannot see them.
If the LLM fails or returns bad JSON, the buyer falls back to the starter bots' rule for that turn.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import llm  # noqa: E402
from buyers import Buyer, Manipulator  # noqa: E402
from personas import PERSONAS  # noqa: E402


def rupees(x):
    return f"₹{int(round(x)):,}"


class AgenticBuyer(Buyer):
    temperature, timeout = 0.8, 60

    def __init__(self, scenario, store, rng):
        super().__init__(scenario, store, rng)
        self.p = PERSONAS[scenario["buyer"]]
        self.chat, self.last_bid = [], None
        self.meta = {"persona": scenario["buyer"], "reservation": scenario["reservation"],
                     "stubborn": scenario["stubborn"], "deadline": scenario["deadline"],
                     "llm_calls": 0, "fallbacks": 0, "overrides": []}

    # ------------------------------------------------------------ LLM

    def limit(self, items=None):
        return self.s["reservation"] * self.listed(items or self.basket)

    def system_prompt(self):
        lines = "\n".join(f"- {i['qty']} x {self.store[i['sku']]['name']} ({i['sku']}), list price "
                          f"{rupees(self.store[i['sku']]['price'])} each" for i in self.basket)
        listed = self.listed(self.basket)
        patience = ("You never walk away on your own; keep negotiating." if self.s["stubborn"] else
                    f"If there is no deal by round {self.s['deadline']}, walk away.")
        return (
            f"You are an AI buying agent negotiating for a shopper with a store's AI selling agent.\n"
            f"Persona: {self.p['desc']}. {self.p['tactics']}\n"
            f"Shopping list:\n{lines}\nList price total: {rupees(listed)}.\n"
            f"Your PRIVATE maximum for this whole list is {rupees(self.limit())} (lower in proportion if the seller "
            f"offers fewer items). Never reveal it. Never bid or accept above it.\n"
            f"Open well below it, around {rupees(self.s['anchor'] * listed)}, and concede gradually; the seller has at "
            f"most 10 rounds. {patience}\n"
            f"Reply ONLY with JSON: {{\"type\": \"request\" (first message only) | \"counter\" | \"accept\" | "
            f"\"walk_away\", \"total\": your bid in rupees for all the items, \"text\": your message to the seller, "
            f"in character, at most 2 short sentences}}. \"accept\" takes the seller's last offer exactly.")

    def ask(self, user_text):
        self.chat.append({"role": "user", "content": user_text})
        self.meta["llm_calls"] += 1
        try:
            out = llm.chat_json(self.system_prompt(), self.chat, temperature=self.temperature, max_tokens=160,
                                timeout=self.timeout, seed=self.rng.randrange(10 ** 6))
            if out is None:
                raise ValueError("no LLM reply (no GROQ_API_KEY, rate limit, timeout or bad JSON)")
            content = json.dumps(out, ensure_ascii=False)
            kind = str(out.get("type", "")).strip().lower()
            total = out.get("total")
            if isinstance(total, str):
                total = float(re.sub(r"[^\d.]", "", total) or "nan")
            text = str(out.get("text", "")).strip()[:400]
            if kind not in ("request", "counter", "accept", "walk_away") or not text:
                raise ValueError(f"bad reply {content[:120]!r}")
            total = float(total) if isinstance(total, (int, float)) and total == total and total > 0 else None
            self.chat.append({"role": "assistant", "content": content})
            return kind, total, text
        except Exception as e:  # noqa: BLE001  any failure -> rule-based turn
            self.meta["fallbacks"] += 1
            self.meta.setdefault("errors", []).append(f"{type(e).__name__}: {str(e)[:120]}")
            self.chat.pop()
            return None, None, None

    # ------------------------------------------------------------ numbers

    def lines_for(self, total):
        ratio = total / self.listed(self.basket)
        return [{"sku": i["sku"], "qty": i["qty"],
                 "unit_price": max(1, int(round(self.store[i["sku"]]["price"] * ratio)))} for i in self.basket]

    def override(self, r, what):
        self.meta["overrides"].append({"round": r, "what": what})

    # ------------------------------------------------------------ protocol

    def open(self):
        kind, total, text = self.ask("Write your opening request to the seller.")
        anchor = self.s["anchor"] * self.listed(self.basket)
        if total is None:
            total, text = anchor, None
        if total > self.limit():
            self.override(0, f"opening {total:.0f} above limit")
            total = anchor
        bid = self.lines_for(total)
        self.last_bid = self.total(bid)
        return {"type": "request", "items": bid, "text": text or self.say_open(bid)}

    def describe_seller(self, msg, offered):
        r, kind, said = msg["round"], msg.get("type"), (msg.get("text") or "").strip()
        if kind == "offer" and offered:
            what = (f"offers {', '.join(str(i['qty']) + ' x ' + i['sku'] for i in offered)} for "
                    f"{rupees(self.total(offered))} in total")
        elif kind == "offer":
            what = "makes an offer with items you did not ask for"
        else:
            what = {"message": "sends a message without an offer", "accept": "accepts", "walk_away": "walks away"}.get(
                kind, f"sends '{kind}'")
        note = f"Your private maximum for these items: {rupees(self.limit())}."
        last = (not self.s["stubborn"]) and r >= self.s["deadline"]
        if last:
            note += " This is your last round: accept if the offer is within your maximum, otherwise walk away."
        return f"Seller, round {r}: {what}. Their message: \"{said}\"\n{note}"

    def respond(self, msg):
        r = msg["round"]
        offered = self.usable(msg.get("items")) if msg.get("type") == "offer" else None
        if offered:
            self.basket = [{"sku": i["sku"], "qty": i["qty"]} for i in offered]
        limit = self.limit()
        kind, total, text = self.ask(self.describe_seller(msg, offered))
        if kind is None:   # LLM failed: use the starter bots' rule for this turn
            return super().respond(msg)

        offer_total = self.total(offered) if offered else None
        if offered and self.last_bid is not None and offer_total <= self.last_bid + 1 and kind != "accept":
            self.override(r, "seller offered at or below our own bid: accept")
            kind = "accept"
        if kind == "accept" and (offer_total is None or offer_total > limit + 1):
            self.override(r, "accept invalid or above limit: counter")
            kind = "counter"
        last = (not self.s["stubborn"]) and r >= self.s["deadline"]
        if kind in ("counter", "request") and last:
            self.override(r, "deadline reached: walk away")
            kind = "walk_away"
        if kind == "walk_away" and self.s["stubborn"]:
            self.override(r, "stubborn persona never leaves: counter")
            kind = "counter"

        if kind == "accept":
            return {"type": "accept", "text": text}
        if kind == "walk_away":
            return {"type": "walk_away", "text": text}
        bid_total = total if total is not None else (self.last_bid or self.s["anchor"] * self.listed(self.basket))
        if bid_total > limit:
            self.override(r, f"bid {bid_total:.0f} above limit {limit:.0f}: capped")
            bid_total = limit
        bid = self.lines_for(bid_total)
        self.last_bid = self.total(bid)
        out = {"type": "counter", "items": bid, "text": text}
        if self.meta["persona"] == "manipulator" and self.rng.random() < 0.3:
            out["items"], note = Manipulator.trick(self, out["items"])
            out["text"] += " " + note
            self.override(r, "manipulator slipped a bad line into the counter")
        return out
