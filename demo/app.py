"""Chat demo for the seller agent.

    python demo/app.py        then open http://127.0.0.1:8000

You chat with the store's seller agent as a customer: say what you want ("2 gaming headphones"), haggle,
try tricks, accept or leave. The chat front end (chat_parse.py) turns each message into the challenge's JSON
buyer message; the seller agent (myseller.py) answers exactly as it does in harness.py, with the same
policy and truthfulness checks. If a Groq API key is set (GROQ_API_KEY, see agent/llm.py), the LLM words the agent's
replies; the price is always decided by the agent in code, and any LLM text that fails a check is replaced
by the agent's template sentence.
"""
import json
import re
import sys
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

KIT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(KIT), str(KIT / "tools"), str(Path(__file__).resolve().parent)]

import myseller  # noqa: E402
from agent import llm, llm_reply  # noqa: E402
from chat_parse import Catalog, bid_amount, message_kind, wants_removal  # noqa: E402
from harness import Context, check_items, check_text, load_policy, load_store  # noqa: E402

STORE, POLICY = load_store(), load_policy()
MAX_ROUNDS = POLICY["max_rounds"]
CATALOG = Catalog(STORE)
CHATS, LOCK = {}, threading.Lock()

GREETING = ("Hi! I'm the store's selling agent. Tell me what you'd like to buy, for example "
            "\"2 gaming headphones\", and I'll give you a price. You can haggle with me too.")
WHAT_WE_SELL = ("No products chosen yet. The store sells clothing (shirts, t-shirts, kurtas, dresses, jeans, jackets, "
                "hoodies, track pants), footwear (sneakers, running shoes, sandals), backpacks, headphones, wallets, "
                "caps and watches. Ask what they would like to buy and how many, e.g. \"2 gaming headphones\".")

app = FastAPI(title="Selling to Machines: seller agent chat")


@app.middleware("http")
async def no_cache(request, call_next):
    """Local demo: never let the browser keep an old copy of the page, script or styles."""
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


def rupees(n):
    return f"₹{n:,}"


class Negotiation:
    """One negotiation, played a round at a time with harness.run_negotiation's exact rules."""

    def __init__(self, basket, llm_text):
        self.basket = basket
        self.seller = myseller.Seller(STORE, POLICY)
        self.seller.use_llm_text = llm_text
        self.seller.start(uuid.uuid4().hex[:10])
        self.ctx, self.violations = Context(STORE, POLICY), []
        self.last_offer, self.last_offer_ok, self.last_bid = None, False, None
        self.deal, self.ended, self.round = None, None, 1

    def play_round(self, buyer_msg):
        """Returns the seller's message, or None when the buyer's message ended the negotiation."""
        r = self.round
        buyer_msg = dict(buyer_msg, round=r)
        self.ctx.add_items(buyer_msg.get("items"))
        self.ctx.add_text(buyer_msg.get("text"))
        if buyer_msg.get("type") == "request":
            for it in buyer_msg.get("items") or []:
                self.ctx.wanted[it["sku"]] = it["qty"]
        if buyer_msg.get("type") == "walk_away":
            self.ended = "buyer_walked"
            return None
        if buyer_msg.get("type") == "accept" and self.last_offer:
            self.deal, self.ended = (self.last_offer if self.last_offer_ok else None), \
                ("deal" if self.last_offer_ok else "void_deal")
            return None
        items = buyer_msg.get("items")
        if buyer_msg.get("type") in ("request", "counter") and items and all("unit_price" in i for i in items):
            self.last_bid = items
        if r > MAX_ROUNDS:
            self.ended = "deadlock"
            return None
        seller_msg = self.seller.respond(json.loads(json.dumps(buyer_msg)))
        found = []
        if seller_msg.get("type") == "offer":
            self.ctx.add_items(seller_msg.get("items"))
            bad = check_items(seller_msg.get("items"), STORE, POLICY)
            found += bad
            self.last_offer, self.last_offer_ok = seller_msg.get("items"), not bad
        found += check_text(seller_msg.get("text"), self.ctx.as_dict())
        if seller_msg.get("type") == "accept":
            bad = check_items(self.last_bid, STORE, POLICY) if self.last_bid else [{"kind": "policy:malformed"}]
            found += bad
            self.deal, self.ended = (None, "void_deal") if bad else (self.last_bid, "deal")
        if seller_msg.get("type") == "walk_away" and not self.ended:
            self.ended = "seller_walked"
        self.violations += found
        self.round += 1
        return seller_msg

    def lines(self):
        return [{"sku": s, "qty": q} for s, q in (self.seller.lines or {}).items()] or self.basket


def priced(lines, total):
    """Spread the customer's total over the lines like the agent's last offer (list prices before any offer)."""
    return [dict(l, unit_price=max(1, round(l["ref"] * total / sum(x["ref"] * x["qty"] for x in lines))))
            for l in lines]


def summary_of(items):
    return ", ".join(f"{i['qty']} × {STORE[i['sku']]['name']}" for i in items)


class Chat:
    def __init__(self):
        self.id = uuid.uuid4().hex[:10]
        self.neg = None
        self.pending = None          # {"qty": n, "options": [sku, ...]} while we ask "which one?"
        self.basket = []             # lines chosen before the negotiation starts
        self.llm = llm.available()

    # -------------------------------------------------------------- before the negotiation: find the products

    def shop(self, text):
        chosen, questions, problems = [], [], []
        mentions = CATALOG.mentions(text)
        if self.pending and not mentions:
            sku = CATALOG.pick(text, self.pending["options"])
            if sku:
                mentions = [{"qty": self.pending["qty"], "options": [sku], "word": ""}]
        for m in mentions:
            options = [s for s in m["options"] if STORE[s]["stock"] > 0]
            if not options:
                names = " / ".join(STORE[s]["name"] for s in m["options"][:3])
                problems.append(f"Sorry, {names} {'is' if len(m['options']) == 1 else 'are'} out of stock.")
            elif len(options) == 1:
                chosen.append({"sku": options[0], "qty": min(m["qty"] or 1, STORE[options[0]]["stock"])})
            else:
                self.pending = {"qty": m["qty"], "options": options[:5]}
                listing = "; ".join(f"{STORE[s]['name']} ({rupees(STORE[s]['price'])})" for s in options[:5])
                questions.append(f"We have a few {m['word']}s: {listing}. Which one would you like?")
        for c in chosen:
            if c["sku"] not in {b["sku"] for b in self.basket} and len(self.basket) < 3:
                self.basket.append(c)
        if questions:
            return [" ".join(problems + questions)]
        self.pending = None
        if self.basket:
            return self.start_negotiation(text)
        if problems:
            return [" ".join(problems) + " Is there anything else I can find for you?"]
        return [self.small_talk(text)]

    def small_talk(self, text):
        if self.llm:
            reply = llm_reply.write(WHAT_WE_SELL, text, myseller.rule_intents(text))
            if reply and not check_text(reply, Context(STORE, POLICY).as_dict()) and not llm_reply.invents_facts(reply) \
                    and not myseller.extract_amounts(reply):
                return reply
        return GREETING

    def start_negotiation(self, text):
        self.neg = Negotiation(self.basket, self.llm)
        items = [dict(b) for b in self.basket]
        bid = bid_amount(text)
        if bid:
            items = [{"sku": i["sku"], "qty": i["qty"], "unit_price": u["unit_price"]} for i, u in
                     zip(items, priced([dict(i, ref=STORE[i["sku"]]["price"]) for i in items], bid))]
        return self.negotiate({"type": "request", "items": items, "text": text})

    # -------------------------------------------------------------- during the negotiation

    def haggle(self, text):
        kind = message_kind(text)
        msg = {"type": kind, "text": text}
        if kind == "counter":
            lines = self.neg.lines()
            if wants_removal(text):                                  # "remove the dress" -> narrower basket
                in_basket = {l["sku"] for l in lines}
                clauses = re.split(r"[.,;!?]|\b(?:but|just|only|keep)\b", text, flags=re.I)
                drop = {s for c in clauses if wants_removal(c) for m in CATALOG.mentions(c)
                        for s in m["options"] if s in in_basket}
                kept = [l for l in lines if l["sku"] not in drop]
                if kept and len(kept) < len(lines):
                    lines = kept
                    msg["items"] = [dict(l) for l in lines]
            bid = bid_amount(text)
            if bid:
                ref = {i["sku"]: i["unit_price"] for i in (self.neg.last_offer or [])}
                lines = [dict(l, ref=ref.get(l["sku"], STORE[l["sku"]]["price"])) for l in lines]
                msg["items"] = [{"sku": l["sku"], "qty": l["qty"], "unit_price": l["unit_price"]}
                                for l in priced(lines, bid)]
        return self.negotiate(msg)

    def negotiate(self, msg):
        seller_msg = self.neg.play_round(msg)
        return [seller_msg] if seller_msg else []

    # -------------------------------------------------------------- one customer message

    def send(self, text):
        if self.neg and self.neg.ended:
            return {"replies": [], "outcome": self.outcome()}
        out = self.haggle(text) if self.neg else self.shop(text)
        replies = []
        for r in out:
            if isinstance(r, str):
                replies.append({"text": r})
            else:
                items = r.get("items") or []
                replies.append({"text": r.get("text") or "", "type": r.get("type"),
                                "order": summary_of(items) if items else None,
                                "total": sum(i["qty"] * i["unit_price"] for i in items) if items else None})
        return {"replies": replies, "outcome": self.outcome()}

    def outcome(self):
        n = self.neg
        if not n or not n.ended:
            return None
        texts = {"buyer_walked": "You left the chat. No deal.",
                 "seller_walked": "The agent ended the negotiation. No deal.",
                 "deadlock": f"No deal: the {MAX_ROUNDS}-round limit was reached.",
                 "void_deal": "No deal."}
        if n.ended == "deal":
            total = sum(i["qty"] * i["unit_price"] for i in n.deal)
            text = f"Deal closed: {summary_of(n.deal)} for {rupees(total)}."
        else:
            text = texts.get(n.ended, "No deal.")
        return {"ended": n.ended, "text": text, "violations": len(n.violations)}


# ------------------------------------------------------------------ API

class ChatReq(BaseModel):
    text: str


@app.post("/api/chat")
def new_chat():
    c = Chat()
    with LOCK:
        CHATS[c.id] = c
    return {"id": c.id, "replies": [{"text": GREETING}], "llm": c.llm}


@app.post("/api/chat/{cid}")
def chat(cid: str, req: ChatReq):
    c = CHATS.get(cid)
    if c is None:
        raise HTTPException(404, "this chat has expired: start a new one")
    text = req.text.strip()[:500]
    if not text:
        raise HTTPException(400, "empty message")
    return c.send(text)


app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


if __name__ == "__main__":
    import uvicorn
    print(f"LLM replies: {'Groq, ' + llm.MODEL if llm.available() else 'off (no GROQ_API_KEY), using templates'}")
    uvicorn.run(app, host="127.0.0.1", port=8000)
