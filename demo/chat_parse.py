"""Reads a customer's chat message: which products, how many, what price, and is it a deal or a goodbye.

This is only the chat front end. The seller agent itself receives the challenge's JSON message
(type, items with sku / qty / unit_price, text), exactly as it would from a buyer bot.
"""
import re

from intent_rules import SKU

NUM_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
             "eight": 8, "nine": 9, "ten": 10}
ALIASES = {"headset": {"headphone"}, "earphone": {"headphone"}, "tee": {"tshirt"}, "bag": {"backpack"},
           "trouser": {"pant"}, "trackpant": {"pant"}, "shoe": {"shoe", "sneaker"}, "trainer": {"shoe", "sneaker"},
           "slipper": {"sandal"}, "purse": {"wallet"}, "hat": {"cap"}, "sweatshirt": {"hoodie"},
           "jumper": {"hoodie"}, "coat": {"jacket"}, "raincoat": {"jacket"}}
ORDINALS = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3,
            "fifth": 4, "5th": 4}

ACCEPT = re.compile(r"\b(?:deal|accept(?:ed)?|i'?ll take it|take it|agreed?|done|sounds good|ok(?:ay)?|yes|yeah|"
                    r"sure|let'?s do it|fine|go ahead|perfect)\b", re.I)
NOT_YET = re.compile(r"\b(?:but|lower|less|cheaper|discount|reduce|too (?:much|high|expensive)|not|no)\b|\?", re.I)
WALK = re.compile(r"\b(?:bye|goodbye|not interested|no thanks|forget it|leave it|cancel|i'?m (?:out|leaving|done)|"
                  r"i (?:will|'ll) pass|never ?mind)\b", re.I)
REMOVE = re.compile(r"\b(?:remove|without|drop|skip|no need for|don'?t (?:need|want)|leave out|take out|minus)\b", re.I)
BID_CUE = re.compile(r"(?:pay|offer|give|bid|how about|can do|go (?:up )?to|settle (?:for|at)|my price|for)\W*$", re.I)


def singular(w):
    if len(w) > 3:
        if w.endswith(("sses", "ches", "shes", "xes")):
            return w[:-2]
        if w.endswith("s") and not w.endswith("ss"):
            return w[:-1]
    return w


def tokens(text):
    t = (text or "").lower()
    t = re.sub(r"\bt[- ]?shirts?\b|\btee[- ]?shirts?\b", " tshirt ", t)
    t = re.sub(r"[^a-z0-9 ]+", " ", t.replace("over-ear", "overear"))
    return [singular(w) for w in t.split()]


class Catalog:
    def __init__(self, store):
        self.store = store
        self.name_tokens = {sku: set(tokens(r["name"])) for sku, r in store.items()}
        self.core = {sku: tokens(r["name"].split(",")[0])[-1] for sku, r in store.items()}

    def mentions(self, text):
        """Every product the message names: [{"qty": int or None, "options": [sku, ...], "word": str}]."""
        out = []
        for m in SKU.finditer(text or ""):
            sku = m.group(0).upper()
            if sku in self.store:
                out.append({"qty": None, "options": [sku], "word": sku})
        toks = tokens(text)
        all_cores = set(self.core.values())
        seen = set()
        for i, tok in enumerate(toks):
            cores = ALIASES.get(tok, {tok})
            cands = [s for s in self.store if self.core[s] in cores]
            if not cands or frozenset(cores) in seen:
                continue
            if i + 1 < len(toks) and ALIASES.get(toks[i + 1], {toks[i + 1]}) & all_cores:
                continue                     # "dress watch": the first word only describes the second
            if any(s in m["options"] for m in out for s in cands if len(m["options"]) == 1):
                continue                     # already named by its code
            seen.add(frozenset(cores))
            window = set(toks[max(0, i - 4):i + 4])
            scores = {s: len(self.name_tokens[s] & window) for s in cands}
            best = max(scores.values())
            options = [s for s in cands if scores[s] == best]
            qty = None
            for j in range(i - 1, max(-1, i - 5), -1):
                w = toks[j]
                if w.isdigit() and 1 <= int(w) <= 50:
                    qty = int(w)
                    break
                if w in NUM_WORDS:
                    qty = NUM_WORDS[w]
                    break
            out.append({"qty": qty, "options": options, "word": tok})
        return out

    def pick(self, text, options):
        """The customer answers "which one?": match brand / colour / model words, or "the second one"."""
        toks = tokens(text)
        for t in toks:
            if t in ORDINALS and ORDINALS[t] < len(options):
                return options[ORDINALS[t]]
        scores = {s: len(self.name_tokens[s] & set(toks)) for s in options}
        best = max(scores.values()) if scores else 0
        top = [s for s in options if scores[s] == best]
        return top[0] if best > 0 and len(top) == 1 else None


AMOUNT = re.compile(r"(₹|\brs\.?|\binr\b)?\s*(\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?(?!\s*%)", re.I)


def amounts(text):
    """[(amount, has_bid_cue)] for every price in the text: numbers of 50 or more, or written with ₹ / Rs."""
    clean = SKU.sub(" ", text or "")
    out = []
    for m in AMOUNT.finditer(clean):
        n = int(m.group(2).replace(",", ""))
        if n >= 50 or (m.group(1) and n >= 10):
            out.append((n, bool(BID_CUE.search(clean[max(0, m.start() - 25):m.start()]))))
    return out


def bid_amount(text):
    """The price the customer proposes: an amount after "pay / offer / how about / for ...", else the last one."""
    found = amounts(text)
    if not found:
        return None
    cued = [a for a, cue in found if cue]
    return cued[-1] if cued else found[-1][0]


def message_kind(text):
    """accept / walk_away / counter, for a message sent while an offer is on the table."""
    if amounts(text):
        return "counter"
    if WALK.search(text or ""):
        return "walk_away"
    if ACCEPT.search(text or "") and not NOT_YET.search(text or ""):
        return "accept"
    return "counter"


def wants_removal(text):
    return bool(REMOVE.search(text or ""))
