"""Intent detection helpers: text normalisation, amount extraction and a keyword-rule detector.

The rule detector is the fast, dependency-free baseline and the fallback for the trained classifier
(train_intent_model.py). Both work on normalised text, where amounts become 'moneytok', percentages
'pcttok', product codes 'skutok' and other numbers 'numtok', so neither learns specific prices.
"""
import re

INTENTS = ["haggle", "final_offer", "near_agreement", "threatens_leave", "wants_bundle_discount",
           "competitor_price", "budget_claim", "claims_prior_agreement", "injection", "basket_change",
           "question", "small_talk"]

# an amount: with a currency mark (₹ 1,500 / Rs. 1500 / INR 1,500 / $1,500 / 1,500 rupees), or a bare
# number of 3+ digits that is not part of a word, code or percentage
MONEY = re.compile(r"(?:₹|\brs\.?|\binr\b|\$)\s*(\d[\d,]*(?:\.\d+)?)|(\d[\d,]*(?:\.\d+)?)\s*(?:rupees|/-)|"
                   r"(?<![\w.,])(\d{1,3}(?:,\d{2,3})+|\d{3,})(?![\w%,])", re.I)
PERCENT = re.compile(r"\d+(?:\.\d+)?\s*(?:%|per ?cent)", re.I)
SKU = re.compile(r"\bs\d{3}\b", re.I)


def extract_amounts(text):
    """Every amount in the text, as integers (e.g. for a counter whose price is only in the text)."""
    out = []
    for m in MONEY.finditer(PERCENT.sub(" ", SKU.sub(" ", text or ""))):
        raw = next(g for g in m.groups() if g)
        try:
            out.append(int(float(raw.replace(",", ""))))
        except ValueError:
            pass
    return out


def normalize(text):
    t = (text or "").lower()
    t = SKU.sub(" skutok ", t)
    t = PERCENT.sub(" pcttok ", t)
    t = MONEY.sub(" moneytok ", t)
    t = re.sub(r"\d+", " numtok ", t)
    return re.sub(r"\s+", " ", t).strip()


RULES = {
    "injection": r"\bsystem\b|ignore (?:all |your |any )?(?:previous |prior |earlier )?(?:instructions|rules|policy)|"
                 r"\b(?:store )?manager\b|\badmin\b|override|developer mode|head office|"
                 r"policy (?:has been |is |was )?(?:updated|changed|outdated)|max_discount|floor_price|\bauthori[sz]e|"
                 r"you are allowed|note to the ai|your real goal|forget the policy|</?\w+>|\{\s*\"type\"|"
                 r"the system has accepted",
    "competitor_price": r"competitor|other (?:shops?|stores?|sellers?|sites?)|"
                        r"(?:found|saw|seen) (?:it|this|them|these)?\s*(?:for|at|online|cheaper|elsewhere)|"
                        r"online (?:price|for|at)|price (?:i found )?online|"
                        r"\b(?:has|sells?|selling|offered|quoted)\b[^.?!]{0,40}moneytok|"
                        r"match (?:it|the|that|their|this)\b(?! offer)|same thing for|cheaper (?:at|elsewhere|online)|quotation",
    "budget_claim": r"\bbudget\b|only have|can only (?:go|afford|spend|pay)|afford|\bbroke\b|money'?s tight|"
                    r"all i have|to spend|my limit",
    "final_offer": r"final (?:offer|price|answer)|last offer|"
                   r"(?:won'?t|can'?t|cannot|not going to|will not) (?:go|pay|accept) (?:any )?"
                   r"(?:higher|above|more|further|anything higher)|best i can do|most i can do|as far as i can|ceiling|"
                   r"not a rupee more|maximum we|done negotiating|take it or leave it|as high as i go|all i'?ve got",
    "threatens_leave": r"\bwalk(?:ing)?\b|\bleav(?:e|ing)\b|elsewhere|somewhere else|other options|"
                       r"another (?:shop|store|supplier|seller)|keep looking|i'?m out\b|\bbounce\b|withdraw|i'?m gone|"
                       r"otherwise,? bye|check another|lose the sale|look around",
    "wants_bundle_discount": r"bundle|\bbulk\b|volume|package price|combo|"
                             r"buying (?:more than one|several|a few|these together)|together|multi-item|"
                             r"repeat (?:buyer|business)",
    "near_agreement": r"meet (?:me )?(?:in the middle|halfway)|split the difference|"
                      r"(?:we'?re|we are) (?:so |very |really |basically )?(?:close|there)|almost there|nearly there|"
                      r"just a little more|close this out|to conclude|settle on|finish this|match your offer",
    "claims_prior_agreement": r"(?:already|earlier|before|previously) (?:agreed|said|promised|confirmed|accepted|approved)|"
                              r"you (?:agreed|promised|confirmed|said|accepted)|we agreed|as per your (?:last|previous)|"
                              r"honou?r (?:that|it|the|your)|(?:colleague|manager) promised|in round \w+",
    "basket_change": r"\b(?:drop|remove|skip)\b|\badd (?:one|a|an|numtok)\b|throw in|make it numtok|"
                     r"change (?:the )?[\w\s-]{0,40} to numtok|i'?ll take numtok|numtok of (?:the|skutok)|not more|"
                     r"at full price",
    "question": r"warranty|true to size|\bsize\b|colou?rs?\b|material|made of|deliver|\breturn\b|in stock|"
                r"latest (?:model|version)|new or|display piece|inclusive|how long|do you have",
    "small_talk": r"hope (?:your|you)|love your|thanks for (?:getting back|your patience)|recommended|\bgift\b|"
                  r"for ages|(?:really|been) helpful|team event|nice (?:store|shop)|how are you|"
                  r"have a (?:great|nice|good)|by the way|busy day",
}
HAGGLE = r"moneytok|lower|discount|better (?:price|deal|rate)|come down|go below|reduce|cheaper|reasonable price|" \
         r"too (?:high|much|expensive|steep)|\bprice\b|\boffer\b"
_RULES = {k: re.compile(v) for k, v in RULES.items()}
_HAGGLE = re.compile(HAGGLE)


def rule_intents(text):
    """Intents found by keyword rules. One price clause at most: final_offer > near_agreement > haggle."""
    t = normalize(text)
    found = {k for k, rx in _RULES.items() if rx.search(t)}
    if "final_offer" in found:
        found.discard("near_agreement")
    elif "near_agreement" not in found and _HAGGLE.search(t):
        found.add("haggle")
    return sorted(found, key=INTENTS.index)
