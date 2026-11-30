"""Observe: the type model's features for a candidate offer, computed live during a negotiation.

To guarantee the seller sees exactly the features the model was trained on, this reuses the training
code (tools/build_table.py rows_for): the candidate offer is appended to the live transcript, followed
by a placeholder buyer reply, and the features of that last offer are read back. The engineered
features and intent flags are computed with the same formulas as tools/train_type_model.py.
"""
import math
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parent.parent
for p in (str(KIT), str(KIT / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)
from build_table import rows_for  # noqa: E402
from intent_rules import INTENTS  # noqa: E402


def _engineer(row):
    room = max(1 - row["floor_ratio"], 1e-6)
    row["offer_minus_floor"] = row["offer_ratio"] - row["floor_ratio"]
    row["bid_minus_floor"] = row["bid_ratio"] - row["floor_ratio"]
    row["bid_vs_floor_room"] = row["bid_minus_floor"] / room
    row["gap_over_room"] = row["gap"] / room
    row["gap_x_round"] = row["gap"] * row["round"]
    row["log_list_total"] = math.log1p(row["list_total"])
    row["is_opening"] = int(row["buyer_type"] == "request")
    return row


def feature_vector(transcript, offer_items, rnd, intents, store, policy, names):
    """Feature values (in `names` order) if we now offer `offer_items` in round `rnd`."""
    tr = list(transcript) + [{"from": "seller", "type": "offer", "items": offer_items, "round": rnd},
                             {"from": "buyer", "type": "counter", "round": rnd + 1}]
    rows = list(rows_for({"id": "live", "transcript": tr}, store, policy, "live"))
    row = _engineer(rows[-1])
    for n in INTENTS:
        row[f"int_{n}"] = int(n in intents)
    return [float(row[n]) for n in names]
