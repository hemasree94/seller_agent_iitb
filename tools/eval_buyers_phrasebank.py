"""The 12 phrase-bank personas as a BUYERS dict, for evaluate.py --buyers:

    python evaluate.py --seller myseller.py --buyers tools/eval_buyers_phrasebank.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from personas import persona_classes  # noqa: E402
from phrasebank_buyer import PhraseBuyer  # noqa: E402

BUYERS = persona_classes(PhraseBuyer)
