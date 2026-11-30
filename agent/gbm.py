"""Pure-Python inference for the exported gradient-boosting type model (no numpy or scikit-learn needed).

    model = GBM("models/type_model.json")
    model.proba([feature values in model.features order])  ->  [P(accept), P(counter), P(walk_away)]

The model file is written by tools/export_type_model.py, which also checks that these probabilities
match scikit-learn's to floating-point precision.
"""
import json
import math


class GBM:
    def __init__(self, path):
        with open(path, encoding="utf-8") as fh:
            m = json.load(fh)
        self.features, self.classes, self.baseline, self.trees = m["features"], m["classes"], m["baseline"], m["trees"]

    @staticmethod
    def _leaf(t, x):
        f, th, left, right, miss, leaf, val = t
        i = 0
        while not leaf[i]:
            v = x[f[i]]
            if v != v:                       # NaN: follow the side the training data's missing values went
                i = left[i] if miss[i] else right[i]
            elif v <= th[i]:
                i = left[i]
            else:
                i = right[i]
        return val[i]

    def proba(self, x):
        raw = list(self.baseline)
        for per_class in self.trees:
            for k, t in enumerate(per_class):
                raw[k] += self._leaf(t, x)
        top = max(raw)
        e = [math.exp(r - top) for r in raw]
        s = sum(e)
        return [v / s for v in e]
