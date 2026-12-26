"""Spam model at run time: TF-IDF + logistic regression in plain Python.

train.py fits the model with scikit-learn and saves its weights as JSON, so the
web app does not need scikit-learn and never loads a pickle file.
"""
import json
import math
import re
from collections import Counter
from pathlib import Path

MODEL_PATH = Path(__file__).with_name("model.json")
TOKEN = re.compile(r"[a-z]{2,}")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class SpamModel:
    def __init__(self, data: dict):
        self.threshold = data["threshold"]
        self.intercept = data["intercept"]
        self.words = data["words"]  # word -> [idf, weight]

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "SpamModel":
        return cls(json.loads(path.read_text()))

    def predict(self, text: str) -> tuple[float, list[str]]:
        """Return the spam probability and the words that raised it most."""
        counts = Counter(t for t in tokenize(text) if t in self.words)
        values = {t: (1 + math.log(n)) * self.words[t][0] for t, n in counts.items()}
        norm = math.sqrt(sum(v * v for v in values.values())) or 1.0
        effects = {t: v / norm * self.words[t][1] for t, v in values.items()}
        score = self.intercept + sum(effects.values())
        top = sorted((t for t in effects if effects[t] > 0), key=effects.get, reverse=True)[:4]
        return 1 / (1 + math.exp(-max(-500.0, min(500.0, score)))), top
