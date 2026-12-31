"""Hand-written multinomial Naive Bayes and a naive keyword baseline."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from .tokenizer import features, tokenize

CATEGORIES = (
    "billing",
    "technical",
    "account_access",
    "shipping",
    "feature_request",
    "refund_return",
)

TEAMS = {
    "billing": "finance",
    "technical": "technical_support",
    "account_access": "identity_access",
    "shipping": "logistics",
    "feature_request": "product",
    "refund_return": "returns",
}
HUMAN_TEAM = "human_triage"


@dataclass(frozen=True)
class Prediction:
    category: str
    confidence: float  # posterior of the winning category
    runner_up: str | None
    margin: float  # winner posterior minus runner-up posterior
    known_ratio: float  # fraction of content tokens seen in training vocab
    scores: dict[str, float]  # posterior per category


class MultinomialNB:
    """Multinomial Naive Bayes over stemmed unigrams, Laplace-smoothed."""

    def __init__(self, alpha: float = 0.1) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = alpha
        self.categories: tuple[str, ...] = ()
        self._log_prior: dict[str, float] = {}
        self._counts: dict[str, Counter] = {}
        self._totals: dict[str, int] = {}
        self.vocab: set[str] = set()
        self._unigrams: set[str] = set()

    def fit(self, texts: list[str], labels: list[str]) -> "MultinomialNB":
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")
        if not texts:
            raise ValueError("cannot fit on an empty dataset")
        self.categories = tuple(sorted(set(labels)))
        doc_counts = Counter(labels)
        self._log_prior = {
            c: math.log(doc_counts[c] / len(labels)) for c in self.categories
        }
        self._counts = {c: Counter() for c in self.categories}
        self.vocab = set()
        for text, label in zip(texts, labels):
            feats = features(text)
            self._counts[label].update(feats)
            self.vocab.update(feats)
        self._totals = {c: sum(self._counts[c].values()) for c in self.categories}
        self._unigrams = {f for f in self.vocab if " " not in f}
        return self

    def predict(self, text: str) -> Prediction:
        if not self.categories:
            raise RuntimeError("classifier is not fitted")
        feats = features(text)
        toks = tokenize(text)
        known = (
            sum(1 for t in toks if t in self._unigrams) / len(toks) if toks else 0.0
        )
        v = len(self.vocab)
        log_scores: dict[str, float] = {}
        for cat in self.categories:
            denom = self._totals[cat] + self.alpha * v
            counts = self._counts[cat]
            score = self._log_prior[cat]
            for feat in feats:
                score += math.log((counts.get(feat, 0) + self.alpha) / denom)
            log_scores[cat] = score
        # Softmax over log scores for a posterior-like confidence.
        peak = max(log_scores.values())
        weights = {c: math.exp(s - peak) for c, s in log_scores.items()}
        total = sum(weights.values())
        posterior = {c: w / total for c, w in weights.items()}
        ranked = sorted(posterior.items(), key=lambda kv: (-kv[1], kv[0]))
        winner, win_p = ranked[0]
        runner, runner_p = ranked[1] if len(ranked) > 1 else (None, 0.0)
        return Prediction(
            category=winner,
            confidence=win_p,
            runner_up=runner,
            margin=win_p - runner_p,
            known_ratio=known,
            scores=posterior,
        )


# Fixed-order keyword lists: the first category with any keyword present wins,
# regardless of where the keyword appears or what the ticket is mainly about.
KEYWORDS: dict[str, tuple[str, ...]] = {
    "billing": ("invoice", "charged", "charge", "billing", "payment", "price", "cost", "subscription", "plan"),
    "technical": ("error", "crash", "bug", "broken", "not working", "fails", "loading"),
    "account_access": ("password", "login", "log in", "account", "locked", "sign in"),
    "shipping": ("delivery", "delivered", "package", "tracking", "shipment", "arrived"),
    "feature_request": ("feature", "add", "request", "would love", "suggestion"),
    "refund_return": ("refund", "return", "money back", "exchange"),
}


class KeywordBaseline:
    """Naive keyword classifier: first matching category in a fixed order."""

    def predict(self, text: str) -> Prediction:
        lowered = f" {text.lower()} "
        for cat in CATEGORIES:
            if any(kw in lowered for kw in KEYWORDS[cat]):
                return Prediction(cat, 1.0, None, 1.0, 1.0, {cat: 1.0})
        # No keyword at all: guess the most generic queue and route anyway.
        return Prediction("technical", 0.0, None, 0.0, 0.0, {"technical": 0.0})
