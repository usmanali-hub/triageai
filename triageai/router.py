"""Routing: category + priority + confidence/sensitive handoff rules."""
from __future__ import annotations

from dataclasses import dataclass

from .classifier import HUMAN_TEAM, TEAMS, KeywordBaseline, MultinomialNB
from .priority import Priority, score_priority, sensitive_reasons, wants_human
from .tokenizer import tokenize


@dataclass(frozen=True)
class Decision:
    category: str
    confidence: float
    runner_up: str | None
    margin: float
    destination: str  # team name, or HUMAN_TEAM when handed off
    priority: Priority
    handoff: bool
    reasons: tuple[str, ...]  # handoff reasons; empty when auto-routed

    @property
    def urgent(self) -> bool:
        return self.priority.urgent


class TriageRouter:
    """Naive Bayes category + rule-based priority, with human handoff.

    A ticket is handed to a human (destination ``human_triage``) when any of:
    sensitive content (card/SSN/credential/legal/fraud), an explicit human
    request, critical priority, classifier confidence below
    ``confidence_threshold``, a near-tie margin, mostly-unknown vocabulary,
    or an empty/too-short ticket. Otherwise it auto-routes to the team that
    owns the predicted category.
    """

    def __init__(
        self,
        classifier: MultinomialNB | None = None,
        *,
        confidence_threshold: float = 0.55,
        margin_threshold: float = 0.10,
        min_known_ratio: float = 0.35,
    ) -> None:
        self.classifier = classifier or MultinomialNB()
        self.confidence_threshold = confidence_threshold
        self.margin_threshold = margin_threshold
        self.min_known_ratio = min_known_ratio

    def fit(self, texts: list[str], labels: list[str]) -> "TriageRouter":
        self.classifier.fit(texts, labels)
        return self

    def decide(self, text: str) -> Decision:
        priority = score_priority(text or "")
        pred = self.classifier.predict(text or "")
        reasons: list[str] = []
        reasons.extend(f"sensitive:{r}" for r in sensitive_reasons(text or ""))
        if wants_human(text or ""):
            reasons.append("explicit_human_request")
        if priority.level == "critical":
            reasons.append("critical_priority")
        if len(tokenize(text or "")) < 3:
            reasons.append("empty_or_too_short")
        if pred.confidence < self.confidence_threshold:
            reasons.append(
                f"low_confidence:{pred.confidence:.2f}<{self.confidence_threshold:.2f}"
            )
        if pred.margin < self.margin_threshold:
            reasons.append(f"near_tie_margin:{pred.margin:.2f}")
        if pred.known_ratio < self.min_known_ratio and len(tokenize(text or "")) >= 3:
            reasons.append(f"mostly_unknown_words:{pred.known_ratio:.2f}")
        handoff = bool(reasons)
        return Decision(
            category=pred.category,
            confidence=pred.confidence,
            runner_up=pred.runner_up,
            margin=pred.margin,
            destination=HUMAN_TEAM if handoff else TEAMS[pred.category],
            priority=priority,
            handoff=handoff,
            reasons=tuple(reasons),
        )


class BaselineRouter:
    """Naive baseline: keyword category, always auto-routes.

    Priority is 'urgent' only when the ticket literally says urgent/asap,
    and handoff happens only on an explicit human request. No confidence,
    no sensitive-content check.
    """

    def __init__(self) -> None:
        self.classifier = KeywordBaseline()

    def decide(self, text: str) -> Decision:
        pred = self.classifier.predict(text or "")
        lowered = (text or "").lower()
        urgent = "urgent" in lowered or "asap" in lowered
        priority = Priority(
            score=60 if urgent else 10,
            level="high" if urgent else "low",
            signals=("urgent/asap",) if urgent else (),
        )
        handoff = wants_human(text or "")
        return Decision(
            category=pred.category,
            confidence=pred.confidence,
            runner_up=None,
            margin=pred.margin,
            destination=HUMAN_TEAM if handoff else TEAMS[pred.category],
            priority=priority,
            handoff=handoff,
            reasons=("explicit_human_request",) if handoff else (),
        )
