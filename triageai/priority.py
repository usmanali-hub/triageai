"""Priority/urgency scoring and sensitive-content detection (rule based)."""
from __future__ import annotations

import re
from dataclasses import dataclass

# (phrase, points). Phrases are matched on lowercased text.
URGENCY_SIGNALS: tuple[tuple[str, int], ...] = (
    ("production is down", 60),
    ("entire team cannot work", 60),
    ("whole team is blocked", 55),
    ("data loss", 55),
    ("security breach", 55),
    ("customers are affected", 45),
    ("cannot work", 40),
    ("completely blocked", 40),
    ("deadline today", 40),
    ("emergency", 40),
    ("urgent", 35),
    ("asap", 35),
    ("immediately", 30),
    ("right now", 25),
    ("critical", 30),
    ("blocking", 25),
    ("time sensitive", 25),
    ("by end of day", 20),
    ("still waiting", 15),
    ("second time", 15),
    ("third time", 20),
    ("escalate", 25),
)

_CARD_RE = re.compile(r"\b(?:\d[ -]?){13,16}\d\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

SENSITIVE_PHRASES: dict[str, tuple[str, ...]] = {
    "credential_shared": ("my password is", "password is", "my pin is", "one-time code is"),
    "legal_threat": ("my lawyer", "legal action", "sue you", "court"),
    "fraud_or_unauthorized": (
        "unauthorized", "fraud", "stolen card", "someone else accessed",
        "security breach", "hacked",
    ),
    "chargeback": ("chargeback", "dispute this charge with my bank"),
}

HUMAN_PHRASES = (
    "talk to a human", "speak to a human", "real person", "human agent",
    "talk to someone", "speak to someone", "call me back", "phone call",
)


@dataclass(frozen=True)
class Priority:
    score: int  # 0..100
    level: str  # low | normal | high | critical
    signals: tuple[str, ...]

    @property
    def urgent(self) -> bool:
        return self.level in ("high", "critical")


def score_priority(text: str) -> Priority:
    lowered = text.lower()
    hits = [(phrase, pts) for phrase, pts in URGENCY_SIGNALS if phrase in lowered]
    score = min(100, sum(pts for _, pts in hits))
    # Shouting (mostly uppercase, long enough to judge) adds a little.
    letters = [c for c in text if c.isalpha()]
    if len(letters) >= 20 and sum(c.isupper() for c in letters) / len(letters) > 0.8:
        score = min(100, score + 10)
        hits.append(("<all-caps>", 10))
    if score >= 75:
        level = "critical"
    elif score >= 50:
        level = "high"
    elif score >= 25:
        level = "normal"
    else:
        level = "low"
    return Priority(score=score, level=level, signals=tuple(p for p, _ in hits))


def sensitive_reasons(text: str) -> tuple[str, ...]:
    """Reasons this ticket must not be auto-handled (PII, legal, fraud...)."""
    lowered = text.lower()
    reasons: list[str] = []
    if _CARD_RE.search(text):
        reasons.append("card_number_in_ticket")
    if _SSN_RE.search(text):
        reasons.append("ssn_in_ticket")
    for reason, phrases in SENSITIVE_PHRASES.items():
        if any(p in lowered for p in phrases):
            reasons.append(reason)
    return tuple(reasons)


def wants_human(text: str) -> bool:
    lowered = text.lower()
    return any(p in lowered for p in HUMAN_PHRASES)
