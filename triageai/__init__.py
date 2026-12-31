"""triageai: support tickets routed with human handoff."""
from .classifier import CATEGORIES, HUMAN_TEAM, TEAMS, KeywordBaseline, MultinomialNB
from .dataset import Ticket, load_splits
from .metrics import Metrics, evaluate
from .priority import Priority, score_priority, sensitive_reasons, wants_human
from .router import BaselineRouter, Decision, TriageRouter
from .tokenizer import features, tokenize

__all__ = [
    "CATEGORIES", "HUMAN_TEAM", "TEAMS", "BaselineRouter", "Decision",
    "KeywordBaseline", "Metrics", "MultinomialNB", "Priority", "Ticket",
    "TriageRouter", "evaluate", "features", "load_splits", "score_priority",
    "sensitive_reasons", "tokenize", "wants_human",
]
