"""Evaluation metrics over routed tickets."""
from __future__ import annotations

from dataclasses import dataclass

from .classifier import CATEGORIES
from .dataset import Ticket
from .router import Decision


@dataclass(frozen=True)
class Metrics:
    n: int
    category_accuracy: float
    macro_f1: float
    routing_accuracy: float  # destination (team or human) matches gold
    urgent_precision: float
    urgent_recall: float
    handoff_precision: float
    handoff_recall: float
    handoff_f1: float
    coverage: float  # fraction auto-routed (not handed off)
    auto_accuracy: float  # category accuracy among auto-routed tickets
    per_category_f1: dict[str, float]


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def evaluate(decisions: list[Decision], tickets: list[Ticket]) -> Metrics:
    if len(decisions) != len(tickets) or not tickets:
        raise ValueError("decisions and tickets must be non-empty and aligned")
    n = len(tickets)
    cat_correct = sum(d.category == t.category for d, t in zip(decisions, tickets))
    route_correct = sum(
        d.destination == t.gold_destination for d, t in zip(decisions, tickets)
    )
    per_cat: dict[str, float] = {}
    for cat in CATEGORIES:
        tp = sum(d.category == cat == t.category for d, t in zip(decisions, tickets))
        fp = sum(d.category == cat != t.category for d, t in zip(decisions, tickets))
        fn = sum(d.category != cat == t.category for d, t in zip(decisions, tickets))
        per_cat[cat] = _prf(tp, fp, fn)[2]

    def binary(pred, gold) -> tuple[float, float, float]:
        tp = sum(bool(p) and bool(g) for p, g in zip(pred, gold))
        fp = sum(bool(p) and not g for p, g in zip(pred, gold))
        fn = sum(not p and bool(g) for p, g in zip(pred, gold))
        return _prf(tp, fp, fn)

    u_prec, u_rec, _ = binary([d.urgent for d in decisions], [t.urgent for t in tickets])
    h_prec, h_rec, h_f1 = binary(
        [d.handoff for d in decisions], [t.needs_handoff for t in tickets]
    )
    auto = [(d, t) for d, t in zip(decisions, tickets) if not d.handoff]
    auto_acc = (
        sum(d.category == t.category for d, t in auto) / len(auto) if auto else 0.0
    )
    return Metrics(
        n=n,
        category_accuracy=cat_correct / n,
        macro_f1=sum(per_cat.values()) / len(per_cat),
        routing_accuracy=route_correct / n,
        urgent_precision=u_prec,
        urgent_recall=u_rec,
        handoff_precision=h_prec,
        handoff_recall=h_rec,
        handoff_f1=h_f1,
        coverage=len(auto) / n,
        auto_accuracy=auto_acc,
        per_category_f1=per_cat,
    )
