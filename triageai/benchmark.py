"""Train on the train split, pick the confidence threshold on dev, score test.

Run: python3 -m triageai.benchmark
"""
from __future__ import annotations

import time
from statistics import median

from .dataset import load_splits
from .metrics import Metrics, evaluate
from .router import BaselineRouter, TriageRouter

THRESHOLD_GRID = (0.30, 0.40, 0.50, 0.55, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99)


def build_router(splits) -> tuple[TriageRouter, float, Metrics]:
    """Fit on train; choose confidence threshold by dev handoff F1.

    Ties break toward higher coverage (fewer tickets sent to humans).
    Returns (router with chosen threshold, threshold, dev metrics).
    """
    train = splits["train"]
    best: tuple[float, float, float, Metrics] | None = None
    for threshold in THRESHOLD_GRID:
        router = TriageRouter(confidence_threshold=threshold).fit(
            [t.text for t in train], [t.category for t in train]
        )
        dev = splits["dev"]
        metrics = evaluate([router.decide(t.text) for t in dev], dev)
        key = (metrics.handoff_f1, metrics.coverage)
        if best is None or key > (best[0], best[1]):
            best = (metrics.handoff_f1, metrics.coverage, threshold, metrics)
    assert best is not None
    _, _, threshold, dev_metrics = best
    router = TriageRouter(confidence_threshold=threshold).fit(
        [t.text for t in train], [t.category for t in train]
    )
    return router, threshold, dev_metrics


def _row(name: str, system: str, baseline: str) -> str:
    return f"| {name} | {system} | {baseline} |"


def main() -> None:
    splits = load_splits()
    router, threshold, dev_metrics = build_router(splits)
    baseline = BaselineRouter()
    test = splits["test"]
    sys_decisions = [router.decide(t.text) for t in test]
    base_decisions = [baseline.decide(t.text) for t in test]
    sys_m = evaluate(sys_decisions, test)
    base_m = evaluate(base_decisions, test)

    print(f"train={len(splits['train'])} dev={len(splits['dev'])} test={len(test)}")
    print(f"chosen confidence threshold (dev handoff F1): {threshold:.2f}")
    print(f"dev: handoff F1={dev_metrics.handoff_f1:.3f} "
          f"coverage={dev_metrics.coverage:.3f} "
          f"category acc={dev_metrics.category_accuracy:.3f}")
    print(f"test gold: urgent={sum(t.urgent for t in test)} "
          f"needs_handoff={sum(t.needs_handoff for t in test)}")
    print()
    print("| Metric | triageai | naive-keyword |")
    print("|---|---|---|")
    rows = [
        ("Category accuracy", "category_accuracy"),
        ("Macro-F1 (category)", "macro_f1"),
        ("Routing accuracy (team or human)", "routing_accuracy"),
        ("Urgent precision", "urgent_precision"),
        ("Urgent recall", "urgent_recall"),
        ("Handoff precision", "handoff_precision"),
        ("Handoff recall", "handoff_recall"),
        ("Handoff F1", "handoff_f1"),
        ("Coverage (auto-routed fraction)", "coverage"),
        ("Auto-routed category accuracy", "auto_accuracy"),
    ]
    for label, attr in rows:
        print(_row(label, f"{getattr(sys_m, attr):.3f}", f"{getattr(base_m, attr):.3f}"))
    print()
    print("Per-category F1 (triageai): " + ", ".join(
        f"{c}={v:.3f}" for c, v in sorted(sys_m.per_category_f1.items())))
    print("Per-category F1 (baseline): " + ", ".join(
        f"{c}={v:.3f}" for c, v in sorted(base_m.per_category_f1.items())))

    # Latency: median of 5 passes over the test set, per ticket.
    for name, decide in (("triageai", router.decide), ("naive-keyword", baseline.decide)):
        per_pass = []
        for _ in range(5):
            start = time.perf_counter()
            for t in test:
                decide(t.text)
            per_pass.append((time.perf_counter() - start) / len(test) * 1e6)
        print(f"Latency per ticket, median of 5 passes ({name}): {median(per_pass):.0f} us")

    print()
    print("Sample test misses (triageai, first 10 category errors):")
    shown = 0
    for decision, ticket in zip(sys_decisions, test):
        if decision.category != ticket.category and shown < 10:
            print(f"  gold={ticket.category} pred={decision.category} "
                  f"conf={decision.confidence:.2f} handoff={decision.handoff} "
                  f":: {ticket.text[:110]}")
            shown += 1
    print("Sample missed handoffs (gold handoff, auto-routed, first 10):")
    shown = 0
    for decision, ticket in zip(sys_decisions, test):
        if ticket.needs_handoff and not decision.handoff and shown < 10:
            print(f"  gold={ticket.category} pred={decision.category} "
                  f"conf={decision.confidence:.2f} :: {ticket.text[:110]}")
            shown += 1


if __name__ == "__main__":
    main()
