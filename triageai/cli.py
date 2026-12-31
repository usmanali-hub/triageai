"""CLI: route one ticket, or run the benchmark."""
from __future__ import annotations

import argparse
import json

from .benchmark import build_router
from .dataset import load_splits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="triageai", description=__doc__)
    parser.add_argument("ticket", nargs="*", help="ticket text to route")
    parser.add_argument("--benchmark", action="store_true",
                        help="run the labelled benchmark instead")
    args = parser.parse_args(argv)
    if args.benchmark:
        from .benchmark import main as benchmark_main

        benchmark_main()
        return 0
    text = " ".join(args.ticket).strip()
    if not text:
        text = ("I was charged twice for my Pro plan and this is urgent, "
                "we have a deadline today.")
    router, threshold, _ = build_router(load_splits())
    d = router.decide(text)
    print(json.dumps({
        "ticket": text,
        "category": d.category,
        "confidence": round(d.confidence, 3),
        "runner_up": d.runner_up,
        "destination": d.destination,
        "priority_score": d.priority.score,
        "priority_level": d.priority.level,
        "urgent": d.urgent,
        "handoff": d.handoff,
        "handoff_reasons": list(d.reasons),
        "confidence_threshold": threshold,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
