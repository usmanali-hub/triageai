"""Demo: route a few tickets end to end, then print benchmark headline."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from triageai import BaselineRouter, evaluate, load_splits
from triageai.benchmark import build_router

TICKETS = [
    "I was charged twice for my Pro plan this month, please check the duplicate charge.",
    "The parcel has been in transit for a week and the arrival date keeps slipping.",
    "It would be great if the dashboard supported dark mode. Please consider adding it.",
    "Production is down and the entire team cannot work, the app crashes on login.",
    "My invoice looks wrong, my card number is 4242 4242 4242 4242 if that helps.",
    "Something is wrong with my stuff, can you look into it?",
    "Please let me talk to a human about my locked account and password reset.",
]


def main() -> None:
    splits = load_splits()
    router, threshold, _ = build_router(splits)
    print(f"confidence threshold chosen on dev split: {threshold:.2f}\n")
    for text in TICKETS:
        d = router.decide(text)
        print(f"ticket: {text}")
        print(f"  -> category={d.category} conf={d.confidence:.2f} "
              f"destination={d.destination} priority={d.priority.level} "
              f"({d.priority.score}) handoff={d.handoff} reasons={list(d.reasons)}")
    test = splits["test"]
    sys_m = evaluate([router.decide(t.text) for t in test], test)
    base_m = evaluate([BaselineRouter().decide(t.text) for t in test], test)
    print(f"\nheld-out test ({len(test)} tickets): "
          f"category acc {sys_m.category_accuracy:.3f} vs baseline "
          f"{base_m.category_accuracy:.3f}; handoff F1 {sys_m.handoff_f1:.3f} vs "
          f"{base_m.handoff_f1:.3f}; coverage {sys_m.coverage:.3f}")
    print("full table: python3 -m triageai.benchmark")


if __name__ == "__main__":
    main()
