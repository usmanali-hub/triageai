# triageai

Support tickets routed with human handoff: a hand-written multinomial Naive Bayes classifier sorts tickets into six categories and routes them to teams, rule-based priority scoring flags urgency, and low-confidence, sensitive, critical, or explicit-human tickets are handed to a human with a named reason — scored on a labelled synthetic dataset with held-out phrasings against a naive keyword baseline. Python standard library only. **No LLM, no embeddings, no external service**: every decision traces to word counts or a named rule.

## How it works

1. **Tokenizer** (`triageai/tokenizer.py`) — lowercase word tokens, stopwords dropped, long digit runs collapsed to `<num>` (card/order numbers never become features), and a crude suffix stemmer (`ies→y`, `-ing`, `-ed`, `-es`, `-s`) so *charged/charge*-style forms share a token. Adjacent bigrams were tried and scored worse on the dev split (sparse bigrams from held-out phrasings mostly miss), so features are stemmed unigrams only.
2. **Classifier** (`triageai/classifier.py`) — multinomial Naive Bayes (Laplace smoothing, α=0.1) over six categories: `billing`, `technical`, `account_access`, `shipping`, `feature_request`, `refund_return`. It returns a posterior-style confidence, the runner-up category, the margin, and the fraction of content words seen in training vocabulary.
3. **Priority and sensitive content** (`triageai/priority.py`) — weighted urgency phrases ("production is down" +60, "deadline today" +40, "urgent" +35, all-caps +10, …) sum to a 0–100 score and a level (`low`/`normal`/`high`/`critical`); `high`+ counts as urgent. Sensitive detectors flag card numbers, SSN-shaped numbers, shared passwords/PINs, legal threats, fraud/unauthorized access, and chargebacks. Explicit human requests ("talk to a human", "call me back", …) are matched separately.
4. **Router** (`triageai/router.py`) — a ticket auto-routes to the team owning its category (`billing→finance`, `technical→technical_support`, `account_access→identity_access`, `shipping→logistics`, `feature_request→product`, `refund_return→returns`) **unless** a handoff rule fires, in which case it goes to `human_triage` with reasons attached: sensitive content, explicit human request, critical priority, confidence below threshold, near-tie margin (<0.10), mostly-unknown vocabulary (<35% known words), or an empty/too-short ticket. The confidence threshold is not hand-picked: the benchmark selects it on the dev split by handoff F1 (ties break toward higher coverage); it chose **0.55**.
5. **Naive keyword baseline** (`BaselineRouter`) — first category in a fixed order with any keyword present wins (billing is checked before refund, so "charged, want a refund" routes to billing), urgent only if the ticket literally says *urgent/asap*, handoff only on an explicit human request, no confidence and no sensitive-content check. It auto-routes almost everything.
6. **Dataset** (`triageai/dataset.py`) — deterministic, seeded, author-written synthetic tickets: train 1,800 / dev 360 / test 600, balanced across categories. **Train and held-out splits use different template pools** (18 train templates per category; 6 held-out phrasings per category that the classifier never trains on), so dev/test measure some phrasing generalization rather than template memorization. Tickets get seeded modifiers: urgency suffixes (18%, including critical ones gold-labelled for handoff and some phrasings outside the priority lexicon), sensitive suffixes (6%, some outside the detectors), human requests (4%), vague/multi-issue tickets (6% of held-out, gold handoff), secondary-topic distractors, letter-swap typos, and occasional all-caps. Gold labels per ticket: category, urgent, needs-handoff (114 urgent and 108 needs-handoff in test).

## Results

Held-out test split (600 tickets), threshold chosen on dev only. Fully deterministic except latency (this machine, median of 5 passes; order-of-magnitude).

| Metric | triageai | naive-keyword |
|---|---|---|
| Category accuracy | 517/600 = 0.862 | 197/600 = 0.328 |
| Macro-F1 (category) | 0.862 | 0.305 |
| Routing accuracy (team or human) | 488/600 = 0.813 | 182/600 = 0.303 |
| Urgent precision | 1.000 (65 TP, 0 FP) | 1.000 (12 TP, 0 FP) |
| Urgent recall | 65/114 = 0.570 | 12/114 = 0.105 |
| Handoff precision | 0.729 (62 TP, 23 FP) | 1.000 (15 TP, 0 FP) |
| Handoff recall | 62/108 = 0.574 | 15/108 = 0.139 |
| Handoff F1 | 0.642 | 0.244 |
| Coverage (auto-routed fraction) | 515/600 = 0.858 | 585/600 = 0.975 |
| Auto-routed category accuracy | 444/515 = 0.862 | 193/585 = 0.330 |
| Latency per ticket, median | ~85 µs | ~15 µs |

Per-category F1 (triageai): feature_request 0.963, billing 0.875, technical 0.852, account_access 0.836, shipping 0.827, refund_return 0.821. Baseline per-category F1 ranges 0.069 (shipping — its keywords lose to billing/technical checked earlier) to 0.528 (refund_return).

Reading the numbers honestly:

- **Auto-routed accuracy (0.862) equals overall category accuracy (0.862).** The handoff rules are not selectively catching the classifier's errors — they catch sensitive/critical/human tickets and some low-confidence ones, but many wrong predictions are confident (see failure modes), so coverage is bought without an accuracy gain on what remains. That is the weakest part of the design as measured.
- **Handoff recall 0.574 is the headline limit.** 46 of 108 gold-handoff tickets were auto-routed. The baseline's handoff precision 1.000 is trivial: it hands off only 15 tickets, all explicit human requests, and misses the other 93.
- **Urgent precision 1.000 for both systems is a synthetic-data artifact**: urgency signals in the data come from the same suffix pool the lexicon was written against, so nothing non-urgent contains them. Urgent recall (0.570) is the informative number — urgency phrased outside the lexicon is missed.
- **0.862 category accuracy is on single-author synthetic templates.** Held-out phrasings help, but the held-out templates still share domain vocabulary with training by construction. Real tickets (threads, quoted replies, attachments, product-specific jargon, non-English text) would score lower, by an unknown amount.

Reproduce: `python3 -m triageai.benchmark` (prints this table plus named sample misses).

## Failure modes

The benchmark prints sample misses; the real categories found:

- **Confident vagueness.** "Something is wrong with my stuff, can you look into it?" is gold handoff, but the classifier calls it `technical` at 0.99 confidence and auto-routes it. Naive Bayes posteriors are overconfident on short generic text, so the confidence threshold does not catch the tickets a human most needs to see. Same for "It does not work like it did before. Please fix it." (0.98, auto-routed).
- **Multi-issue tickets.** "I cannot get in and the invoice looks wrong too, everything is broken" (gold: account_access + handoff) predicts `billing` at 0.92 and auto-routes to finance. One label per ticket cannot represent two problems, and the margin rule does not fire because one topic's words dominate.
- **Sensitive phrasing outside the detectors.** "I will report this to the regulators…" and "A stranger seems to be using my login…" are gold handoff and auto-route: no card/SSN shape, no lexicon phrase. Rule lists only catch the sensitive phrasings someone thought to write down.
- **Urgency outside the lexicon.** "We need this sorted before the board meeting this afternoon", "Our clients are waiting on us and every hour costs us money", and "The launch is tomorrow morning and this is in the way" are gold urgent and score `low`. This is most of the urgent-recall gap (49 missed).
- **Held-out phrasing confusion.** "The verification code text message never reaches my phone" (account_access) predicts `technical` at 0.99; "It takes a full minute to open any project since Tuesday" (technical) predicts `refund_return`; "I need this order sent to our other office instead of home" (shipping) predicts `refund_return` when a distractor mentions a return label. Shipping↔refund_return is the most confused pair — they share *parcel/box/item/order* vocabulary.
- **Distractors and typos.** A secondary mention ("Login worked fine this morning") or a letter-swap typo in a key word can flip a short ticket, because every content word votes and there is no notion of the main clause.
- **Synthetic, single-author data.** Templates, modifiers, gold handoff rules, and the system's lexicons were all written by the same author; the held-out template split limits but does not remove that circularity. There are no real customer tickets, no thread context, no customer history, no language other than English, and "handoff" is a label, not an actual queue with staffing or SLA consequences.

## Design decisions

- **Handoff is a destination with reasons, not a flag.** Every handoff carries machine-readable reasons (`sensitive:card_number_in_ticket`, `low_confidence:0.41<0.55`, `critical_priority`, …) so a human queue can sort by why, and the benchmark can count which rules fire.
- **Threshold tuned on dev, reported on test.** The confidence threshold is selected by dev handoff F1 from a fixed grid, never by looking at test. Dev chose 0.55 (dev handoff F1 0.677, coverage 0.825).
- **Sensitive and critical rules override confidence.** A card number in a ticket hands off even at 1.00 category confidence; the category can be certain while the ticket still must not be auto-handled.
- **Held-out templates, not just held-out rows.** Splitting rows from one template pool would report near-memorization accuracy. Separate phrasing pools for train vs dev/test keep the number meaningful, at the cost of a lower headline.
- **Baseline is naive on purpose, but not crippled.** It uses reasonable keywords; its failures come from fixed-order first-match, no confidence, and no sensitive check — exactly the gaps the real router is meant to close. Its 0.975 coverage next to 0.330 auto-routed accuracy is the "route everything, be wrong quietly" failure in one line.
- **Standard library only.** `re`, `math`, `collections`, dataclasses. No model downloads, no network; training 1,800 tickets and routing 600 takes well under a second.

## How to run

Requires Python 3.10+. No dependencies to install.

```bash
# Labelled benchmark vs the naive baseline, with sample misses named
python3 -m triageai.benchmark

# Route one ticket (JSON decision)
python3 -m triageai "I cannot log in, my password reset email never arrives"

# Demo: seven tickets end to end plus headline metrics
python3 examples/demo.py

# Tests (67)
python3 -m unittest discover
```

As a library:

```python
from triageai import load_splits
from triageai.benchmark import build_router

router, threshold, dev_metrics = build_router(load_splits())
d = router.decide("I was charged twice and this is urgent, deadline today.")
print(d.category, d.destination, d.priority.level, d.handoff, d.reasons)
```

## Limits

Synthetic single-author data with held-out phrasings, not real tickets; Naive Bayes confidence is overconfident on vague text, so handoff recall (0.574) and urgent recall (0.570) are the binding constraints; sensitive/urgency detection is a phrase list and misses unlisted phrasings; one category per ticket, no thread or customer context, English only; routing is a decision object, not an integration with any helpdesk. It demonstrates and measures a classify-prioritize-handoff pipeline against a baseline; it is not a production triage system, and its numbers do not transfer to real ticket queues.
