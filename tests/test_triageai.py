import unittest

from triageai import (
    BaselineRouter, MultinomialNB, TriageRouter, evaluate, load_splits,
    score_priority, sensitive_reasons, tokenize, wants_human,
)
from triageai.classifier import KeywordBaseline
from triageai.dataset import Ticket, generate
from triageai.router import Decision
from triageai.priority import Priority
from triageai.tokenizer import stem


def small_router(**kw):
    texts = [
        "invoice charged twice billing payment",
        "invoice total wrong subscription charge",
        "app crashes error bug broken",
        "error message screen blank crash",
        "password login locked account sign",
        "cannot log in password reset account",
        "package delivery tracking shipment arrived",
        "parcel delivered late courier box",
        "please add feature request suggestion",
        "would love feature add roadmap",
        "refund return money back exchange",
        "return item refund label",
    ]
    labels = ["billing", "billing", "technical", "technical",
              "account_access", "account_access", "shipping", "shipping",
              "feature_request", "feature_request", "refund_return",
              "refund_return"]
    return TriageRouter(**kw).fit(texts, labels)


class TestTokenizer(unittest.TestCase):
    def test_lowercases(self):
        self.assertIn("invoice", tokenize("INVOICE Wrong"))

    def test_drops_stopwords(self):
        self.assertNotIn("the", tokenize("the invoice"))

    def test_empty(self):
        self.assertEqual(tokenize(""), [])

    def test_none_like_blank(self):
        self.assertEqual(tokenize("   !!!  "), [])

    def test_long_digits_collapsed(self):
        self.assertIn("<num>", tokenize("order 12345678 please"))

    def test_short_digits_kept(self):
        self.assertIn("42", tokenize("error 42 happened"))

    def test_punctuation_split(self):
        toks = tokenize("well-known, broken!")
        self.assertIn("well", toks)
        self.assertIn("broken", toks)

    def test_stem_ing(self):
        self.assertEqual(stem("loading"), "load")

    def test_stem_ed(self):
        self.assertEqual(stem("charged"), "charg")

    def test_stem_ies(self):
        self.assertEqual(stem("deliveries"), "delivery")

    def test_stem_keeps_ss(self):
        self.assertEqual(stem("access"), "access")

    def test_stem_short_word_unchanged(self):
        self.assertEqual(stem("app"), "app")


class TestClassifier(unittest.TestCase):
    def setUp(self):
        self.nb = MultinomialNB().fit(
            ["invoice charge billing", "app crash error", "package delivery late"],
            ["billing", "technical", "shipping"],
        )

    def test_predicts_billing(self):
        self.assertEqual(self.nb.predict("invoice charge wrong").category, "billing")

    def test_predicts_technical(self):
        self.assertEqual(self.nb.predict("app crash again").category, "technical")

    def test_confidence_between_0_and_1(self):
        p = self.nb.predict("invoice")
        self.assertGreater(p.confidence, 0)
        self.assertLessEqual(p.confidence, 1)

    def test_posterior_sums_to_one(self):
        p = self.nb.predict("invoice crash package")
        self.assertAlmostEqual(sum(p.scores.values()), 1.0, places=6)

    def test_runner_up_present(self):
        p = self.nb.predict("invoice charge")
        self.assertIsNotNone(p.runner_up)
        self.assertNotEqual(p.runner_up, p.category)

    def test_margin_nonnegative(self):
        self.assertGreaterEqual(self.nb.predict("invoice").margin, 0)

    def test_unknown_words_low_known_ratio(self):
        self.assertEqual(self.nb.predict("zebra quantum banana").known_ratio, 0.0)

    def test_known_words_ratio_one(self):
        self.assertEqual(self.nb.predict("invoice charge").known_ratio, 1.0)

    def test_empty_text_still_predicts(self):
        p = self.nb.predict("")
        self.assertIn(p.category, ("billing", "technical", "shipping"))

    def test_unfitted_raises(self):
        with self.assertRaises(RuntimeError):
            MultinomialNB().predict("invoice")

    def test_fit_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            MultinomialNB().fit(["a"], ["billing", "technical"])

    def test_fit_empty_raises(self):
        with self.assertRaises(ValueError):
            MultinomialNB().fit([], [])

    def test_bad_alpha_raises(self):
        with self.assertRaises(ValueError):
            MultinomialNB(alpha=0)

    def test_deterministic(self):
        a = self.nb.predict("invoice crash")
        b = self.nb.predict("invoice crash")
        self.assertEqual(a, b)


class TestKeywordBaseline(unittest.TestCase):
    def test_billing_keyword_wins_first(self):
        # Fixed order: billing is checked before refund, even for a refund ask.
        p = KeywordBaseline().predict("I was charged and want a refund")
        self.assertEqual(p.category, "billing")

    def test_no_keyword_defaults_technical(self):
        self.assertEqual(KeywordBaseline().predict("hello there friend").category,
                         "technical")

    def test_shipping_keyword(self):
        self.assertEqual(KeywordBaseline().predict("where is my delivery").category,
                         "shipping")


class TestPriority(unittest.TestCase):
    def test_plain_ticket_low(self):
        self.assertEqual(score_priority("please send the invoice copy").level, "low")

    def test_urgent_word_raises(self):
        p = score_priority("this is urgent and blocking us, deadline today")
        self.assertTrue(p.urgent)

    def test_production_down_critical_with_team(self):
        p = score_priority("production is down and the entire team cannot work")
        self.assertEqual(p.level, "critical")

    def test_score_capped_at_100(self):
        p = score_priority("urgent asap emergency critical immediately deadline today "
                           "production is down entire team cannot work")
        self.assertLessEqual(p.score, 100)

    def test_signals_recorded(self):
        self.assertIn("urgent", score_priority("urgent please").signals)

    def test_all_caps_adds_points(self):
        plain = score_priority("the invoice total is wrong and needs fixing today")
        caps = score_priority("THE INVOICE TOTAL IS WRONG AND NEEDS FIXING TODAY")
        self.assertGreater(caps.score, plain.score)

    def test_unknown_urgency_phrasing_missed(self):
        # Known failure mode: urgency without lexicon words scores low.
        p = score_priority("we need this before the board meeting this afternoon")
        self.assertFalse(p.urgent)


class TestSensitive(unittest.TestCase):
    def test_card_number_detected(self):
        self.assertIn("card_number_in_ticket",
                      sensitive_reasons("my card is 4242 4242 4242 4242"))

    def test_ssn_detected(self):
        self.assertIn("ssn_in_ticket", sensitive_reasons("ssn 123-45-6789 here"))

    def test_password_shared_detected(self):
        self.assertIn("credential_shared", sensitive_reasons("my password is secret1"))

    def test_legal_detected(self):
        self.assertIn("legal_threat", sensitive_reasons("my lawyer will call you"))

    def test_fraud_detected(self):
        self.assertIn("fraud_or_unauthorized",
                      sensitive_reasons("unauthorized charges on my account"))

    def test_clean_ticket_no_reasons(self):
        self.assertEqual(sensitive_reasons("please send my invoice copy"), ())

    def test_order_number_not_card(self):
        self.assertNotIn("card_number_in_ticket",
                         sensitive_reasons("order 12345678 has not arrived"))

    def test_wants_human(self):
        self.assertTrue(wants_human("please let me talk to a human"))

    def test_wants_human_false(self):
        self.assertFalse(wants_human("please fix the crash"))


class TestRouter(unittest.TestCase):
    def setUp(self):
        self.router = small_router()

    def test_routes_billing_to_finance(self):
        d = self.router.decide("invoice charged twice billing payment wrong")
        self.assertEqual(d.destination, "finance")
        self.assertFalse(d.handoff)

    def test_routes_shipping_to_logistics(self):
        d = self.router.decide("package delivery tracking shipment late")
        self.assertEqual(d.destination, "logistics")

    def test_empty_ticket_hands_off(self):
        d = self.router.decide("")
        self.assertTrue(d.handoff)
        self.assertEqual(d.destination, "human_triage")

    def test_short_ticket_hands_off(self):
        self.assertTrue(self.router.decide("help").handoff)

    def test_unknown_words_hand_off(self):
        d = self.router.decide("zebra quantum banana telescope volcano")
        self.assertTrue(d.handoff)

    def test_card_number_hands_off(self):
        d = self.router.decide(
            "invoice charged twice, my card is 4242 4242 4242 4242")
        self.assertTrue(d.handoff)
        self.assertTrue(any("card_number" in r for r in d.reasons))

    def test_human_request_hands_off(self):
        d = self.router.decide("invoice billing wrong, let me talk to a human")
        self.assertTrue(d.handoff)

    def test_critical_hands_off(self):
        d = self.router.decide(
            "app crashes error, production is down and the entire team cannot work")
        self.assertTrue(d.handoff)
        self.assertIn("critical_priority", d.reasons)

    def test_high_threshold_hands_off_more(self):
        strict = small_router(confidence_threshold=0.999)
        d = strict.decide("invoice package feature")
        self.assertTrue(d.handoff)

    def test_all_caps_ticket_still_classified(self):
        d = self.router.decide("INVOICE CHARGED TWICE BILLING PAYMENT WRONG")
        self.assertEqual(d.category, "billing")

    def test_reasons_empty_when_auto_routed(self):
        d = self.router.decide("refund return money back exchange item")
        if not d.handoff:
            self.assertEqual(d.reasons, ())


class TestBaselineRouter(unittest.TestCase):
    def test_always_auto_routes_without_human_request(self):
        d = BaselineRouter().decide("my card is 4242 4242 4242 4242 and invoice wrong")
        self.assertFalse(d.handoff)  # baseline has no sensitive check

    def test_human_request_hands_off(self):
        self.assertTrue(BaselineRouter().decide("talk to a human please").handoff)

    def test_urgent_only_on_literal_word(self):
        self.assertFalse(BaselineRouter().decide(
            "production is down, deadline today").urgent)
        self.assertTrue(BaselineRouter().decide("urgent invoice").urgent)


class TestDatasetAndMetrics(unittest.TestCase):
    def test_splits_sizes(self):
        splits = load_splits()
        self.assertEqual(len(splits["train"]), 1800)
        self.assertEqual(len(splits["dev"]), 360)
        self.assertEqual(len(splits["test"]), 600)

    def test_deterministic_generation(self):
        a = generate("test", 5, seed=7)
        b = generate("test", 5, seed=7)
        self.assertEqual(a, b)

    def test_categories_balanced_in_train(self):
        from collections import Counter
        counts = Counter(t.category for t in load_splits()["train"])
        self.assertTrue(all(v == 300 for v in counts.values()))

    def test_gold_destination_handoff(self):
        t = Ticket("x", "billing", False, True, "test")
        self.assertEqual(t.gold_destination, "human_triage")

    def test_gold_destination_team(self):
        t = Ticket("x", "shipping", False, False, "test")
        self.assertEqual(t.gold_destination, "logistics")

    def test_evaluate_perfect(self):
        tickets = [Ticket("a", "billing", True, False, "test"),
                   Ticket("b", "shipping", False, True, "test")]
        decisions = [
            Decision("billing", 0.9, None, 0.8, "finance",
                     Priority(60, "high", ()), False, ()),
            Decision("shipping", 0.9, None, 0.8, "human_triage",
                     Priority(10, "low", ()), True, ("x",)),
        ]
        m = evaluate(decisions, tickets)
        self.assertEqual(m.category_accuracy, 1.0)
        self.assertEqual(m.routing_accuracy, 1.0)
        self.assertEqual(m.handoff_precision, 1.0)
        self.assertEqual(m.coverage, 0.5)
        self.assertEqual(m.auto_accuracy, 1.0)

    def test_evaluate_mismatch_raises(self):
        with self.assertRaises(ValueError):
            evaluate([], [Ticket("a", "billing", False, False, "test")])

    def test_system_beats_baseline_on_test(self):
        from triageai.benchmark import build_router
        splits = load_splits()
        router, _, _ = build_router(splits)
        test = splits["test"]
        sys_m = evaluate([router.decide(t.text) for t in test], test)
        base_m = evaluate([BaselineRouter().decide(t.text) for t in test], test)
        self.assertGreater(sys_m.category_accuracy, base_m.category_accuracy)
        self.assertGreater(sys_m.handoff_f1, base_m.handoff_f1)
        self.assertGreater(sys_m.urgent_recall, base_m.urgent_recall)
        self.assertLess(sys_m.coverage, base_m.coverage)


if __name__ == "__main__":
    unittest.main()
