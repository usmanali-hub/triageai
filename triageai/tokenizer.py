"""Tokenization for ticket text. Standard library only."""
from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

STOPWORDS = frozenset(
    """
    a an the and or but if then else of at by for with about into through after
    over between out against during without before under around among i me my
    we our you your he she it its they them their this that these those am is
    are was were be been being have has had do does did will would shall should
    can could may might must to from in on as so than too very just please
    hi hello thanks thank regards sincerely team support help
    """.split()
)


def stem(word: str) -> str:
    """Crude suffix stemmer: charged/charge-ish forms share a token.

    Deliberately tiny (ies->y, -ing, -ed, -es, -s); it is not Porter and
    will mangle some words, but on the dev split it beat no stemming.
    """
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    for suffix in ("ing", "ed", "es"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[:-len(suffix)]
    if word.endswith("s") and not word.endswith("ss") and len(word) >= 5:
        return word[:-1]
    return word


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    """Lowercase, lightly stemmed word tokens; punctuation/case discarded.

    Numbers are kept (order ids, amounts) but long digit runs are collapsed
    to a single ``<num>`` token so card/order numbers do not become features.
    """
    if not text:
        return []
    tokens = []
    for tok in _TOKEN_RE.findall(text.lower()):
        if tok.isdigit() and len(tok) >= 5:
            tok = "<num>"
        if drop_stopwords and tok in STOPWORDS:
            continue
        tokens.append(stem(tok) if tok.isalpha() else tok)
    return tokens


def features(text: str) -> list[str]:
    """Classifier features: stemmed unigrams.

    Adjacent bigrams were tried and scored worse on the dev split
    (sparse bigrams from held-out phrasings mostly miss), so they are
    not used.
    """
    return tokenize(text)
