"""
Query processing
----------------
Turns a question into a keyword-search expression that finds more of the
right passages, without a model.

Non-programmer explanation:
A keyword search only finds the words you typed.  Three cheap, well-tested
steps close most of the gap:

  1. Drop filler words ("what", "is", "the"): they match everything.
  2. Abbreviations: a question about "PRF" should also find passages that
     spell out "pulse repetition frequency", and the other way round.  The
     pairs come from the documents themselves (the index's glossary), so
     nothing is guessed.
  3. Closeness: passages where the question's words appear next to each
     other ("noise figure") rank above passages that merely contain both
     words somewhere.

Everything here returns SQLite FTS5 MATCH syntax; every term is quoted, so
no user text can change the structure of the expression.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

STOPWORDS = frozenset({
    "a", "about", "after", "all", "also", "am", "an", "and", "any", "are", "as",
    "at", "be", "because", "been", "before", "being", "between", "both", "but",
    "by", "can", "could", "did", "do", "does", "doing", "each", "explain", "for",
    "from", "give", "had", "has", "have", "having", "how", "i", "if", "in",
    "into", "is", "it", "its", "me", "more", "most", "my", "of", "on", "or",
    "other", "our", "please", "should", "so", "some", "such", "tell", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "those", "through", "to", "under", "up", "us", "use", "used", "using",
    "very", "was", "we", "were", "what", "when", "where", "which", "while",
    "who", "whom", "why", "will", "with", "would", "you", "your",
})

_CAMEL_1 = re.compile(r"([a-z])([A-Z])")
_CAMEL_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_SEPARATORS = re.compile(r"[_\-./\\:]")
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9&]{1,9}s?\b")

MAX_TERMS = 24            # a pasted paragraph must not become a 300-term query
MAX_EXPANSIONS = 6
NEAR_DISTANCE = 3         # words allowed between two question words


def tokenize(text: str) -> List[str]:
    """Lower-case word tokens, split the way the index splits them."""
    out = _SEPARATORS.sub(" ", text or "")
    out = _CAMEL_1.sub(r"\1 \2", out)
    out = _CAMEL_2.sub(r"\1 \2", out)
    return [t.lower() for t in _TOKEN.findall(out)]


def content_terms(text: str, limit: int = MAX_TERMS) -> List[str]:
    """Question words worth searching for, in order, without repeats."""
    tokens = tokenize(text)
    kept = [t for t in tokens if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]
    if not kept:
        kept = tokens           # a query made only of filler words
    seen = set()
    out = []
    for token in kept:
        if token not in seen:
            seen.add(token)
            out.append(token)
        if len(out) >= limit:
            break
    return out


def _quote(token: str) -> str:
    return '"' + token.replace('"', "") + '"'


def find_acronyms(query: str) -> List[str]:
    """Upper-case abbreviations as typed in the question ("PRF", "SNRs")."""
    found = []
    for match in _ACRONYM.finditer(query or ""):
        word = match.group(0)
        if word.endswith("s") and word[:-1].isupper():
            word = word[:-1]
        if word not in found:
            found.append(word)
    return found


def expand_with_glossary(
    query: str, glossary: Optional[Dict[str, List[str]]],
) -> Tuple[List[str], List[str]]:
    """Extra search material from the documents' own abbreviation list.

    Returns ``(long_forms, short_forms)``: the long forms of abbreviations
    used in the question, and the abbreviations of long forms used in it.
    """
    if not glossary:
        return [], []
    long_forms: List[str] = []
    for short in find_acronyms(query):
        for long_form in glossary.get(short.upper(), [])[:2]:
            if long_form not in long_forms:
                long_forms.append(long_form)
    short_forms: List[str] = []
    flat = " " + " ".join(tokenize(query)) + " "
    if len(flat) > 6:
        for short, forms in glossary.items():
            for long_form in forms:
                needle = " " + " ".join(tokenize(long_form)) + " "
                if len(needle) > 8 and needle in flat and short not in short_forms:
                    short_forms.append(short)
    return long_forms[:MAX_EXPANSIONS], short_forms[:MAX_EXPANSIONS]


def build_match_expression(
    query: str,
    glossary: Optional[Dict[str, List[str]]] = None,
    proximity: bool = True,
) -> str:
    """FTS5 MATCH expression for a natural-language question.

    Always returns a usable expression; ``'""'`` when the question has no
    searchable words.
    """
    terms = content_terms(query)
    if not terms:
        return '""'
    parts: List[str] = [_quote(t) for t in terms]

    if proximity and len(terms) >= 2:
        # Adjacent question words found close together score again.
        ordered = [t for t in tokenize(query) if t in set(terms)]
        seen_pairs = set()
        for first, second in zip(ordered, ordered[1:]):
            if first == second or (first, second) in seen_pairs:
                continue
            seen_pairs.add((first, second))
            parts.append(f"NEAR({_quote(first)} {_quote(second)}, {NEAR_DISTANCE})")
            if len(seen_pairs) >= 8:
                break

    long_forms, short_forms = expand_with_glossary(query, glossary)
    present = set(terms)
    for long_form in long_forms:
        words = [w for w in tokenize(long_form) if w not in STOPWORDS]
        if len(words) >= 2:
            parts.append("NEAR(" + " ".join(_quote(w) for w in words) + f", {NEAR_DISTANCE + 1})")
        elif words and words[0] not in present:
            parts.append(_quote(words[0]))
    for short in short_forms:
        token = short.lower()
        if token not in present:
            parts.append(_quote(token))
            present.add(token)
    return " OR ".join(parts)


# Measured on a 62-question set over a technical library of 90,000 passages
# (2026-12): the expanded query alone ranked the right passage first for 18
# questions and in the first five for 38; the plain query for 21 and 44;
# the two fused as below for 22 and 46.  Expansion finds passages the plain
# words miss, but with a full vote it also promotes glossary pages and
# common word pairs over the passage that answers the question.
EXPANSION_WEIGHT = 0.5
EXPANSION_RANK_K = 10


def fuse_second_opinion(
    primary: Sequence[Tuple[int, float]],
    secondary: Sequence[Tuple[int, float]],
    weight: float = EXPANSION_WEIGHT,
    rank_k: int = EXPANSION_RANK_K,
) -> List[Tuple[int, float]]:
    """Merge two ranked (id, score) lists; ``secondary`` votes with ``weight``.

    Order comes from reciprocal ranks.  Scores stay on the scale of the
    inputs (the primary list's score where it has one) and never rise down
    the list, so callers that read them as keyword scores still can.
    """
    if not secondary or weight <= 0:
        return list(primary)
    if not primary:
        return list(secondary)
    votes: Dict[int, float] = {}
    score: Dict[int, float] = {}
    for ranked, share in ((secondary, weight), (primary, 1.0)):
        for position, (key, value) in enumerate(ranked):
            votes[key] = votes.get(key, 0.0) + share / (rank_k + position + 1)
            score[key] = float(value)          # primary is last: its score wins
    order = sorted(votes, key=lambda key: (-votes[key], -score[key]))
    merged: List[Tuple[int, float]] = []
    ceiling = float("inf")
    for key in order:
        ceiling = min(ceiling, score[key])
        merged.append((key, ceiling))
    return merged


def query_variants(query: str, glossary: Optional[Dict[str, List[str]]] = None) -> List[str]:
    """The question plus rewrites with abbreviations spelled out or shortened.

    For the embedding side of hybrid search: a vector for "PRF" alone sits
    far from passages that only use the long form.
    """
    variants = [query]
    long_forms, short_forms = expand_with_glossary(query, glossary)
    if long_forms or short_forms:
        extra = "; ".join(long_forms + short_forms)
        variants.append(f"{query} ({extra})")
    return variants


def token_set(text: str, limit: int = 400) -> frozenset:
    """Content words of a passage, for overlap comparisons."""
    return frozenset(t for t in tokenize(text)[:limit] if t not in STOPWORDS and len(t) > 2)


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    set_a, set_b = set(a), set(b)
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def lexical_overlap(query_terms: Sequence[str], text: str) -> float:
    """Share of the question's words that a passage contains (0-1)."""
    if not query_terms:
        return 0.0
    words = set(tokenize(text))
    return sum(1 for t in query_terms if t in words) / len(query_terms)
