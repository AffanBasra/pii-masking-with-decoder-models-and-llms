"""Find and mask entities in text. Plain Python, so it can be tested without a model."""
import json
import re

MASK = "[REDACTED]"
TYPES = ("PER", "EMAIL")
EMAIL = re.compile(r"[^\s@<>()\[\],;:\"]+@[\w-]+(?:\.[\w-]+)+")


def parse_entities(output_text):
    """Read (text, type) pairs from the first JSON list in a model's answer.

    Anything that is not a usable entity is skipped, so one bad item does not
    lose the good ones or crash the run.
    """
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\[", output_text):
        try:
            items, _ = decoder.raw_decode(output_text, match.start())
        except (ValueError, RecursionError):
            continue
        entities = []
        for item in items:
            if not isinstance(item, dict):
                continue
            text, kind = item.get("entity"), item.get("type")
            if not isinstance(text, str) or not isinstance(kind, str):
                continue
            text, kind = text.strip(), kind.strip().upper()
            if text and kind in TYPES:
                entities.append((text, kind))
        # an empty list is a real "nothing found"; a list like [1] is not the answer
        if not items or any(isinstance(item, dict) for item in items):
            return entities
    return []


def tag_tokens(entities, tokens):
    """Turn entities into BIO tags. Every place a name appears is tagged, not just the first."""
    tags = ["O"] * len(tokens)
    # longest first, so "John Smith" wins over "John"
    for text, kind in sorted(entities, key=lambda e: len(e[0].split()), reverse=True):
        words = text.split()
        size = len(words)
        for i in range(len(tokens) - size + 1):
            if tokens[i:i + size] == words and all(t == "O" for t in tags[i:i + size]):
                tags[i:i + size] = [f"B-{kind}"] + [f"I-{kind}"] * (size - 1)
    return tags


def find_spans(text, entities):
    """Find every place an entity appears, as (start, end) pairs.

    Matches inside longer words count too. Hiding a bit too much is safer than
    leaving "John" visible in "JohnSmith", and some scripts have no spaces.
    """
    return [
        (m.start(), m.start() + len(entity))
        for entity, _ in entities
        for m in re.finditer(f"(?={re.escape(entity)})", text)  # lookahead finds overlaps
    ]


def _merge(text, spans):
    """Join spans that touch, or sit one character apart on the same line."""
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1] + 1 and text[merged[-1][1]:start] != "\n":
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def mask_spans(text, spans):
    """Replace spans with the mask.

    A span that touches an email address grows to cover all of it, so a model
    that finds only "john.smith@clinic" does not leave ".com" behind.
    """
    emails = [m.span() for m in EMAIL.finditer(text)]
    grown = []
    for start, end in _merge(text, spans):
        # some tokenizers include the space before a word
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start == end:
            continue
        for email_start, email_end in emails:
            if start < email_end and email_start < end:
                start, end = min(start, email_start), max(end, email_end)
        grown.append((start, end))

    for start, end in reversed(_merge(text, grown)):
        text = text[:start] + MASK + text[end:]
    return text
