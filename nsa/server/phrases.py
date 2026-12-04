"""Tiny phrase matching shared by watches and expectations: content words with light stemming and a small synonym table."""
from __future__ import annotations

import re

_STOP = {"the", "a", "an", "to", "in", "on", "of", "is", "are", "if", "when", "again", "for", "any", "it", "that", "and", "or", "at", "frame", "scene"}
_SYN = {"leaves": "left", "leave": "left", "leaving": "left", "gone": "left", "exits": "left", "exit": "left", "appears": "appeared", "appear": "appeared", "arrives": "appeared", "arrive": "appeared",
        "enters": "appeared", "enter": "appeared", "new": "appeared", "moves": "moved", "move": "moved", "moving": "moved", "movement": "moved", "motion": "moved"}
PHRASE_RE = r"[a-z0-9][a-z0-9 \-]{2,59}"


def canon(word: str) -> str:
    word = _SYN.get(word, word)
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def content_words(text: str) -> list[str]:
    return [canon(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]


def matches(need: list[str], label: str, detail: str = "") -> bool:
    """At least half of the phrase's content words appear in the event text, and the first (the subject) is one of them."""
    have = set(content_words(f"{label} {detail}"))
    return bool(need) and need[0] in have and sum(1 for x in need if x in have) >= max(1, (len(need) + 1) // 2)
