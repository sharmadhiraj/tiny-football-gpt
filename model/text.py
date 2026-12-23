"""Turns matches.txt into training examples, one whole match each."""
import random
import re
from pathlib import Path

import torch

MATCHES = Path(__file__).parent.parent / "data" / "matches.txt"
END = "\x03"  # marks the end of a match, so the model learns when to stop
IGNORE = -100


def load_matches():
    return [match.strip() + "\n" + END for match in MATCHES.read_text(encoding="utf-8").split("\n\n")]


def split(matches, held_back=0.1, seed=1):
    """Holds back random matches from every season, never shown in training."""
    order = random.Random(seed).sample(range(len(matches)), len(matches))
    cut = int(len(matches) * held_back)
    return [matches[i] for i in sorted(order[cut:])], [matches[i] for i in sorted(order[:cut])]


class Vocabulary:
    """Cuts text into words, numbers and signs (tokens), and gives each different one a number."""

    PIECE = re.compile(r" ?[^\W\d]+(?:['’-][^\W\d]+)*| ?\d+| ?[^\w\s]|\s")

    def __init__(self, words):
        self.words = words
        self.number = {word: i for i, word in enumerate(words)}

    @classmethod
    def of(cls, matches):
        return cls(sorted({word for match in matches for word in cls.PIECE.findall(match)}))

    def encode(self, text):
        return [self.number[word] for word in self.PIECE.findall(text)]

    def decode(self, numbers):
        return "".join(self.words[number] for number in numbers)


def batch_of(encoded, context, skip=()):
    """Input is the match, target is the same match one word ahead. Padding is never graded.

    skip says how many words to leave ungraded at the start of each match.
    """
    pieces = [match[: context + 1] for match in encoded]
    longest = max(map(len, pieces)) - 1
    inputs = torch.zeros(len(pieces), longest, dtype=torch.long)
    targets = torch.full((len(pieces), longest), IGNORE, dtype=torch.long)
    for row, piece in enumerate(pieces):
        inputs[row, : len(piece) - 1] = torch.tensor(piece[:-1])
        targets[row, : len(piece) - 1] = torch.tensor(piece[1:])
    for row, words in enumerate(skip):
        targets[row, : max(0, words - 1)] = IGNORE
    return inputs, targets
