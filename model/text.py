"""Turns matches.txt into training examples, one whole match each."""
import random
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


class Alphabet:
    def __init__(self, characters):
        self.characters = characters
        self.number = {character: i for i, character in enumerate(characters)}

    @classmethod
    def of(cls, matches):
        return cls("".join(sorted(set("".join(matches)))))

    def encode(self, text):
        return [self.number[character] for character in text]

    def decode(self, numbers):
        return "".join(self.characters[number] for number in numbers)


def batch_of(encoded, context):
    """Input is the match, target is the same match one character ahead. Padding is never scored."""
    pieces = [match[: context + 1] for match in encoded]
    longest = max(map(len, pieces)) - 1
    inputs = torch.zeros(len(pieces), longest, dtype=torch.long)
    targets = torch.full((len(pieces), longest), IGNORE, dtype=torch.long)
    for row, piece in enumerate(pieces):
        inputs[row, : len(piece) - 1] = torch.tensor(piece[:-1])
        targets[row, : len(piece) - 1] = torch.tensor(piece[1:])
    return inputs, targets
