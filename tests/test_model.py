import unittest

import torch

from model.gpt import Config, TinyFootballGPT
from model.text import END, IGNORE, Alphabet, batch_of, split


class ModelTest(unittest.TestCase):
    def test_never_looks_ahead(self):
        torch.manual_seed(1)
        model = TinyFootballGPT(Config(vocab=10, context=16, dim=24, heads=2, layers=2)).eval()
        first = torch.randint(10, (1, 12))
        second = first.clone()
        second[0, 8:] = (second[0, 8:] + 1) % 10
        self.assertTrue(torch.allclose(model(first)[0, :8], model(second)[0, :8], atol=1e-5))

    def test_target_is_the_next_character_and_padding_is_ignored(self):
        inputs, targets = batch_of([[1, 2, 3, 4], [5, 6]], context=10)
        self.assertEqual([[1, 2, 3], [5, 0, 0]], inputs.tolist())
        self.assertEqual([[2, 3, 4], [6, IGNORE, IGNORE]], targets.tolist())

    def test_split_is_repeatable_and_never_overlaps(self):
        matches = [f"match {i}{END}" for i in range(100)]
        train, test = split(matches)
        self.assertEqual((90, 10), (len(train), len(test)))
        self.assertFalse(set(train) & set(test))
        self.assertEqual((train, test), split(matches))

    def test_alphabet_round_trip(self):
        alphabet = Alphabet.of(["Ødegaard 1-0", END])
        self.assertEqual("Ødegaard", alphabet.decode(alphabet.encode("Ødegaard")))


if __name__ == "__main__":
    unittest.main()
