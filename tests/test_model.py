import unittest

import torch

from model.gpt import Config, TinyFootballGPT, mark_place
from model.text import END, IGNORE, Vocabulary, batch_of, split


class ModelTest(unittest.TestCase):
    def test_never_looks_ahead(self):
        torch.manual_seed(1)
        model = TinyFootballGPT(Config(vocab=10, context=16, dim=24, heads=2, layers=2)).eval()
        first = torch.randint(10, (1, 12))
        second = first.clone()
        second[0, 8:] = (second[0, 8:] + 1) % 10
        self.assertTrue(torch.allclose(model(first)[0, :8], model(second)[0, :8], atol=1e-5))

    def test_writing_with_memory_gives_the_same_scores(self):
        torch.manual_seed(1)
        model = TinyFootballGPT(Config(vocab=10, context=16, dim=24, heads=2, layers=2)).eval()
        text, memory = torch.randint(10, (1, 12)), [{}, {}]
        parts = [model(text[:, :5], memory)] + [model(text[:, i : i + 1], memory) for i in range(5, 12)]
        self.assertTrue(torch.allclose(model(text), torch.cat(parts, dim=1), atol=1e-5))

    def test_only_the_distance_between_words_matters(self):
        torch.manual_seed(1)
        q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)
        near_start = (mark_place(q, 15) * mark_place(k, 3)).sum()
        far_away = (mark_place(q, 1512) * mark_place(k, 1500)).sum()
        self.assertAlmostEqual(near_start.item(), far_away.item(), places=3)

    def test_target_is_the_next_word_and_padding_is_ignored(self):
        inputs, targets = batch_of([[1, 2, 3, 4], [5, 6]], context=10)
        self.assertEqual([[1, 2, 3], [5, 0, 0]], inputs.tolist())
        self.assertEqual([[2, 3, 4], [6, IGNORE, IGNORE]], targets.tolist())

    def test_skipped_words_are_not_graded(self):
        _, targets = batch_of([[1, 2, 3, 4], [5, 6, 7, 8]], context=10, skip=[0, 2])
        self.assertEqual([[2, 3, 4], [IGNORE, 7, 8]], targets.tolist())

    def test_split_is_repeatable_and_never_overlaps(self):
        matches = [f"match {i}{END}" for i in range(100)]
        train, test = split(matches)
        self.assertEqual((90, 10), (len(train), len(test)))
        self.assertFalse(set(train) & set(test))
        self.assertEqual((train, test), split(matches))

    def test_vocabulary_cuts_into_words_and_back(self):
        line = "45+1' GOAL! Ward-Prowse scores for Nott'm Forest (header). Reds 1-0 Blues\n"
        vocabulary = Vocabulary.of([line, END])
        self.assertEqual(line, vocabulary.decode(vocabulary.encode(line)))
        self.assertIn(" Ward-Prowse", vocabulary.words)
        self.assertIn(" Nott'm", vocabulary.words)


if __name__ == "__main__":
    unittest.main()
