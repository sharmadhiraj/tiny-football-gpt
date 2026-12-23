import random
import unittest

from model.check import check, squads
from model.practice import Practice
from tests.test_check import GOOD


class PracticeTest(unittest.TestCase):
    def test_names_change_but_the_rules_still_hold(self):
        other = GOOD.replace("Reds", "Greens").replace("Blues", "Whites").replace("A", "C")
        shuffled = Practice([GOOD, other]).shuffle(GOOD, random.Random(3))
        self.assertTrue(shuffled.startswith("Practice match | "))
        self.assertNotEqual(GOOD.splitlines()[1], shuffled.splitlines()[1])
        self.assertEqual(len(GOOD.splitlines()), len(shuffled.splitlines()))
        self.assertEqual({1}, {int(kept) for kept in check(shuffled, squads([shuffled])).values()})


if __name__ == "__main__":
    unittest.main()
