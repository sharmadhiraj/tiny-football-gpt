import unittest

from model.check import check, squads

GOOD = """Premier League 2025/26 | Reds v Blues
Reds: A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11
Blues: B1, B2, B3, B4, B5, B6, B7, B8, B9, B10, B11
10' GOAL! Reds [1]-0 Blues. Reds take the lead through A9, set up by A8
HT Reds 1-0 Blues
60' Blues change: B12 for B1
70' GOAL! Reds 1-[1] Blues. Blues equalise through substitute B12
80' Reds yellow card: A2
FT Reds 1-1 Blues"""


class CheckTest(unittest.TestCase):
    def broken(self, old, new):
        self.assertIn(old, GOOD)
        return {rule for rule, kept in check(GOOD.replace(old, new), squads([GOOD])).items() if kept < 1}

    def test_good_match_keeps_every_rule(self):
        self.assertEqual({1}, set(map(int, check(GOOD, squads([GOOD])).values())))

    def test_each_mistake_is_caught(self):
        self.assertEqual({"Whole score adds up"}, self.broken("GOAL! Reds 1-[1]", "GOAL! Reds [2]-0"))
        self.assertEqual({"Whole score adds up"}, self.broken("FT Reds 1-1", "FT Reds 1-2"))
        self.assertEqual({"Minutes run in order"}, self.broken("80'", "65'"))
        self.assertEqual({"Scorer is on the pitch"}, self.broken("through A9", "through A12"))
        self.assertEqual({"Substitutions are possible"}, self.broken("B12 for B1\n", "B12 for B13\n") - {"Players in the right team and season"})
        self.assertEqual({"Players in the right team and season"}, self.broken("Reds yellow card: A2", "Blues yellow card: A2"))
        self.assertEqual({"Match is complete", "Whole score adds up"}, self.broken("\nFT Reds 1-1 Blues", ""))


if __name__ == "__main__":
    unittest.main()
