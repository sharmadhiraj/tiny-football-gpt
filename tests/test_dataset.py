import gzip
import json
import tempfile
import unittest
from pathlib import Path

from dataset.convert import choose_names, write_match as write
from dataset.read import read_match

HOME, AWAY = 1, 2


def person(player_id):
    return {"id": player_id, "name": {"display": f"Player P{player_id}", "last": f"P{player_id}"}}


def official(kind, description, minute, team, player, score=(0, 0), event_id=0, assist=None):
    return {
        "id": event_id, "type": kind, "description": description, "phase": "1" if minute <= 45 else "2", "teamId": team,
        "personId": player, "assistId": assist, "clock": {"secs": 0, "label": f"{minute}'00"},
        "score": {"homeScore": score[0], "awayScore": score[1]},
    }


def goal(minute, team, player, score, **more):
    return official("G", "G", minute, team, player, score, **more)


def timeline(kind, label, secs, players, text=""):
    return {"type": kind, "time": {"label": label, "secs": secs}, "playerIds": players, "text": text}


def read(events=(), items=(), score=(0, 0)):
    raw = {
        "fixture": {
            "id": 9, "kickoff": {}, "events": list(events),
            "teams": [{"team": {"id": i, "name": n}, "score": s} for i, n, s in zip((HOME, AWAY), ("Reds", "Blues"), score)],
            "teamLists": [
                {"teamId": t, "lineup": [person(t * 100 + n) for n in range(11)], "substitutes": [person(t * 100 + 50)]}
                for t in (HOME, AWAY)
            ],
        },
        "timeline": {"events": {"content": list(items) or [timeline("corner", "1", 5, [101])]}},
    }
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "2025-26" / "9.json.gz"
        path.parent.mkdir()
        path.write_bytes(gzip.compress(json.dumps(raw).encode()))
        return read_match(path)


def write_match(match):
    return write(match, choose_names([match]))


def body(text):
    """The match without its title and line-ups."""
    return text.splitlines()[3:]


class ReadTest(unittest.TestCase):
    def test_own_goal_counts_for_the_other_team(self):
        match = read([official("O", "O", 23, HOME, 205, (1, 0))], score=(1, 0))
        self.assertEqual([], match.problems)
        self.assertIn("23' GOAL! Reds [1]-0 Blues. Reds benefit from an own goal by P205", write_match(match))

    def test_substitution_pairs_players_in_either_order(self):
        for first, second in (("ON", "OFF"), ("OFF", "ON")):
            players = {"ON": 150, "OFF": 101}
            match = read([official("S", d, 60, HOME, players[d], event_id=7) for d in (first, second)])
            self.assertIn("60' Reds change: P150 for P101\n", write_match(match))

    def test_half_time_change_is_shown_in_the_second_half(self):
        events = [official("S", d, 45, HOME, p, event_id=7) | {"phase": "2"} for d, p in (("ON", 150), ("OFF", 101))]
        self.assertIn("HT Reds 0-0 Blues\n46' Reds change: P150 for P101", write_match(read(events)))

    def test_first_half_added_time_comes_before_second_half(self):
        match = read(items=[timeline("post", "46", 2710, [101]), timeline("post", "45 +2", 2830, [201])])
        self.assertEqual([(1, 45, 2), (2, 46, 0)], [(e.half, e.minute, e.added) for e in match.events])

    def test_missed_penalty_off_the_post_is_kept_once(self):
        match = read([official("MP", "MP", 30, HOME, 101)], [timeline("post", "30", 1790, [101])])
        self.assertEqual(["penalty_missed"], [e.type for e in match.events])

    def test_cancelled_goal_reported_twice_is_kept_once(self):
        match = read(items=[
            timeline("deleted after review", "30", 1790, [101]), timeline("VAR cancelled goal", "32", 1900, [101]),
        ])
        self.assertEqual(["var_goal_cancelled"], [e.type for e in match.events])

    def test_wrong_total_is_reported(self):
        self.assertIn("goals give (1, 0), final score is (2, 0)", read([goal(30, HOME, 101, (1, 0))], score=(2, 0)).problems)


class WriteTest(unittest.TestCase):
    def test_wording_follows_the_score(self):
        text = write_match(read([
            goal(10, HOME, 101, (1, 0)), goal(20, AWAY, 201, (1, 1)), goal(50, AWAY, 202, (1, 2)),
            goal(60, HOME, 102, (2, 2)), goal(89, HOME, 103, (3, 2)),
        ], score=(3, 2)))
        lines = text.splitlines()[:1] + body(text)
        self.assertEqual("Premier League 2025/26 | Reds v Blues", lines[0])
        self.assertRegex(lines[1], "Reds (take the lead|go ahead|open the scoring) through P101")
        self.assertRegex(lines[2], "equalise|level")
        self.assertEqual("HT Reds 1-1 Blues", lines[3])
        self.assertRegex(lines[4], "comeback|turn it around")
        self.assertRegex(lines[6], "late")
        self.assertEqual("FT Reds 3-2 Blues", lines[7])

    def test_substitute_and_hat_trick(self):
        on = [official("S", "ON", 46, HOME, 150, event_id=7), official("S", "OFF", 46, HOME, 101, event_id=7)]
        goals = [goal(50 + n, HOME, 150, (n, 0), event_id=20 + n) for n in (1, 2, 3)]
        text = write_match(read(on + goals, score=(3, 0)))
        self.assertEqual(3, text.count("substitute P150"))
        self.assertEqual(1, text.count("Hat-trick!"))

    def test_goalless_match_still_has_both_whistles(self):
        self.assertEqual(["HT Reds 0-0 Blues", "FT Reds 0-0 Blues"], body(write_match(read())))

    def test_line_ups_come_first(self):
        eleven = ", ".join(f"P{n}" for n in range(100, 111))
        self.assertEqual(f"Reds: {eleven}", write_match(read()).splitlines()[1])

    def test_teammates_with_one_surname_get_full_names(self):
        match = read()
        match.people[101], match.people[102] = ("Jacob Murphy", "Murphy"), ("Alex Murphy", "Murphy")
        names = choose_names([match])
        self.assertEqual(("Jacob Murphy", "Alex Murphy", "P103"), (names[101], names[102], names[103]))

    def test_same_match_always_reads_the_same(self):
        events = [goal(10, HOME, 101, (1, 0))]
        self.assertEqual(write_match(read(events, score=(1, 0))), write_match(read(events, score=(1, 0))))


if __name__ == "__main__":
    unittest.main()
