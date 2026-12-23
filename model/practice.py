"""Practice matches: real matches with random teams and players swapped in.

The names change every time, so remembering is useless. The only way to guess well is to read the line-ups and the last
score, and to follow the rules of the game.
"""
import re

from model.match import FIRST_LINE, line_ups, people


class Practice:
    def __init__(self, matches):
        self.teams, self.players = set(), set()
        for match in matches:
            self.teams |= set(FIRST_LINE.match(match).groups()[1:])
            self.players |= self._players_in(match)
        self.teams, self.players = sorted(self.teams), sorted(self.players - self.teams)

    @staticmethod
    def _players_in(match):
        lines = match.splitlines()
        return {p for team in line_ups(lines).values() for p in team} | {player for player, _ in people(match)}

    def shuffle(self, match, pick):
        title, rest = match.split("\n", 1)
        teams = FIRST_LINE.match(title).groups()[1:]
        players = sorted(self._players_in(match))
        new = dict(zip(players, pick.sample(self.players, len(players)))) | dict(zip(teams, pick.sample(self.teams, 2)))
        longest_first = "|".join(map(re.escape, sorted(new, key=len, reverse=True)))
        rest = re.sub(rf"(?<![\w'-])(?:{longest_first})(?![\w'-])", lambda found: new[found[0]], rest)
        return f"Practice match | {new[teams[0]]} v {new[teams[1]]}\n{rest}"
