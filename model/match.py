"""Finds the title, line-ups and players in a written match."""
import re

FIRST_LINE = re.compile(r"(?:Premier League (\S+)|Practice match) \| (.+) v (.+)")
MINUTE = re.compile(r"^(\d+)(?:\+(\d+))?' (.*)")
EVENT = re.compile(r"(.+?) (shot saved|hit the woodwork|yellow card|second yellow card|red card|penalty missed|"
                   r"goal ruled out by VAR|change): (.+)")


def line_ups(lines):
    """The two lines under the title: {team: [players]}."""
    return {team: names.split(", ") for team, _, names in (line.partition(": ") for line in lines[1:3])}


def opening(match):
    """The title and the two line-ups."""
    return "".join(match.splitlines(keepends=True)[:3])


def people(match):
    """Yields (player, team) for every event that ties a player to a team, except goals."""
    for line in match.splitlines()[3:]:
        minute = MINUTE.match(line)
        event = EVENT.fullmatch(minute[3]) if minute else None
        if event:
            for change in event[3].split(", "):
                for player in change.split(" for "):
                    yield player, event[1]
