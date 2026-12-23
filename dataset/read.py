"""Read one downloaded match into a clean list of events, with a check that everything adds up."""
import gzip
import json
import re
from collections import Counter
from dataclasses import dataclass, field, replace

GOALS = {"goal", "penalty_goal", "own_goal"}
OFFICIAL = {
    ("G", "G"): "goal", ("P", "P"): "penalty_goal", ("O", "O"): "own_goal",
    ("B", "Y"): "yellow_card", ("B", "YR"): "second_yellow", ("B", "R"): "red_card",
    ("SP", "SP"): "penalty_saved", ("MP", "MP"): "penalty_missed",
}
SAME_IN_TIMELINE = {
    "goal": "goal", "penalty goal": "penalty_goal", "own goal": "own_goal", "yellow card": "yellow_card",
    "secondyellow card": "second_yellow", "red card": "red_card", "substitution": "substitution",
}
TIMELINE_ONLY = {
    "attempt saved": "shot_saved", "post": "shot_woodwork", "penalty saved": "penalty_saved",
    "penalty miss": "penalty_missed", "VAR cancelled goal": "var_goal_cancelled",
    "deleted after review": "var_goal_cancelled",
}
NOT_USED = {
    "lineup", "start", "end 1", "end 2", "end 14", "start delay", "end delay", "added time", "free kick won",
    "free kick lost", "corner", "offside", "miss", "attempt blocked", "penalty won", "penalty lost",
    "contentious referee decisions", "player retired",
}
SAME_MOMENT = {
    "penalty_saved": {"penalty_saved", "shot_saved"},
    "penalty_missed": {"penalty_missed", "shot_woodwork"},
    "var_goal_cancelled": {"var_goal_cancelled"},
}
REPEAT_MINUTES = 3
HEADER = re.compile(r"\) header\b")


@dataclass
class Event:
    type: str
    half: int
    minute: int
    added: int
    seconds: float
    team: int | None
    player: int | None
    other: int | None = None  # the assister of a goal, or the player going off in a substitution
    header: bool = False
    score: tuple[int, int] = (0, 0)


@dataclass
class Match:
    season: str
    kickoff: int
    home: int
    away: int
    teams: dict[int, str]
    people: dict[int, tuple[str, str]]  # full name and surname
    lineups: dict[int, list[int]]  # the starting eleven of each team
    squads: dict[int, list[int]]
    score: tuple[int, int]
    events: list[Event]
    problems: list[str] = field(default_factory=list)
    unknown: Counter = field(default_factory=Counter)


def _whole(value):
    return None if value is None else int(value)


def _minute(label):
    minute, _, added = label.split("'")[0].replace(" ", "").partition("+")
    return int(minute), int(added or 0)


def _starting_eleven(squad):
    """Goalkeeper first, then defence, midfield and attack, when the formation is known."""
    players = [int(person["id"]) for person in squad["lineup"]]
    formation = [int(p) for line in (squad.get("formation") or {}).get("players") or [] for p in line]
    return formation if sorted(formation) == sorted(players) else players


def _official_events(fixture):
    events, changes = [], {}
    for item in fixture["events"]:
        if item["type"] in ("PS", "PE"):
            continue
        minute, added = _minute(item["clock"]["label"])
        kind = OFFICIAL.get((item["type"], item.get("description")), "unknown")
        half = int(item["phase"])
        if half == 2 and minute == 45:
            minute = 46  # changes made at half-time
        event = Event(
            kind, half, minute, added, item["clock"]["secs"], _whole(item.get("teamId")),
            _whole(item.get("personId")), _whole(item.get("assistId")),
            score=(int(item["score"]["homeScore"]), int(item["score"]["awayScore"])),
        )
        if item["type"] == "S":
            change = changes.setdefault(item["id"], replace(event, type="substitution", player=None, other=None))
            if item["description"] == "ON":
                change.player = event.player
            else:
                change.other = event.player
        else:
            events.append(event)
    return events + list(changes.values())


def _timeline_events(timeline, team_of, unknown):
    """Returns the events the official list lacks, and extra details of those it already has."""
    extra, details = [], {}
    for item in (timeline or {}).get("events", {}).get("content", []):
        kind = item["type"]
        if kind in NOT_USED:
            continue
        if "time" not in item or (kind not in TIMELINE_ONLY and kind not in SAME_IN_TIMELINE):
            unknown[kind] += 1
            continue
        minute, added = _minute(item["time"]["label"])
        player = next((int(p) for p in item.get("playerIds") or []), None)
        header = bool(HEADER.search(item.get("text", "")))
        if kind in SAME_IN_TIMELINE:
            details[SAME_IN_TIMELINE[kind], player, minute] = (item["time"]["secs"], header)
        else:
            extra.append(Event(
                TIMELINE_ONLY[kind], 1 if minute <= 45 else 2, minute, added, item["time"]["secs"],
                team_of.get(player), player, header=header,
            ))
    return extra, details


def _without_repeats(events, extra):
    """The feed can report one penalty or cancelled goal in several entries, so keep only the first."""
    kept = []
    for event in extra:
        repeated = any(
            event.type in SAME_MOMENT.get(other.type, ()) and event.player == other.player
            and event.half == other.half and abs(event.minute - other.minute) <= REPEAT_MINUTES
            for other in events + [k for k in kept if k.type == "var_goal_cancelled"]
        )
        if not repeated:
            kept.append(event)
    return kept


def _number_goals(match):
    score = (0, 0)
    for event in match.events:
        if event.type in GOALS:
            expected = (score[0] + (event.team == match.home), score[1] + (event.team == match.away))
            if event.score != expected:
                match.problems.append(f"score jumps from {score} to {event.score} at {event.minute}'")
            score = event.score
        event.score = score
    if score != match.score:
        match.problems.append(f"goals give {score}, final score is {match.score}")


def read_match(path):
    raw = json.loads(gzip.decompress(path.read_bytes()))
    fixture = raw["fixture"]
    home, away = fixture["teams"]
    people, lineups, squads = {}, {}, {}
    for squad in filter(None, fixture.get("teamLists") or []):
        everyone = squad["lineup"] + squad["substitutes"]
        people |= {int(p["id"]): (p["name"]["display"], p["name"].get("last") or "") for p in everyone}
        lineups[int(squad["teamId"])] = _starting_eleven(squad)
        squads[int(squad["teamId"])] = [int(p["id"]) for p in everyone]
    team_of = {player: team for team, players in squads.items() for player in players}

    unknown = Counter()
    extra, details = _timeline_events(raw["timeline"], team_of, unknown)
    events = _official_events(fixture)
    for event in events:
        found = details.get((event.type, event.player, event.minute))
        if found:
            event.seconds, event.header = found
    events += _without_repeats(events, extra)
    events.sort(key=lambda e: (e.half, e.minute, e.added, e.seconds))

    match = Match(
        path.parent.name.replace("-", "/"), int(fixture["kickoff"].get("millis") or 0),
        int(home["team"]["id"]), int(away["team"]["id"]),
        {int(side["team"]["id"]): side["team"].get("shortName") or side["team"]["name"] for side in (home, away)},
        people, lineups, squads, (int(home["score"]), int(away["score"])), events, unknown=unknown,
    )
    _number_goals(match)
    if [len(lineups.get(team, [])) for team in (match.home, match.away)] != [11, 11]:
        match.problems.append("no full line-ups")
    if not (raw["timeline"] or {}).get("events", {}).get("content"):
        match.problems.append("no timeline")
    if any(event.type == "unknown" for event in events):
        match.problems.append("unknown official event")
    if any(player and player not in people for event in events for player in (event.player, event.other)):
        match.problems.append("a player is not in the line-ups")
    return match
