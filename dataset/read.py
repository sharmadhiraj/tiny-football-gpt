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
SHOT = re.compile(r"(footed shot|header|with an attempt)(?: from (.+?))?(?= is | to | misses| hits|[.,]|$)")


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
    place: str | None = None
    score: tuple[int, int] = (0, 0)


@dataclass
class Match:
    season: str
    kickoff: int
    home: int
    away: int
    teams: dict[int, str]
    players: dict[int, str]
    score: tuple[int, int]
    events: list[Event]
    problems: list[str] = field(default_factory=list)
    unknown: Counter = field(default_factory=Counter)


def _whole(value):
    return None if value is None else int(value)


def _minute(label):
    minute, _, added = label.split("'")[0].replace(" ", "").partition("+")
    return int(minute), int(added or 0)


def _short_names(people):
    """Surnames, or the full name when the surname is shared or is not how the player is known."""
    names = {}
    for player_id, name in people.items():
        full, last = name["display"], name.get("last") or ""
        names[player_id] = last if full.endswith(f" {last}") else full
    shared = {name for name, count in Counter(names.values()).items() if count > 1}
    return {i: people[i]["display"] if name in shared else name for i, name in names.items()}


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
        shot = SHOT.search(item.get("text", ""))
        header, place = (shot[1] == "header", shot[2]) if shot else (False, None)
        if kind in SAME_IN_TIMELINE:
            details[SAME_IN_TIMELINE[kind], player, minute] = (item["time"]["secs"], header, place)
        else:
            extra.append(Event(
                TIMELINE_ONLY[kind], 1 if minute <= 45 else 2, minute, added, item["time"]["secs"],
                team_of.get(player), player, header=header, place=place,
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
    people, team_of = {}, {}
    for squad in filter(None, fixture.get("teamLists") or []):
        for person in squad["lineup"] + squad["substitutes"]:
            people[int(person["id"])] = person["name"]
            team_of[int(person["id"])] = int(squad["teamId"])

    unknown = Counter()
    extra, details = _timeline_events(raw["timeline"], team_of, unknown)
    events = _official_events(fixture)
    for event in events:
        found = details.get((event.type, event.player, event.minute))
        if found:
            event.seconds, event.header, event.place = found
    events += _without_repeats(events, extra)
    events.sort(key=lambda e: (e.half, e.minute, e.added, e.seconds))

    match = Match(
        path.parent.name.replace("-", "/"), int(fixture["kickoff"].get("millis") or 0),
        int(home["team"]["id"]), int(away["team"]["id"]),
        {int(side["team"]["id"]): side["team"].get("shortName") or side["team"]["name"] for side in (home, away)},
        _short_names(people), (int(home["score"]), int(away["score"])), events, unknown=unknown,
    )
    _number_goals(match)
    if len(people) < 22:
        match.problems.append(f"only {len(people)} players in the line-ups")
    if not (raw["timeline"] or {}).get("events", {}).get("content"):
        match.problems.append("no timeline")
    if any(event.type == "unknown" for event in events):
        match.problems.append("unknown official event")
    if any(player and player not in people for event in events for player in (event.player, event.other)):
        match.problems.append("a player is not in the line-ups")
    return match
