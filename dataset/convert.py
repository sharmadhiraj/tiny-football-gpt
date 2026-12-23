"""Write every downloaded match as highlights into one file, data/matches.txt."""
import argparse
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from dataset.read import GOALS, read_match

DATA = Path(__file__).parent.parent / "data"
LATE = 85
PLACES = {"outside the box": " from outside the box", "very close range": " from close range"}
WORDS = {
    "opener": ["{p} puts {t} ahead", "{p} opens the scoring for {t}", "{p} gives {t} the lead"],
    "equaliser": ["{p} equalises for {t}", "{p} brings {t} level", "{p} makes it all square for {t}"],
    "comeback": ["{p} completes the comeback for {t}", "{p} turns it around for {t}"],
    "lead_again": ["{p} puts {t} back in front", "{p} restores the lead for {t}"],
    "second": ["{p} doubles the lead for {t}", "{p} makes it two for {t}"],
    "more": ["{p} adds another for {t}", "{p} extends the lead for {t}"],
    "pull_back": ["{p} pulls one back for {t}", "{p} gives {t} hope"],
    "consolation": ["{p} scores for {t}", "{p} gets one back for {t}"],
    "late_winner": ["{p} wins it late for {t}", "{p} grabs a late winner for {t}"],
}


def goal_moment(match, event, index):
    mine = 0 if event.team == match.home else 1
    now, against = event.score[mine], event.score[1 - mine]
    earlier = [e.score for e in match.events[:index] if e.type in GOALS]
    last_goal = not any(e.type in GOALS for e in match.events[index + 1:])
    if now == against:
        return "equaliser"
    if now < against:
        return "pull_back" if against - now == 1 else "consolation"
    if now - against == 1:
        if last_goal and event.minute >= LATE:
            return "late_winner"
        if now == 1:
            return "opener"
        return "lead_again" if any(s[mine] > s[1 - mine] for s in earlier) else "comeback"
    return "second" if (now, against) == (2, 0) else "more"


def goal_line(match, event, index, pick):
    scorer, team = match.players[event.player], match.teams[event.team]
    before = match.events[:index]
    if event.type == "own_goal":
        return f"GOAL! Own goal by {scorer}, {team} benefit"
    if any(e.type == "substitution" and e.player == event.player for e in before):
        scorer = f"Substitute {scorer}"
    line = "GOAL! " + pick.choice(WORDS[goal_moment(match, event, index)]).format(p=scorer, t=team)
    if event.type == "penalty_goal":
        line += " from the penalty spot"
    elif event.header:
        line += " with a header"
    if event.other:
        line += f", set up by {match.players[event.other]}"
    scored = sum(e.player == event.player and e.type in ("goal", "penalty_goal") for e in before) + 1
    return line + ". Hat-trick!" if scored == 3 else line


def event_line(match, event, index, pick):
    if event.type in GOALS:
        line = goal_line(match, event, index, pick)
        return f"{line}{'' if line.endswith('!') else '.'} {event.score[0]}-{event.score[1]}"
    if event.player is None:
        return None
    who = f"{match.players[event.player]} ({match.teams[event.team]})"
    place = PLACES.get(event.place, "")
    if event.type == "shot_saved":
        effort = "header" if event.header else "shot"
        return pick.choice([f"Save! {who} is denied{place}", f"{who} has a {effort} saved{place}"])
    return {
        "yellow_card": f"Yellow card: {who}",
        "second_yellow": f"RED CARD! Second yellow for {who}",
        "red_card": f"RED CARD! {who} is sent off",
        "shot_woodwork": f"So close! {who} hits the woodwork{place}",
        "penalty_saved": f"Penalty saved! {who} is denied from the spot",
        "penalty_missed": f"Penalty missed by {who}",
        "var_goal_cancelled": f"VAR: goal ruled out for {who}",
    }[event.type]


def substitution_line(match, changes):
    swaps = ", ".join(f"{match.players[e.player]} for {match.players[e.other]}" for e in changes)
    return f"{match.teams[changes[0].team]} change: {swaps}"


def write_match(match):
    # Seeded per match, so a refresh never rewords the matches already in the file.
    pick = random.Random(f"{match.kickoff}-{match.home}-{match.away}")
    home, away = match.teams[match.home], match.teams[match.away]
    lines, half, written = [f"Premier League {match.season} | {home} v {away}"], 1, set()
    half_time = next((e.score for e in reversed(match.events) if e.half == 1), (0, 0))
    for index, event in enumerate(match.events):
        if event.half == 2 and half == 1:
            lines.append(f"HT {half_time[0]}-{half_time[1]}")
            half = 2
        if event.type == "substitution":
            moment = (event.team, event.half, event.minute, event.added)
            if moment in written:
                continue
            written.add(moment)
            changes = [
                e for e in match.events
                if e.type == "substitution" and (e.team, e.half, e.minute, e.added) == moment and e.player and e.other
            ]
            text = substitution_line(match, changes) if changes else None
        else:
            text = event_line(match, event, index, pick)
        if text:
            minute = f"{event.minute}+{event.added}" if event.added else event.minute
            lines.append(f"{minute}' {text}")
    if half == 1:
        lines.append(f"HT {half_time[0]}-{half_time[1]}")
    lines.append(f"FT {home} {match.score[0]}-{match.score[1]} {away}")
    return "\n".join(lines) + "\n"


def convert(path):
    match = read_match(path)
    name = f"{match.season} {match.teams[match.home]} v {match.teams[match.away]}"
    text = None if match.problems else write_match(match)
    return match.season, match.kickoff, match.home, text, [f"{name}: {p}" for p in match.problems], match.unknown


def main():
    paths = sorted((DATA / "raw").glob("*/*.json.gz"))
    if not paths:
        raise SystemExit("No matches yet, run: python3 -m dataset")
    with ProcessPoolExecutor() as pool:
        results = sorted(pool.map(convert, paths, chunksize=20), key=lambda r: r[:3])
    texts = [r[3] for r in results if r[3]]
    everything = "\n".join(texts)
    target = DATA / "matches.txt"
    partial = target.with_suffix(".part")
    partial.write_text(everything, encoding="utf-8")
    partial.replace(target)

    lengths = sorted(map(len, texts))
    print("matches per season:", dict(Counter(r[0] for r in results if r[3])))
    print(f"data/matches.txt: {len(texts)} matches, {len(everything):,} characters, {len(set(everything))} different ones")
    print(f"match length: middle {lengths[len(lengths) // 2]}, longest {lengths[-1]}")
    problems = [p for r in results for p in r[4]]
    print(f"{len(problems)} problems" + "".join(f"\n  left out {p}" for p in problems))
    unknown = sum((r[5] for r in results), Counter())
    if unknown:
        print("event types not used:", dict(unknown))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
