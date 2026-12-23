"""Write every downloaded match as highlights into one file, data/matches.txt."""
import argparse
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from dataset.read import GOALS, read_match

DATA = Path(__file__).parent.parent / "data"
LATE = 85
WORDS = {
    "opener": ["take the lead", "go ahead", "open the scoring"],
    "equaliser": ["equalise", "are level"],
    "comeback": ["complete the comeback", "turn it around"],
    "lead_again": ["are back in front", "restore their lead"],
    "second": ["double their lead", "make it two"],
    "more": ["add another", "extend their lead"],
    "pull_back": ["pull one back", "are back in it"],
    "consolation": ["get one back", "reply"],
    "late_winner": ["win it late", "snatch a late winner"],
}
EVENTS = {
    "shot_saved": "shot saved", "shot_woodwork": "hit the woodwork", "yellow_card": "yellow card",
    "second_yellow": "second yellow card", "red_card": "red card", "penalty_saved": "penalty missed",
    "penalty_missed": "penalty missed", "var_goal_cancelled": "goal ruled out by VAR",
}


def choose_names(matches):
    """One name per player everywhere: the surname, or the full name when a teammate shares it."""
    people = {player: name for match in matches for player, name in match.people.items()}
    surname = {i: last if full.endswith(f" {last}") else full for i, (full, last) in people.items()}
    sharing = defaultdict(set)
    for match in matches:
        for team, players in match.squads.items():
            for player in players:
                sharing[match.season, team, surname[player]].add(player)
    shared = {player for players in sharing.values() if len(players) > 1 for player in players}
    return {i: people[i][0] if i in shared else name for i, name in surname.items()}


def score_line(match, score, scorers=None):
    """Like a live ticker, the side that just scored gets brackets: Arsenal [2]-1 Chelsea."""
    home, away = (f"[{n}]" if team == scorers else n for team, n in zip((match.home, match.away), score))
    return f"{match.teams[match.home]} {home}-{away} {match.teams[match.away]}"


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


def goal_line(match, names, event, index, pick):
    """The score comes first and the story follows from it: a GPT writes left to right and cannot plan ahead."""
    scorer, team = names[event.player], match.teams[event.team]
    line = f"GOAL! {score_line(match, event.score, event.team)}. {team} "
    if event.type == "own_goal":
        return f"{line}benefit from an own goal by {scorer}"
    before = match.events[:index]
    if any(e.type == "substitution" and e.player == event.player for e in before):
        scorer = f"substitute {scorer}"
    line += f"{pick.choice(WORDS[goal_moment(match, event, index)])} through {scorer}"
    if event.type == "penalty_goal":
        line += " from the penalty spot"
    elif event.header:
        line += " with a header"
    if event.other:
        line += f", set up by {names[event.other]}"
    scored = sum(e.player == event.player and e.type in ("goal", "penalty_goal") for e in before) + 1
    return line + (". Hat-trick!" if scored == 3 else "")


def event_line(match, names, event, index, pick):
    if event.type in GOALS:
        return goal_line(match, names, event, index, pick)
    if event.player is None:
        return None
    return f"{match.teams[event.team]} {EVENTS[event.type]}: {names[event.player]}"


def substitution_line(match, names, changes):
    swaps = ", ".join(f"{names[e.player]} for {names[e.other]}" for e in changes)
    return f"{match.teams[changes[0].team]} change: {swaps}"


def write_match(match, names):
    # Seeded per match, so a refresh never rewords the matches already in the file.
    pick = random.Random(f"{match.kickoff}-{match.home}-{match.away}")
    home, away = match.teams[match.home], match.teams[match.away]
    lines, half, written = [f"Premier League {match.season} | {home} v {away}"], 1, set()
    lines += [f"{match.teams[t]}: {', '.join(names[p] for p in match.lineups[t])}" for t in (match.home, match.away)]
    half_time = next((e.score for e in reversed(match.events) if e.half == 1), (0, 0))
    for index, event in enumerate(match.events):
        if event.half == 2 and half == 1:
            lines.append(f"HT {score_line(match, half_time)}")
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
            text = substitution_line(match, names, changes) if changes else None
        else:
            text = event_line(match, names, event, index, pick)
        if text:
            minute = f"{event.minute}+{event.added}" if event.added else event.minute
            lines.append(f"{minute}' {text}")
    if half == 1:
        lines.append(f"HT {score_line(match, half_time)}")
    lines.append(f"FT {score_line(match, match.score)}")
    return "\n".join(lines) + "\n"


def main():
    paths = sorted((DATA / "raw").glob("*/*.json.gz"))
    if not paths:
        raise SystemExit("No matches yet, run: python3 -m dataset")
    with ProcessPoolExecutor() as pool:
        matches = sorted(pool.map(read_match, paths, chunksize=20), key=lambda m: (m.season, m.kickoff, m.home))
    names = choose_names(matches)
    good = [match for match in matches if not match.problems]
    texts = [write_match(match, names) for match in good]
    everything = "\n".join(texts)
    target = DATA / "matches.txt"
    partial = target.with_suffix(".part")
    partial.write_text(everything, encoding="utf-8")
    partial.replace(target)

    lengths = sorted(map(len, texts))
    print("matches per season:", dict(Counter(match.season for match in good)))
    print(f"data/matches.txt: {len(texts)} matches, {len(everything):,} characters")
    print(f"match length: middle {lengths[len(lengths) // 2]}, longest {lengths[-1]}")
    left_out = [match for match in matches if match.problems]
    print(f"{len(left_out)} matches left out")
    for match in left_out:
        print(f"  {match.season} {' v '.join(match.teams.values())}: {', '.join(match.problems)}")
    unknown = sum((match.unknown for match in matches), Counter())
    if unknown:
        print("event types not used:", dict(unknown))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
