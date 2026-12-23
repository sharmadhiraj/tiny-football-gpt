"""Measure what the model learned: invent matches for the hidden fixtures and check them against football's rules."""
import argparse
import re
from collections import defaultdict

import torch

from model.generate import TEMPERATURE, load
from model.match import FIRST_LINE, MINUTE, line_ups, people
from model.text import END, Vocabulary, load_matches, split
from model.train import RUNS, best_device


def squads(matches):
    known = defaultdict(set)
    for match in matches:
        season = FIRST_LINE.match(match)[1]
        for team, players in line_ups(match.splitlines()).items():
            known[season, team].update(players)
        for player, team in people(match):
            known[season, team].add(player)
    return known


def check(match, known):
    """Returns how well this match keeps each rule, from 0 to 1. A rule that never came up is left out."""
    lines = match.replace(END, "").strip().splitlines()
    season, home, away = FIRST_LINE.match(lines[0]).groups()
    teams = line_ups(lines)
    pitch = {team: set(teams.get(team, [])) for team in (home, away)}
    score, half, last = (0, 0), 1, (0, 0)
    kept = defaultdict(list)
    for line in lines[3:]:
        if line.startswith("HT "):
            half, last = 2, (46, 0)
            kept["Score adds up"].append(line == f"HT {home} {score[0]}-{score[1]} {away}")
        found = MINUTE.match(line)
        if not found:
            continue
        now, text = (int(found[1]), int(found[2] or 0)), found[3]
        kept["Minutes run in order"].append(now >= last and now[0] <= (45 if half == 1 else 90))
        last = now
        if " change: " in text:
            team, changes = text.split(" change: ", 1)
            on_pitch = pitch.get(team, set())
            for change in changes.split(", "):
                on, _, off = change.partition(" for ")
                kept["Substitutions are possible"].append(off in on_pitch and on not in on_pitch)
                on_pitch.discard(off)
                on_pitch.add(on)
        if text.startswith("GOAL!"):
            goal = re.match(rf"GOAL! {re.escape(home)} (\[?)(\d+)\]?-(\[?)(\d+)\]? {re.escape(away)}\. (.+)", text)
            story = goal[5] if goal else ""
            team = next((team for team in (home, away) if story.startswith(f"{team} ")), None)
            new = (int(goal[2]), int(goal[4])) if goal else None
            marked = goal and (home if goal[1] else away if goal[3] else None)
            expected = (score[0] + (team == home), score[1] + (team == away))
            kept["Score adds up"].append(bool(team) and team == marked and new == expected)
            score = new or score
            if team and " through " in story:
                scorer = story.split(" through ", 1)[1].removeprefix("substitute ")
                on_pitch = any(re.match(rf"{re.escape(player)}(?![\w'-])", scorer) for player in pitch[team])
                kept["Scorer is on the pitch"].append(on_pitch)
    kept["Score adds up"].append(lines[-1] == f"FT {home} {score[0]}-{score[1]} {away}")
    result = {
        "Match is complete": lines[-1].startswith("FT ") and any(line.startswith("HT ") for line in lines),
        "Line-ups have 11 different players": all(len(set(players)) == 11 for players in teams.values()),
        "Line-ups fit the team and season": sum(p in known[season, t] for t in teams for p in teams[t])
        / max(1, sum(map(len, teams.values()))),
        "Minutes run in order": all(kept["Minutes run in order"]),
        "Whole score adds up": all(kept["Score adds up"]),
    }
    for rule in ("Scorer is on the pitch", "Substitutions are possible"):
        if kept[rule]:
            result[rule] = sum(kept[rule]) / len(kept[rule])
    tied = list(people(match))
    if tied:
        result["Players in the right team and season"] = sum(p in known[season, t] for p, t in tied) / len(tied)
    return result


@torch.no_grad()
def invent(model, vocabulary, starts, temperature):
    """Writes many matches at once. All start lines in a group must have the same number of words."""
    device = next(model.parameters()).device
    memory, new = [{} for _ in model.layers], torch.tensor([vocabulary.encode(s) for s in starts], device=device)
    end, texts, done = vocabulary.number[END], [[] for _ in starts], [False] * len(starts)
    for _ in range(model.config.context - new.shape[1]):
        scores = model(new, memory)[:, -1]
        new = torch.multinomial(torch.softmax(scores / temperature, dim=-1), 1)
        for row, chosen in enumerate(new[:, 0].tolist()):
            done[row] = done[row] or chosen == end
            if not done[row]:
                texts[row].append(chosen)
        if all(done):
            break
    return [start + vocabulary.decode(text) for start, text in zip(starts, texts)]


def goals(match):
    return tuple(line for line in match.splitlines() if "GOAL!" in line)


def report(name, matches, known, training):
    totals = defaultdict(list)
    for match in matches:
        for rule, kept in check(match, known).items():
            totals[rule].append(kept)
    real_goals = {goals(m) for m in training if len(goals(m)) > 1}
    totals["Same goals as a training match"] = [goals(m) in real_goals for m in matches if len(goals(m)) > 1]
    print(f"\n{name}, {len(matches)} matches")
    for rule, kept in totals.items():
        print(f"  {rule:38} {100 * sum(kept) / len(kept):5.1f}%  (of {len(kept)})" if kept else f"  {rule:38}   none")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", default=["main/last"], help="for example main/step-100 main/last")
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    args = parser.parse_args()
    matches = load_matches()
    known = squads(matches)
    training, hidden = split(matches)
    report("Real hidden matches", hidden, known, training)
    groups = defaultdict(list)
    for match in hidden:
        start = match.split("\n", 1)[0] + "\n"
        groups[len(Vocabulary.PIECE.findall(start))].append(start)
    for name in args.models:
        torch.manual_seed(1)
        model, vocabulary = load(RUNS / f"{name}.pt", best_device())
        written = [m for starts in groups.values() for m in invent(model, vocabulary, starts, args.temperature)]
        (RUNS / f"{name}.txt").write_text("\n".join(written), encoding="utf-8")
        report(name, written, known, training)


if __name__ == "__main__":
    main()
