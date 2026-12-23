# Tiny Football GPT

A tiny GPT, trained from scratch on 1,900 Premier League matches. Give it a season and two teams and it writes the match:

    Premier League 2025/26 | Arsenal v Chelsea
    ...
    17' GOAL! Arsenal [1]-0 Chelsea. Arsenal go ahead through Gyökeres with a header, set up by Saka
    45+2' Chelsea yellow card: Fernández
    HT Arsenal 1-0 Chelsea
    48' GOAL! Arsenal 1-[1] Chelsea. Chelsea are level through Jackson, set up by Gusto
    73' GOAL! Arsenal [2]-1 Chelsea. Arsenal are back in front through Saka, set up by Eze
    ...
    FT Arsenal 2-1 Chelsea

This match never happened. The model invents matches, it does not predict them.

Nobody told it what a goal, a team or a score is. It only learned to guess the next word.
[How it works](docs/how-it-works.md) explains every step in plain words.

## What it learned

190 invented matches at each stage of training, checked by simple rules:

| | Step 100 | Step 300 | Step 1,000 | Step 5,000 |
|---|---|---|---|---|
| Match is complete | 8% | 97% | 99% | **100%** |
| Players in the right team and season | 3% | 71% | 95% | **98%** |
| Minutes run in order | 4% | 22% | 79% | **96%** |
| Whole score adds up | 0% | 1% | 36% | **89%** |
| Scorer is on the pitch | none | 53% | 65% | **74%** |
| Substitutions are possible | 0% | 22% | 23% | **36%** |
| Line-ups have 11 different players | 3% | 1% | 2% | **31%** |

None of the matches with two or more goals repeats the goals of a match it trained on.

It learned the squads and how to keep score. It did not learn to track who is on the pitch, so a player can appear twice
or come on when already playing.

## Try it

    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/python -m model.train                     # about 9 minutes on an M1 Pro, --resume continues a stopped run
    .venv/bin/python -m model.generate Arsenal Chelsea  # --season 2021/22, --model main/step-300 for an earlier stage
    .venv/bin/python -m model.check                     # the table above, for the finished model

The model has 2 million numbers to learn. Trained models are saved in `runs/`, not in git.

## Refresh the matches

The text is ready in [data/matches.txt](data/matches.txt): the last 5 finished seasons. To rebuild it (Python 3.11 or
newer, nothing to install):

    python3 -m dataset

This downloads what is missing into `data/raw/` (not in git) and writes `matches.txt` again.

## Files

| | |
|---|---|
| `dataset/` | `fetch.py` downloads, `read.py` cleans, `convert.py` writes `matches.txt` |
| `model/text.py` | words to numbers |
| `model/practice.py` | practice matches with random names |
| `model/gpt.py` | the GPT |
| `model/train.py`, `generate.py`, `check.py` | train it, use it, check it |
| `tests/` | `.venv/bin/python -m unittest` |

Inspired by [Build a Tiny GPT from Scratch](https://outcomeschool.substack.com/p/build-a-tiny-gpt-from-scratch-in). Match
facts come from the Premier League website feed, the sentences are our own. Not affiliated with the Premier League or any
club.
