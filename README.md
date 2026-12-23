# Tiny Football GPT

A tiny GPT trained from scratch, one character at a time, on Premier League matches. Give it a season and two teams and it
writes the match highlights. It invents matches, it does not predict them.

Status: the training text and the training script are ready, the full training is next. See [PLAN.md](PLAN.md).

New to GPTs? [How it works](docs/how-it-works.md) explains every step in plain words.

## The training text

`data/matches.txt` holds the last 5 finished seasons, 1,900 matches, as highlights with goals, cards, substitutions, saves,
woodwork and VAR decisions. A blank line separates matches.

## Refresh it

Needs Python 3.11 or newer, nothing to install.

    python3 -m dataset                      # download what is missing, then rewrite matches.txt
    python3 -m dataset.fetch --seasons 5    # only download, safe to stop and run again
    python3 -m dataset.convert              # only rewrite matches.txt, after changing the wording

Downloads are kept in `data/raw/`, which is not in git. A season is added once all its matches are played.

The match facts come from the Premier League website feed, the sentences are our own. Not affiliated with the Premier
League or any club.

## Train it and use it

    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/python -m model.train                     # about 20 minutes on an M1 Pro, --resume continues a stopped run
    .venv/bin/python -m model.generate Arsenal Chelsea  # --season 2021/22, --model main/step-100 for an earlier stage

The model has 2.1 million numbers to learn. One match in ten is held back to test it. Runs are saved in `runs/`, not in git.

## Test

    .venv/bin/python -m unittest
