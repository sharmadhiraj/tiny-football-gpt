# Tiny Football GPT

**[Try it in your browser](https://sharmadhiraj.github.io/tiny-football-gpt/)** or read
[the article](https://sharmadhiraj.com/articles/tiny-gpt-from-scratch-football/).

A tiny GPT, trained from scratch on 1,900 Premier League matches. Give it a season and two teams and it writes the match:

    Premier League 2025/26 | Arsenal v Spurs
    ...
    45+1' GOAL! Arsenal [1]-0 Spurs. Arsenal open the scoring through Gyökeres with a header, set up by Eze
    HT Arsenal 1-0 Spurs
    55' GOAL! Arsenal [2]-0 Spurs. Arsenal double their lead through Eze
    74' Arsenal goal ruled out by VAR: Gyökeres
    78' GOAL! Arsenal 2-[1] Spurs. Spurs pull one back through João Palhinha
    ...
    FT Arsenal 2-1 Spurs

This match never happened. The model invents matches, it does not predict them.

Nobody told it what a goal, a team or a score is. It only learned to guess the next word.
[How it works](docs/how-it-works.md) explains every step in plain words.

## What it learned

190 invented matches at each stage of training, checked by simple rules. The fixtures are ones it never trained on:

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

It learned the squads and how to keep score, though not equally for every fixture. On random pairs of teams the score
adds up in about 80% of matches, and for Arsenal v Chelsea in only about 40%.

It did not learn to track who is on the pitch, so a player can appear twice
or come on when already playing.

## Try it

    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/python -m model.train                     # about 9 minutes on an M1 Pro, --resume continues a stopped run
    .venv/bin/python -m model.generate Arsenal Spurs    # --season 2021/22, --model main/step-300 for an earlier stage
    .venv/bin/python -m model.check                     # the table above, for the finished model

The model has 2 million numbers to learn. Trained models are saved in `runs/`, not in git.

## Web demo

The model also runs in the browser, in plain JavaScript with no libraries. Pick two teams, watch it write, tap a
word to see what else it considered, or go back to an earlier stage of training.

    python3 -m http.server --directory web    # then open http://localhost:8000
    .venv/bin/python -m model.export          # after a new training, writes the model files into web/model/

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
| `web/` | the demo: `gpt.js` is the GPT, `worker.js` runs it in the background, `app.js` is the page |
| `tests/` | `.venv/bin/python -m unittest` |

MIT licence for the code. Inspired by [Build a Tiny GPT from Scratch](https://outcomeschool.substack.com/p/build-a-tiny-gpt-from-scratch-in). Match
facts come from the Premier League website feed, the sentences are our own. Not affiliated with the Premier League or any
club.
