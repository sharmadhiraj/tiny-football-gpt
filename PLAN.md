# Tiny Football GPT: plan

Train a tiny GPT from scratch, one character at a time, on 5 Premier League seasons. Give it a season and two teams and
it writes the match highlights. The point is to show what it learns, not to predict results.

Based on: https://outcomeschool.substack.com/p/build-a-tiny-gpt-from-scratch-in

## Flow

    Premier League feed -> data/raw/ (one file per match) -> data/matches.txt -> model -> highlights

## Steps

1. **Collect** (done): `dataset/fetch.py` downloads the last 5 finished seasons, 1,900 matches.
2. **Write the text** (done): `dataset/convert.py` turns them into highlights in `data/matches.txt`. A match whose
   goals do not add up to the final score is left out and reported.
3. **Train** (script ready, full run next): the article's recipe with a longer memory. Hold back some random matches for testing, save the model at
   several stages.
4. **Check the learning** at each stage: minutes in order, score adds up, players in the right team and season,
   substitutes score only after coming on, new matches rather than copies.
5. **Use it**: a page on GitHub Pages where the model runs in the browser: pick a season and two teams, read the
   highlights, compare the stages.

## Rules

- The Premier League terms allow personal use and ask for written approval for anything else. Publishing is the owner's
  decision, confirmed each time. `data/raw/` never goes into git.
- The feed's commentary sentences are not copied. We write our own wording.
- Output is always described as invented, never as a prediction.
