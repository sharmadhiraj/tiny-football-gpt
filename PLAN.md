# Plan

    Premier League feed -> data/raw/ -> data/matches.txt -> model -> highlights

1. **Collect** (done): 5 seasons, 1,900 matches.
2. **Write the text** (done): `data/matches.txt`.
3. **Train and check** (done): results in the [README](README.md).
4. **Web demo** (next): a GitHub Pages page that runs the model in the browser. Pick a season and two teams, read the
   match, move a slider to see what the model wrote at earlier stages.
5. **Article**: how a tiny GPT learned to keep score.

## Rules

- The Premier League terms allow personal use and ask for written approval for anything else. Publishing is the owner's
  decision, confirmed each time. `data/raw/` never goes into git.
- The feed's commentary sentences are not copied. We write our own wording.
- Matches are always described as invented, never as a prediction.
