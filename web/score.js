// Does the score add up? The same rule as model/check.py: every goal adds one to the team that scored it.

export function scoreAddsUp(match) {
  const lines = match.trim().split("\n");
  const [home, away] = lines[0].split(" | ")[1].split(" v ");
  let score = [0, 0];
  const now = () => `${home} ${score[0]}-${score[1]} ${away}`;
  for (const line of lines) {
    if (line.startsWith("HT ") && line !== `HT ${now()}`) return false;
    const goal = line.split("' GOAL! ")[1];
    if (!goal) continue;
    const team = [home, away].findIndex((_, i) => {
      const next = score.map((goals, side) => (side === i ? `[${goals + 1}]` : goals));
      return goal.startsWith(`${home} ${next[0]}-${next[1]} ${away}. ${[home, away][i]} `);
    });
    if (team < 0) return false;
    score[team]++;
  }
  return lines.at(-1) === `FT ${now()}`;
}
