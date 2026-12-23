"""Write the trained stages into web/model/ for the browser, one byte per number instead of four."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from model.match import FIRST_LINE
from model.text import load_matches
from model.train import RUNS

TARGET = Path(__file__).parent.parent / "web" / "model"
STAGES = {"0": "step-0", "100": "step-100", "300": "step-300", "1000": "step-1000", "5000": "last"}


def shrink(table):
    """Each row keeps its largest value, the rest become steps from -127 to 127 of it."""
    size = table.abs().amax(dim=1, keepdim=True).clamp(min=1e-9) / 127
    return size, (table / size).round().to(torch.int8)


def packed(tensor):
    if tensor.dim() == 1:
        return tensor.numpy().astype("<f4").tobytes()
    size, steps = shrink(tensor)
    data = size.numpy().astype("<f4").tobytes() + steps.numpy().tobytes()
    return data + bytes(-len(data) % 4)


def teams_by_season():
    teams = defaultdict(set)
    for match in load_matches():
        season, home, away = FIRST_LINE.match(match).groups()
        teams[season] |= {home, away}
    return {season: sorted(teams[season]) for season in sorted(teams, reverse=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="main", help="folder under runs/")
    args = parser.parse_args()
    TARGET.mkdir(parents=True, exist_ok=True)
    for stage, file in STAGES.items():
        saved = torch.load(RUNS / args.name / f"{file}.pt", map_location="cpu", weights_only=True)
        weights = {name: tensor for name, tensor in saved["model"].items() if name != "scores.weight"}
        (TARGET / f"{stage}.bin").write_bytes(b"".join(map(packed, weights.values())))
    about = {
        "config": saved["config"], "words": saved["vocabulary"], "teams": teams_by_season(),
        "tensors": [[name, list(tensor.shape)] for name, tensor in weights.items()],
    }
    (TARGET / "about.json").write_text(json.dumps(about, ensure_ascii=False), encoding="utf-8")
    print(f"{TARGET}: {', '.join(f'{f.name} {f.stat().st_size / 1e6:.1f} MB' for f in sorted(TARGET.iterdir()))}")


if __name__ == "__main__":
    main()
