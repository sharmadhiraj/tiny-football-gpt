"""Write the highlights of an invented match, for example: python -m model.generate Arsenal Chelsea"""
import argparse

import torch

from model.gpt import Config, TinyFootballGPT
from model.text import END, Vocabulary
from model.train import RUNS, best_device

TEMPERATURE = 0.65


def load(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    model = TinyFootballGPT(Config(**saved["config"])).to(device).eval()
    model.load_state_dict(saved["model"])
    return model, Vocabulary(saved["vocabulary"])


@torch.no_grad()
def generate(model, vocabulary, start, temperature=TEMPERATURE):
    """Yields one word at a time, each picked by chance, likelier ones more often."""
    device = next(model.parameters()).device
    memory = [{} for _ in model.layers]
    new = vocabulary.encode(start)
    for _ in range(model.config.context - len(new)):
        scores = model(torch.tensor([new], device=device), memory)[0, -1]
        chosen = torch.multinomial(torch.softmax(scores / temperature, dim=-1).cpu(), 1).item()
        if vocabulary.words[chosen] == END:
            return
        new = [chosen]
        yield vocabulary.words[chosen]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home")
    parser.add_argument("away")
    parser.add_argument("--season", default="2025/26")
    parser.add_argument("--model", default="main/last", help="for example main/step-100")
    parser.add_argument("--temperature", type=float, default=TEMPERATURE, help="lower is safer, higher is wilder")
    parser.add_argument("--seed", type=int, help="repeat the same match")
    args = parser.parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)
    model, vocabulary = load(RUNS / f"{args.model}.pt", best_device())
    start = f"Premier League {args.season} | {args.home} v {args.away}\n"
    print(start, end="")
    for word in generate(model, vocabulary, start, args.temperature):
        print(word, end="", flush=True)


if __name__ == "__main__":
    main()
