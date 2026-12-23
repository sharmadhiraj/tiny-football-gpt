"""Write the highlights of an invented match, for example: python -m model.generate Arsenal Chelsea"""
import argparse

import torch

from model.gpt import Config, TinyFootballGPT
from model.text import END, Alphabet
from model.train import RUNS, best_device


def load(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    model = TinyFootballGPT(Config(**saved["config"])).to(device).eval()
    model.load_state_dict(saved["model"])
    return model, Alphabet(saved["alphabet"])


@torch.no_grad()
def generate(model, alphabet, start, temperature=0.8):
    """Yields one character at a time, each picked by chance, likelier ones more often."""
    device = next(model.parameters()).device
    numbers = alphabet.encode(start)
    while len(numbers) < model.config.context:
        scores = model(torch.tensor([numbers], device=device))[0, -1]
        chosen = torch.multinomial(torch.softmax(scores / temperature, dim=-1).cpu(), 1).item()
        if alphabet.characters[chosen] == END:
            return
        numbers.append(chosen)
        yield alphabet.characters[chosen]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home")
    parser.add_argument("away")
    parser.add_argument("--season", default="2025/26")
    parser.add_argument("--model", default="main/best", help="for example main/step-100")
    parser.add_argument("--temperature", type=float, default=0.8, help="lower is safer, higher is wilder")
    parser.add_argument("--seed", type=int, help="repeat the same match")
    args = parser.parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)
    model, alphabet = load(RUNS / f"{args.model}.pt", best_device())
    start = f"Premier League {args.season} | {args.home} v {args.away}\n"
    print(start, end="")
    for character in generate(model, alphabet, start, args.temperature):
        print(character, end="", flush=True)


if __name__ == "__main__":
    main()
