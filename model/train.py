"""Train the tiny GPT on data/matches.txt. Safe to stop: run again with --resume to continue."""
import argparse
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from model.gpt import Config, TinyFootballGPT
from model.match import opening
from model.practice import Practice
from model.text import IGNORE, Vocabulary, batch_of, load_matches, split

RUNS = Path(__file__).parent.parent / "runs"
STAGES = {0, 100, 300, 1000}  # saved for the "watch it learn" comparison, besides the last model


def best_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def loss_of(model, encoded, device, skip=()):
    inputs, targets = batch_of(encoded, model.config.context, skip)
    scores = model(inputs.to(device))
    return F.cross_entropy(scores.flatten(0, 1), targets.to(device).flatten(), ignore_index=IGNORE)


@torch.no_grad()
def average_loss(model, encoded, device, batch):
    model.eval()
    total = words = 0
    for start in range(0, len(encoded), batch):
        part = encoded[start : start + batch]
        size = sum(min(len(m) - 1, model.config.context) for m in part)
        total += loss_of(model, part, device).item() * size
        words += size
    model.train()
    return total / words


def learning_rate(step, steps, peak, warmup=100):
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))


def save(path, model, vocabulary, step, loss, **more):
    partial = path.with_suffix(".part")
    torch.save(
        {"config": asdict(model.config), "vocabulary": vocabulary.words, "model": model.state_dict(), "step": step,
         "loss": loss, **more}, partial,
    )
    partial.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="main", help="folder under runs/")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--real", type=int, default=8, help="real matches per step")
    parser.add_argument("--practice", type=int, default=8, help="practice matches per step")
    parser.add_argument("--rate", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--check-every", type=int, default=100)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    device, folder = best_device(), RUNS / args.name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "last.pt").exists() and not args.resume:
        raise SystemExit(f"{folder} already has a run. Use --resume to continue it, or another --name.")

    torch.manual_seed(1)
    matches = load_matches()
    train, test = split(matches)
    practice = Practice(train)
    vocabulary = Vocabulary.of([*matches, practice.shuffle(train[0], random.Random(0))])
    test = [vocabulary.encode(match) for match in test]
    model = TinyFootballGPT(Config(vocab=len(vocabulary.words), dropout=args.dropout)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.rate, weight_decay=0.05)
    first = 0
    if args.resume:
        saved = torch.load(folder / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        first = saved["step"]

    print(f"{device}, {sum(p.numel() for p in model.parameters()):,} numbers to learn, "
          f"{len(train)} matches to train on, {len(test)} held back", flush=True)
    log, started = folder / "log.csv", time.time()
    if first == 0:
        log.write_text("step,train,test,minutes\n")
    recent = []
    for step in range(first, args.steps + 1):
        if step in STAGES:
            save(folder / f"step-{step}.pt", model, vocabulary, step, None)
        if step % args.check_every == 0 or step == args.steps:
            test_loss = average_loss(model, test, device, args.real + args.practice)
            train_loss = sum(recent) / len(recent) if recent else float("nan")
            minutes = (time.time() - started) / 60
            print(f"step {step:5}  train {train_loss:.3f}  test {test_loss:.3f}  {minutes:.1f} min", flush=True)
            with log.open("a") as file:
                file.write(f"{step},{train_loss:.4f},{test_loss:.4f},{minutes:.2f}\n")
            recent = []
            save(folder / "last.pt", model, vocabulary, step, test_loss, optimizer=optimizer.state_dict())
        if step == args.steps:
            break
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, args.steps, args.rate)
        pick = random.Random(step)
        real = [vocabulary.encode(match) for match in pick.sample(train, args.real)]
        shuffled = [practice.shuffle(match, pick) for match in pick.sample(train, args.practice)]
        # Practice line-ups are pure chance, there is nothing to learn from guessing them.
        skip = [0] * len(real) + [len(vocabulary.encode(opening(match))) for match in shuffled]
        loss = loss_of(model, real + [vocabulary.encode(match) for match in shuffled], device, skip)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 10 == 0:
            recent.append(loss.item())
            if device == "mps":
                torch.mps.empty_cache()  # otherwise unused memory piles up and the Mac slows down


if __name__ == "__main__":
    main()
