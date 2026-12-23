"""The tiny GPT: reads words, scores every possible next word."""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int
    context: int = 640  # words, long enough for a whole match, so the teams are still visible at full time
    dim: int = 192
    heads: int = 6
    layers: int = 4
    dropout: float = 0.1


def mark_place(x, start):
    """Turns each word's numbers by an angle that grows with its place in the text (rotary position).

    Two words are compared by the difference of their angles, so the model sees "12 words back" instead of
    "word 231", and a habit learned in one place works everywhere.
    """
    length, half = x.shape[-2], x.shape[-1] // 2
    places = torch.arange(start, start + length, device=x.device, dtype=torch.float32)
    speeds = 10000 ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    angles = places[:, None] * speeds
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * angles.cos() - b * angles.sin(), a * angles.sin() + b * angles.cos()], dim=-1)


class Attention(nn.Module):
    """Every word looks back at the earlier ones and collects what it needs."""

    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.query_key_value = nn.Linear(config.dim, 3 * config.dim)
        self.output = nn.Linear(config.dim, config.dim)

    def forward(self, x, memory=None):
        batch, length, dim = x.shape
        q, k, v = (
            part.view(batch, length, self.heads, dim // self.heads).transpose(1, 2)
            for part in self.query_key_value(x).chunk(3, dim=-1)
        )
        reading_all = not memory
        start = memory["k"].shape[2] if memory else 0
        q, k = mark_place(q, start), mark_place(k, start)
        if memory is not None:  # when writing, keep the earlier keys and values instead of working them out again
            if memory:
                k, v = torch.cat([memory["k"], k], dim=2), torch.cat([memory["v"], v], dim=2)
            memory["k"], memory["v"] = k, v
        # No dropout here: it doubles time and memory on a Mac at this length.
        x = F.scaled_dot_product_attention(q, k, v, is_causal=reading_all)
        return self.output(x.transpose(1, 2).reshape(batch, length, dim))


class Layer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention_norm, self.think_norm = nn.LayerNorm(config.dim), nn.LayerNorm(config.dim)
        self.attention = Attention(config)
        self.think = nn.Sequential(
            nn.Linear(config.dim, 4 * config.dim), nn.GELU(), nn.Linear(4 * config.dim, config.dim)
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, memory=None):
        x = x + self.dropout(self.attention(self.attention_norm(x), memory))
        return x + self.dropout(self.think(self.think_norm(x)))


class TinyFootballGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.word = nn.Embedding(config.vocab, config.dim)
        self.layers = nn.ModuleList(Layer(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.dim)
        self.scores = nn.Linear(config.dim, config.vocab)
        self.scores.weight = self.word.weight  # one table for reading and writing makes a name easy to copy
        self.apply(self._start_small)

    @staticmethod
    def _start_small(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.bias)

    def forward(self, words, memory=None):
        """With memory (one empty dict per layer to start), pass only the new words each time."""
        x = self.word(words)
        for i, layer in enumerate(self.layers):
            x = layer(x, memory[i] if memory else None)
        return self.scores(self.norm(x))
