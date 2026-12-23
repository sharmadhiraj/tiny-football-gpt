"""The tiny GPT: reads characters, scores every possible next character."""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int
    context: int = 1536  # long enough for a whole match, so the teams are still visible at full time
    dim: int = 192
    heads: int = 6
    layers: int = 4
    dropout: float = 0.1


class Attention(nn.Module):
    """Every character looks back at the earlier ones and collects what it needs."""

    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.query_key_value = nn.Linear(config.dim, 3 * config.dim)
        self.output = nn.Linear(config.dim, config.dim)

    def forward(self, x):
        batch, length, dim = x.shape
        q, k, v = (
            part.view(batch, length, self.heads, dim // self.heads).transpose(1, 2)
            for part in self.query_key_value(x).chunk(3, dim=-1)
        )
        # No dropout here: it doubles time and memory on a Mac at this length.
        x = F.scaled_dot_product_attention(q, k, v, is_causal=True)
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

    def forward(self, x):
        x = x + self.dropout(self.attention(self.attention_norm(x)))
        return x + self.dropout(self.think(self.think_norm(x)))


class TinyFootballGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.character = nn.Embedding(config.vocab, config.dim)
        self.position = nn.Embedding(config.context, config.dim)
        self.layers = nn.ModuleList(Layer(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.dim)
        self.scores = nn.Linear(config.dim, config.vocab)
        self.apply(self._start_small)

    @staticmethod
    def _start_small(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.bias)

    def forward(self, characters):
        x = self.character(characters) + self.position(torch.arange(characters.shape[1], device=characters.device))
        for layer in self.layers:
            x = layer(x)
        return self.scores(self.norm(x))
