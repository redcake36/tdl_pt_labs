"""Заочная лабораторная 2. Подготовка корпуса и декодер-трансформер."""

import json
import math
import re
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from urllib.request import urlopen

import torch
import torch.nn.functional as F
from torch import nn


HERE = Path(__file__).resolve().parent
DEFAULT_BPE = HERE.parent / "pt01" / "artifacts" / "bpe.json"
CORPUS_PATH = HERE / "corpus.txt"
CORPUS_URL = (
    "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/"
    "master/books_before/WarAndPeace.txt"
)
WORD_PATTERN = re.compile(r"[а-я]+(?:-[а-я]+)*")
ALPHABET = "абвгдежзийклмнопрстуфхцчшщъыьэюя-"
END_OF_WORD = "</w>"
PROMPT = "князь андрей"
SEED = 42


def normalize(text):
    return WORD_PATTERN.findall(text.lower().replace("ё", "е"))


def load_corpus():
    if not CORPUS_PATH.exists():
        with urlopen(CORPUS_URL, timeout=60) as response:
            text = response.read().decode("utf-8-sig")
        CORPUS_PATH.write_text(text, encoding="utf-8")
    words = normalize(CORPUS_PATH.read_text(encoding="utf-8"))
    split = len(words) * 9 // 10
    return words[:split], words[split:]


class BPETokenizer:
    def __init__(self, merges):
        self.ranks = {}
        vocabulary = set(ALPHABET) | {END_OF_WORD}
        for rank, pair in enumerate(merges):
            self.ranks.setdefault(tuple(pair), rank)
            vocabulary.add("".join(pair))
        self.tokens = sorted(vocabulary)
        self.token_ids = {token: index for index, token in enumerate(self.tokens)}
        self.words = {}

    def encode_word(self, word):
        if word in self.words:
            return self.words[word]

        symbols = [*word, END_OF_WORD]
        while True:
            best = min(
                (
                    (self.ranks[pair], index)
                    for index, pair in enumerate(pairwise(symbols))
                    if pair in self.ranks
                ),
                default=None,
            )
            if best is None:
                break
            _, index = best
            symbols[index:index + 2] = [symbols[index] + symbols[index + 1]]

        ids = tuple(self.token_ids[symbol] for symbol in symbols)
        self.words[word] = ids
        return ids

    def encode(self, words):
        return [token for word in words for token in self.encode_word(word)]

    def decode(self, ids):
        text = "".join(self.tokens[index] for index in ids)
        return text.replace(END_OF_WORD, " ").strip()


@dataclass(frozen=True)
class Config:
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 512
    context: int = 128
    steps: int = 2000
    batch: int = 32
    lr: float = 0.001
    log_interval: int = 100
    sample_steps: tuple = (0, 100, 500, 2000)
    generation_tokens: int = 80
    eval_words: int = 2000


class CausalAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.query = nn.Linear(config.d_model, config.d_model)
        self.key = nn.Linear(config.d_model, config.d_model)
        self.value = nn.Linear(config.d_model, config.d_model)
        self.output = nn.Linear(config.d_model, config.d_model)

    def split_heads(self, x):
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x, mask):
        query = self.split_heads(self.query(x))
        key = self.split_heads(self.key(x))
        value = self.split_heads(self.value(x))

        scores = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # При softmax будущие позиции получают нулевой вес.
        scores = scores.masked_fill(mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        attended = (weights @ value).transpose(1, 2).reshape(x.shape)
        return self.output(attended)


class DecoderBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.d_model)
        self.attention = CausalAttention(config)
        self.ff_norm = nn.LayerNorm(config.d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Linear(config.d_ff, config.d_model),
        )

    def forward(self, x, mask):
        x = x + self.attention(self.attention_norm(x), mask)
        return x + self.feed_forward(self.ff_norm(x))


class TinyTransformer(nn.Module):
    def __init__(self, config, vocab_size):
        super().__init__()
        self.context = config.context
        self.token_embedding = nn.Embedding(vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.context, config.d_model)
        self.blocks = nn.ModuleList(DecoderBlock(config) for _ in range(config.n_layers))
        self.output_norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, vocab_size)
        mask = torch.ones(config.context, config.context, dtype=torch.bool).triu(1)
        self.register_buffer("causal_mask", mask, persistent=False)

        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, ids, only_last=False):
        length = ids.size(1)
        positions = torch.arange(length, device=ids.device)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        mask = self.causal_mask[:length, :length]
        for block in self.blocks:
            x = block(x, mask)
        if only_last:
            x = x[:, -1]
        return self.head(self.output_norm(x))

def main():
    torch.manual_seed(SEED)
    merges = json.loads(DEFAULT_BPE.read_text(encoding="utf-8"))["merges"]
    tokenizer = BPETokenizer(merges)
    inputs = torch.tensor([tokenizer.encode(normalize(PROMPT))], dtype=torch.long)
    model = TinyTransformer(Config(), len(tokenizer.tokens)).eval()
    with torch.inference_mode():
        logits = model(inputs)
    print(f"Форма логитов: {tuple(logits.shape)}")


if __name__ == "__main__":
    main()
