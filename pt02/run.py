"""Заочная лабораторная 2. Обучение декодера-трансформера на «Войне и мире»."""

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

import torch
import torch.nn.functional as F
from torch import nn


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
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
SAMPLE_TEMPERATURE = 0.8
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


def batch_windows(tokens, context, batch, rng):
    starts = torch.randint(0, len(tokens) - context, (batch,), device=tokens.device, generator=rng)
    positions = torch.arange(context + 1, device=tokens.device)
    windows = tokens[starts[:, None] + positions]
    return windows[:, :-1], windows[:, 1:]


def next_token_loss(model, inputs, targets):
    logits = model(inputs)
    return F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1))


@torch.inference_mode()
def validation_loss(model, inputs, targets):
    model.eval()
    return next_token_loss(model, inputs, targets).item()


@torch.inference_mode()
def generate(
    model, tokenizer, prompt, max_new_tokens, temperature=1.0, top_p=None, *, rng,
    split_prompt=normalize,
):
    model.eval()
    prompt_ids = tokenizer.encode(split_prompt(prompt))
    ids = torch.empty((1, len(prompt_ids) + max_new_tokens), dtype=torch.long, device=rng.device)
    ids[0, :len(prompt_ids)] = torch.tensor(prompt_ids, dtype=torch.long, device=rng.device)
    for index in range(len(prompt_ids), ids.size(1)):
        inputs = ids[:, max(0, index - model.context):index]
        logits = model(inputs, only_last=True)[0]
        if temperature == 0:
            choice = logits.argmax()
        else:
            weights = F.softmax(logits / temperature, dim=-1)
            if top_p is None:
                choice = torch.multinomial(weights, 1, generator=rng)[0]
            else:
                sorted_weights, order = weights.sort(descending=True)
                mass_before = sorted_weights.cumsum(0) - sorted_weights
                kept_weights = sorted_weights.masked_fill(mass_before >= top_p, 0)
                choice = order[torch.multinomial(kept_weights, 1, generator=rng)[0]]
        ids[0, index] = choice

    all_ids = ids[0].tolist()
    return tokenizer.decode(all_ids), all_ids[len(prompt_ids):]


def train(
    model, train_tokens, val_tokens, tokenizer, config, *,
    sample_prompt=PROMPT, split_prompt=normalize,
):
    device = train_tokens.device
    train_rng = torch.Generator(device=device).manual_seed(SEED + 1)
    eval_rng = torch.Generator(device=device).manual_seed(SEED + 2)
    validation = batch_windows(val_tokens, config.context, 20, eval_rng)
    initial_batch = batch_windows(train_tokens, config.context, 20, eval_rng)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)

    curve = []
    samples = []
    loss_sum = torch.zeros((), device=device)
    start_time = perf_counter()
    for step in range(config.steps + 1):
        if step > 0:
            model.train()
            inputs, targets = batch_windows(train_tokens, config.context, config.batch, train_rng)
            optimizer.zero_grad(set_to_none=True)
            loss = next_token_loss(model, inputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += loss.detach()

        if step % config.log_interval == 0:
            if step == 0:
                mean_train_loss = validation_loss(model, *initial_batch)
            else:
                mean_train_loss = loss_sum.item() / config.log_interval
            mean_val_loss = validation_loss(model, *validation)
            curve.append({"step": step, "train_loss": mean_train_loss, "val_loss": mean_val_loss})
            loss_sum.zero_()
            elapsed = perf_counter() - start_time
            print(
                f"{step:>4}/{config.steps}: train={mean_train_loss:.4f}, "
                f"val={mean_val_loss:.4f}, {elapsed:.1f} s",
                flush=True,
            )

        if step in config.sample_steps:
            sample_rng = torch.Generator(device=device).manual_seed(SEED + 3)
            text, _ = generate(
                model, tokenizer, sample_prompt, 60, SAMPLE_TEMPERATURE, rng=sample_rng,
                split_prompt=split_prompt,
            )
            samples.append({"step": step, "text": text})

    return curve, samples, (perf_counter() - start_time) / 60


def first_repeat(ids):
    seen = set()
    for index in range(len(ids) - 3):
        quad = tuple(ids[index:index + 4])
        if quad in seen:
            return index
        seen.add(quad)
    return None


def compare_generation(model, tokenizer, config, device):
    modes = (("greedy", 0.0, None), ("t0.7", 0.7, None), ("t1.5", 1.5, None), ("top_p0.9", 1.0, 0.9))
    runs = []
    for name, temperature, top_p in modes:
        rng = torch.Generator(device=device).manual_seed(SEED + 4)
        text, ids = generate(
            model, tokenizer, PROMPT, config.generation_tokens, temperature, top_p, rng=rng
        )
        runs.append({
            "name": name,
            "temperature": temperature,
            "top_p": top_p,
            "text": text,
            "ids": ids,
            "n_tokens": len(ids),
            "loop_start": first_repeat(ids) if name == "greedy" else None,
        })
    return {"model": "tiny", "prompt": PROMPT, "max_new_tokens": config.generation_tokens, "runs": runs}


def bigram_nll(training, words, alpha):
    followers = defaultdict(Counter)
    for previous, word in pairwise(training):
        followers[previous][word] += 1
    context_counts = {word: counts.total() for word, counts in followers.items()}
    vocab_size = len(set(training)) + 1  # Как в работе 1, включая <unk>.

    # Вне обучающего словаря счетчик перехода равен нулю, как и для <unk>.
    return -math.fsum(
        math.log(
            (followers.get(previous, {}).get(word, 0) + alpha)
            / (context_counts.get(previous, 0) + alpha * vocab_size)
        )
        for previous, word in pairwise(words)
    )


@torch.inference_mode()
def transformer_nll(model, ids, first_word_tokens, batch_size):
    model.eval()
    context = model.context
    prefix_length = min(context + 1, len(ids))
    loss = 0.0
    if first_word_tokens < prefix_length:
        logits = model(ids[:prefix_length - 1].unsqueeze(0))[0]
        targets = ids[first_word_tokens:prefix_length]
        loss = F.cross_entropy(logits[first_word_tokens - 1:], targets, reduction="sum").item()

    # Каждому следующему токену даем все доступные 128 позиций слева.
    if len(ids) > prefix_length:
        start = max(1, first_word_tokens - context)
        windows = ids.unfold(0, context + 1, 1)[start:]
        for batch in windows.split(batch_size):
            logits = model(batch[:, :-1], only_last=True)
            loss += F.cross_entropy(logits, batch[:, -1], reduction="sum").item()
    return loss


def evaluate(model, tokenizer, training, validation, config, device):
    words = validation[:config.eval_words]
    alpha = 0.01
    bigram_loss = bigram_nll(training, words, alpha)
    ids = torch.tensor(tokenizer.encode(words), dtype=torch.long, device=device)
    first_word_tokens = len(tokenizer.encode_word(words[0]))
    tiny_loss = transformer_nll(model, ids, first_word_tokens, config.batch)

    results = {"words": len(words)}
    for name, loss, tokens in (
        ("bigram", bigram_loss, len(words) - 1),
        ("tiny", tiny_loss, len(ids) - first_word_tokens),
    ):
        nats_per_word = loss / len(words)
        results[name] = {
            "tokens": tokens,
            "nats_total": loss,
            "nats_per_word": nats_per_word,
            "ppl_per_word": math.exp(nats_per_word),
        }
    results["bigram"]["alpha"] = alpha
    return results


def write_artifacts(config_data, curve, samples, generation, evaluation):
    ARTIFACTS.mkdir(exist_ok=True)
    with (ARTIFACTS / "train_curve.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("step", "train_loss", "val_loss"))
        writer.writeheader()
        writer.writerows(curve)
    for name, data in (
        ("tiny_config", config_data),
        ("samples", {"prompt": PROMPT, "temperature": SAMPLE_TEMPERATURE, "samples": samples}),
        ("generation", generation),
        ("eval", evaluation),
    ):
        path = ARTIFACTS / f"{name}.json"
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="200 шагов для проверки в CI")
    parser.add_argument("--bpe", type=Path, default=DEFAULT_BPE, help="путь к bpe.json из работы 1")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if not args.bpe.is_file():
        parser.error(f"файл BPE не найден: {args.bpe}")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA недоступна")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
        torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)

    config = Config(
        steps=200, batch=16, log_interval=25, sample_steps=(0, 50, 100, 200),
        generation_tokens=40, eval_words=300,
    ) if args.fast else Config()
    merges = json.loads(args.bpe.read_text(encoding="utf-8"))["merges"]
    tokenizer = BPETokenizer(merges)
    training, validation = load_corpus()
    train_tokens = torch.tensor(tokenizer.encode(training), dtype=torch.long, device=device)
    val_tokens = torch.tensor(tokenizer.encode(validation), dtype=torch.long, device=device)
    model = TinyTransformer(config, len(tokenizer.tokens)).to(device)

    print(f"{device}: {len(train_tokens):,} train tokens, {len(val_tokens):,} validation tokens", flush=True)
    curve, samples, train_minutes = train(model, train_tokens, val_tokens, tokenizer, config)
    generation = compare_generation(model, tokenizer, config, device)
    evaluation = evaluate(model, tokenizer, training, validation, config, device)
    config_data = {
        "vocab_size": len(tokenizer.tokens),
        "d_model": config.d_model,
        "n_layers": config.n_layers,
        "n_heads": config.n_heads,
        "d_ff": config.d_ff,
        "context": config.context,
        "n_params": sum(parameter.numel() for parameter in model.parameters()),
        "steps": config.steps,
        "batch": config.batch,
        "lr": config.lr,
        "seed": SEED,
        "train_tokens": len(train_tokens),
        "val_tokens": len(val_tokens),
        "bpe_merges": len(merges),
        "train_minutes": train_minutes,
        "device": device.type,
    }
    write_artifacts(config_data, curve, samples, generation, evaluation)
    print(f"Результаты сохранены в {ARTIFACTS}")


if __name__ == "__main__":
    main()
