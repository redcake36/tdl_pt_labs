"""Эксперименты с шириной модели и с корпусом исходников Python."""

import argparse
import csv
import hashlib
import io
import json
import random
import re
import tarfile
from collections import Counter
from dataclasses import replace
from pathlib import PurePosixPath
from urllib.request import urlopen

import torch

from pt01.run import END_OF_WORD, encode_word, learn_bpe

from .run import ARTIFACTS, DEFAULT_BPE, SEED, BPETokenizer, Config, TinyTransformer, load_corpus, train


CPYTHON_REVISION = "0fb18b02c8ad56299d6a2910be0bab8ad601ef24"
CPYTHON_URL = f"https://codeload.github.com/python/cpython/tar.gz/{CPYTHON_REVISION}"
TARGET_BYTES = 2_500_000
CODE_PROMPT = "def add(a, b):\n    "
CODE_UNITS = re.compile(r"\w+|[ \t]+|\r?\n|[^\w \t\r\n]+|\r")
BYTE_SYMBOL_START = 0xE000
BYTE_TO_SYMBOL = tuple(chr(BYTE_SYMBOL_START + byte) for byte in range(256))


def write_csv(name, fields, rows):
    with (ARTIFACTS / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def train_configuration(tokenizer, inputs, validation, config, **sample_options):
    torch.manual_seed(SEED)
    model = TinyTransformer(config, len(tokenizer.tokens)).to(inputs.device)
    curve, samples, minutes = train(model, inputs, validation, tokenizer, config, **sample_options)
    params = sum(parameter.numel() for parameter in model.parameters())
    return curve, samples, minutes, params


def scaling_experiment(device):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    merges = json.loads(DEFAULT_BPE.read_text(encoding="utf-8"))["merges"]
    tokenizer = BPETokenizer(merges)
    training, validation = load_corpus()
    inputs = torch.tensor(tokenizer.encode(training), dtype=torch.long, device=device)
    heldout = torch.tensor(tokenizer.encode(validation), dtype=torch.long, device=device)
    config = Config(steps=400, batch=16, log_interval=50, sample_steps=())
    rows = []
    fig, axis = plt.subplots(figsize=(7.1, 4), layout="constrained")
    for width in (64, 128, 256):
        print(f"Ширина {width}", flush=True)
        settings = replace(config, d_model=width, d_ff=width * 4)
        curve, _, minutes, params = train_configuration(tokenizer, inputs, heldout, settings)
        rows.extend({"width": width, "n_params": params, **point} for point in curve)
        axis.plot([point["step"] for point in curve], [point["val_loss"] for point in curve],
                  marker="o", markersize=3, label=f"Ширина {width}")
        print(f"Параметров: {params}, обучение: {minutes:.2f} мин", flush=True)
    axis.set(title="Влияние ширины трансформера на ошибку валидации",
             xlabel="Шаг оптимизации", ylabel="Validation loss, нат/токен")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    fig.savefig(ARTIFACTS / "scaling.svg", metadata={"Date": None})
    plt.close(fig)
    write_csv("scaling_curve.csv", ("width", "n_params", "step", "train_loss", "val_loss"), rows)


def code_units(text):
    return CODE_UNITS.findall(text)


def to_byte_symbols(unit):
    return "".join(BYTE_TO_SYMBOL[byte] for byte in unit.encode("utf-8"))


class CodeBPE:
    def __init__(self, units):
        counts = Counter(to_byte_symbols(unit) for unit in units)
        merges = learn_bpe(counts, 1500)
        self.ranks = {}
        for rank, pair in enumerate(merges):
            self.ranks.setdefault(pair, rank)
        vocabulary = set(BYTE_TO_SYMBOL) | {END_OF_WORD} | {"".join(pair) for pair in merges}
        self.tokens = sorted(vocabulary)
        self.token_ids = {token: index for index, token in enumerate(self.tokens)}
        self.encoded = {}

    def encode(self, units):
        ids = []
        for unit in units:
            if unit not in self.encoded:
                tokens = encode_word(to_byte_symbols(unit), self.ranks)
                self.encoded[unit] = tuple(self.token_ids[token] for token in tokens)
            ids.extend(self.encoded[unit])
        return ids

    def decode(self, ids):
        chars = "".join(self.tokens[index].removesuffix(END_OF_WORD) for index in ids)
        return bytes(ord(symbol) - BYTE_SYMBOL_START for symbol in chars).decode("utf-8", errors="replace")


def python_files():
    with urlopen(CPYTHON_URL, timeout=90) as response:
        archive = response.read()
    files = []
    size = 0
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as source:
        for member in sorted(source.getmembers(), key=lambda entry: entry.name):
            relative = PurePosixPath(member.name).parts[1:]
            if (
                not member.isfile() or not relative or relative[0] != "Lib"
                or not member.name.endswith(".py")
                or any(part in {"test", "tests"} for part in relative)
                or relative[-1].startswith("test_")
            ):
                continue
            data = source.extractfile(member).read()
            try:
                content = data.decode("utf-8")
            except UnicodeDecodeError:
                continue
            files.append(("/".join(relative), content))
            size += len(data)
            if size >= TARGET_BYTES:
                break
    if not 2_000_000 <= size <= 5_000_000:
        raise ValueError(f"Размер корпуса вне диапазона задания: {size}")
    return files, size


def python_experiment(device):
    files, size = python_files()
    random.Random(SEED).shuffle(files)
    split = len(files) * 9 // 10
    training, validation = files[:split], files[split:]
    train_text = "\n\n".join(text for _, text in training)
    val_text = "\n\n".join(text for _, text in validation)
    train_units = code_units(train_text)
    tokenizer = CodeBPE(train_units)
    train_ids = tokenizer.encode(train_units)
    val_ids = tokenizer.encode(code_units(val_text))
    for text, ids in ((train_text, train_ids), (val_text, val_ids)):
        if tokenizer.decode(ids) != text:
            raise ValueError("Токенизация изменила исходники Python")
    inputs = torch.tensor(train_ids, dtype=torch.long, device=device)
    heldout = torch.tensor(val_ids, dtype=torch.long, device=device)
    config = Config(steps=500, batch=16, log_interval=50, sample_steps=(0, 100, 250, 500))
    print(f"Корпус Python: {size:,} байт, {len(files)} файлов, словарь {len(tokenizer.tokens)}", flush=True)
    curve, samples, minutes, params = train_configuration(
        tokenizer, inputs, heldout, config, sample_prompt=CODE_PROMPT, split_prompt=code_units,
    )
    write_csv("python_train_curve.csv", ("step", "train_loss", "val_loss"), curve)
    result = {
        "source": "https://github.com/python/cpython",
        "revision": CPYTHON_REVISION,
        "source_bytes": size,
        "train_files": [path for path, _ in training],
        "validation_files": [path for path, _ in validation],
        "train_sha256": hashlib.sha256(train_text.encode("utf-8")).hexdigest(),
        "validation_sha256": hashlib.sha256(val_text.encode("utf-8")).hexdigest(),
        "train_tokens": len(train_ids), "validation_tokens": len(val_ids),
        "vocab_size": len(tokenizer.tokens), "bpe_merges": len(tokenizer.ranks),
        "seed": SEED, "d_model": config.d_model, "context": config.context,
        "n_params": params, "steps": config.steps, "batch": config.batch,
        "minutes": minutes, "device": str(device), "prompt": CODE_PROMPT,
        "temperature": 0.8, "samples": samples,
    }
    (ARTIFACTS / "python_corpus.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("scaling", "python"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
        torch.set_num_interop_threads(1)
    (scaling_experiment if args.experiment == "scaling" else python_experiment)(device)


if __name__ == "__main__":
    main()
