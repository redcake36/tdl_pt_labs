"""Заочная лабораторная 1: биграммная модель и BPE на романе «Война и мир»."""

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent
CORPUS_PATH = HERE / "corpus.txt"
CORPUS_URL = (
    "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/"
    "master/books_before/WarAndPeace.txt"
)
WORD_PATTERN = re.compile(r"[а-я]+(?:-[а-я]+)*")
UNKNOWN_WORD = "<unk>"
END_OF_WORD = "</w>"
SEED = 42
MIN_BPE_FREQUENCY = 5
BPE_EXAMPLES = ("наполеон", "сказала", "неудовольствие")


def load_words():
    if not CORPUS_PATH.exists():
        with urlopen(CORPUS_URL, timeout=60) as response:
            text = response.read().decode("utf-8-sig")
        CORPUS_PATH.write_text(text, encoding="utf-8")

    text = CORPUS_PATH.read_text(encoding="utf-8")
    return WORD_PATTERN.findall(text.lower().replace("ё", "е"))


class BigramModel:
    def fit(self, words):
        self.word_counts = Counter(words)
        self.vocabulary = sorted(self.word_counts)
        self.vocab_size = len(self.vocabulary) + 1  # Включая <unk>.
        self.followers = defaultdict(Counter)
        for previous, word in pairwise(words):
            self.followers[previous][word] += 1
        self.context_counts = {
            previous: counts.total() for previous, counts in self.followers.items()
        }

    def prob(self, previous, word, alpha=0.01):
        if word not in self.word_counts:
            word = UNKNOWN_WORD
        count = self.followers.get(previous, {}).get(word, 0)
        context_count = self.context_counts.get(previous, 0)
        return (count + alpha) / (context_count + alpha * self.vocab_size)

    def logprob(self, words, alpha=0.01):
        return math.fsum(
            math.log(self.prob(previous, word, alpha))
            for previous, word in pairwise(words)
        )

    def generate(self, start, length, temperature, rng, alpha=0.01):
        words = [start]
        exponent = 1 / temperature
        for _ in range(length - 1):
            counts = self.followers.get(words[-1], {})
            # Знаменатель одинаков для всех слов и сокращается при нормировке.
            weights = [
                (counts.get(word, 0) + alpha) ** exponent for word in self.vocabulary
            ]
            words.append(rng.choices(self.vocabulary, weights=weights, k=1)[0])
        return words


def evaluate_bigrams(words, word_counts):
    split = len(words) * 9 // 10
    train, validation = words[:split], words[split:]
    model = BigramModel()
    model.fit(train)

    sentence = validation[:12]
    shuffled = sentence.copy()
    random.Random(SEED).shuffle(shuffled)
    alpha = 0.01
    likelihood = {
        "sentence": " ".join(sentence),
        "shuffled": " ".join(shuffled),
        "alpha": alpha,
        "logprob_sentence": model.logprob(sentence, alpha),
        "logprob_shuffled": model.logprob(shuffled, alpha),
        "unseen_pairs_in_sentence": sum(
            word not in model.followers.get(previous, {})
            for previous, word in pairwise(sentence)
        ),
    }

    generation = []
    rng = random.Random(SEED)
    for temperature in (0.5, 1.0, 2.0):
        for start in ("князь", "она"):
            sample = model.generate(start, 30, temperature, rng)
            generation.append({
                "temperature": temperature,
                "start": start,
                "text": " ".join(sample),
            })

    return {
        "corpus": CORPUS_URL,
        "words": len(words),
        "train_words": len(train),
        "val_words": len(validation),
        "vocab_size": len(model.vocabulary),
        "top20": word_counts.most_common(20),
        "perplexity": {
            label: math.exp(-model.logprob(validation, float(label)) / (len(validation) - 1))
            for label in ("1", "0.1", "0.01")
        },
        "likelihood": likelihood,
        "generation": generation,
    }


def merge_pair(symbols, pair):
    merged = []
    index = 0
    while index < len(symbols):
        if symbols[index:index + 2] == pair:
            merged.append("".join(pair))
            index += 2
        else:
            merged.append(symbols[index])
            index += 1
    return tuple(merged)


def learn_bpe(word_counts, num_merges):
    word_symbols = {
        word: (*word, END_OF_WORD)
        for word, count in word_counts.items()
        if count >= MIN_BPE_FREQUENCY
    }
    pair_counts = Counter()
    words_by_pair = defaultdict(set)
    for word, symbols in word_symbols.items():
        for pair in pairwise(symbols):
            pair_counts[pair] += word_counts[word]
            words_by_pair[pair].add(word)

    merges = []
    for _ in range(num_merges):
        if not pair_counts:
            raise ValueError("В корпусе недостаточно пар для требуемого числа слияний BPE")
        # При равной частоте выбор определяется лексикографическим порядком пары.
        best = max(pair_counts, key=lambda pair: (pair_counts[pair], pair))
        merges.append(best)

        # После слияния пересчитываются только затронутые слова и пары.
        for word in tuple(words_by_pair[best]):
            before = word_symbols[word]
            after = merge_pair(before, best)
            word_symbols[word] = after
            old_counts = Counter(pairwise(before))
            new_counts = Counter(pairwise(after))
            for pair in old_counts.keys() | new_counts.keys():
                delta = new_counts[pair] - old_counts[pair]
                pair_counts[pair] += delta * word_counts[word]
                if old_counts[pair] == 0:
                    words_by_pair[pair].add(word)
                elif new_counts[pair] == 0:
                    words_by_pair[pair].remove(word)
                if pair_counts[pair] == 0:
                    del pair_counts[pair]
                    del words_by_pair[pair]
    return merges


def encode_word(word, ranks):
    symbols = [*word, END_OF_WORD]
    while True:
        best = min(
            (
                (ranks[pair], index)
                for index, pair in enumerate(pairwise(symbols))
                if pair in ranks
            ),
            default=None,
        )
        if best is None:
            return symbols
        _, index = best
        symbols[index:index + 2] = [symbols[index] + symbols[index + 1]]


def evaluate_bpe(word_counts, num_merges):
    merges = learn_bpe(word_counts, num_merges)
    ranks = {}
    for rank, pair in enumerate(merges):
        ranks.setdefault(pair, rank)

    words = word_counts.total()
    chars = sum(len(word) * count for word, count in word_counts.items())
    tokens = sum(
        len(encode_word(word, ranks)) * count for word, count in word_counts.items()
    )
    vocabulary = {char for word in word_counts for char in word}
    vocabulary.add(END_OF_WORD)
    vocabulary.update("".join(pair) for pair in merges)

    return {
        "num_merges": len(merges),
        "vocab_size": len(vocabulary),
        "merges": merges,
        "stats": {
            "chars": chars,
            "words": words,
            "tokens_bpe": tokens,
            "tokens_per_word": tokens / words,
            "compression_vs_chars": chars / tokens,
        },
        "examples": {word: encode_word(word, ranks) for word in BPE_EXAMPLES},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="200 слияний BPE для проверки в CI")
    args = parser.parse_args()

    words = load_words()
    word_counts = Counter(words)
    bigram = evaluate_bigrams(words, word_counts)
    bpe = evaluate_bpe(word_counts, 200 if args.fast else 1500)

    artifacts = HERE / "artifacts"
    artifacts.mkdir(exist_ok=True)
    for name, data in (("bigram", bigram), ("bpe", bpe)):
        path = artifacts / f"{name}.json"
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Результаты для {len(words):,} слов сохранены в {artifacts}")


if __name__ == "__main__":
    main()
