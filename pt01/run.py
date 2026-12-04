"""Заочная лабораторная 1: биграммная модель на романе «Война и мир»."""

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
SEED = 42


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

def main():
    words = load_words()
    metrics = evaluate_bigrams(words, Counter(words))
    artifacts = HERE / "artifacts"
    artifacts.mkdir(exist_ok=True)
    path = artifacts / "bigram.json"
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Результаты для {len(words):,} слов сохранены в {path}")


if __name__ == "__main__":
    main()
