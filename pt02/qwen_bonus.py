"""Оценка Qwen3 и проверка собственной жадной генерации с KV-кэшем."""

import argparse
import csv
import json
import math
from statistics import median
from time import perf_counter

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .run import ARTIFACTS, load_corpus


MODEL = "Qwen/Qwen3-0.6B-Base"
REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
PROMPT = "Князь Андрей вошел в комнату и"
NEW_TOKENS = 30


@torch.inference_mode()
def score_words(model, tokenizer, words):
    text = " ".join(words)
    features = tokenizer(text, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
    ids = features.input_ids
    offsets = features.offset_mapping[0].tolist()
    first_word_end = len(words[0])
    if any(start < first_word_end < end for start, end in offsets):
        raise ValueError("Граница первого слова проходит внутри токена Qwen")
    prefix_size = sum(end <= first_word_end for _, end in offsets)

    # Полный контекст передаётся декодеру один раз. Проекция в большой
    # словарь считается по частям, чтобы не хранить все логиты в памяти.
    states = model.base_model(input_ids=ids[:, :-1], use_cache=False).last_hidden_state[0]
    outputs = model.get_output_embeddings()
    total = 0.0
    for start in range(prefix_size, ids.size(1), 128):
        stop = min(start + 128, ids.size(1))
        logits = outputs(states[start - 1:stop - 1]).float()
        total += F.cross_entropy(logits, ids[0, start:stop], reduction="sum").item()
    nats_per_word = total / len(words)
    return {
        "model": MODEL, "revision": REVISION, "tokens": ids.size(1) - prefix_size,
        "nats_total": total, "nats_per_word": nats_per_word,
        "ppl_per_word": math.exp(nats_per_word),
    }


@torch.inference_mode()
def generate_greedy(model, prompt_ids, max_new_tokens, *, use_cache):
    sequence = prompt_ids
    past = None
    for _ in range(max_new_tokens):
        inputs = sequence[:, -1:] if past is not None else sequence
        result = model(input_ids=inputs, past_key_values=past, use_cache=use_cache, logits_to_keep=1)
        next_token = result.logits[:, -1].argmax(dim=-1, keepdim=True)
        sequence = torch.cat((sequence, next_token), dim=1)
        past = result.past_key_values
    return sequence[:, prompt_ids.size(1):]


@torch.inference_mode()
def benchmark_generation(model, tokenizer):
    prompt_ids = tokenizer(PROMPT, return_tensors="pt", add_special_tokens=False).input_ids
    attention = torch.ones_like(prompt_ids)
    reference = model.generate(
        prompt_ids, attention_mask=attention, do_sample=False,
        max_new_tokens=NEW_TOKENS, pad_token_id=tokenizer.eos_token_id,
    )[:, prompt_ids.size(1):]
    modes = {"cache": True, "no_cache": False}
    measured = {name: [] for name in modes}
    warmups = {}
    for name, enabled in modes.items():
        warmups[name] = generate_greedy(model, prompt_ids, NEW_TOKENS, use_cache=enabled)
        if not torch.equal(reference, warmups[name]):
            raise ValueError(f"Жадная генерация ({name}) отличается от model.generate")

    for repetition in range(3):
        order = tuple(modes) if repetition % 2 == 0 else tuple(reversed(modes))
        for name in order:
            start = perf_counter()
            ids = generate_greedy(model, prompt_ids, NEW_TOKENS, use_cache=modes[name])
            measured[name].append(perf_counter() - start)
            if not torch.equal(reference, ids):
                raise ValueError(f"Повтор ({name}) дал другую последовательность")
    rows = []
    new_tokens = reference.size(1)
    for name, times in measured.items():
        seconds = median(times)
        rows.append({"mode": name, "new_tokens": new_tokens, "seconds": seconds,
                     "tokens_per_second": new_tokens / seconds})
    check = {
        "model": MODEL, "revision": REVISION, "prompt": PROMPT,
        "prompt_ids": prompt_ids[0].tolist(), "ours_ids": warmups["cache"][0].tolist(),
        "hf_ids": reference[0].tolist(), "match": True, "device": "cpu",
        "threads": torch.get_num_threads(), "repetitions": 3,
    }
    return check, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--score-only", action="store_true", help="Дополнить текущий eval.json")
    mode.add_argument("--benchmark-only", action="store_true", help="Замерить жадную генерацию")
    args = parser.parse_args()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).eval()

    if not args.benchmark_only:
        path = ARTIFACTS / "eval.json"
        evaluation = json.loads(path.read_text(encoding="utf-8"))
        _, validation = load_corpus()
        evaluation["qwen"] = score_words(model, tokenizer, validation[:evaluation["words"]])
        path.write_text(json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Qwen: {evaluation['qwen']['nats_per_word']:.3f} нат на слово", flush=True)

    if not args.score_only:
        check, rows = benchmark_generation(model, tokenizer)
        (ARTIFACTS / "greedy_check.json").write_text(
            json.dumps(check, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        with (ARTIFACTS / "speed.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("mode", "new_tokens", "seconds", "tokens_per_second"))
            writer.writeheader()
            writer.writerows(rows)
        for row in rows:
            print(f"{row['mode']}: {row['tokens_per_second']:.2f} токена/с", flush=True)


if __name__ == "__main__":
    main()
