"""Reproducible benchmark: SNS segmentation throughput.

Usage:
    python benchmarks/bench_war_and_peace.py --vocab-file vocab.txt --text-file text.txt

If no files provided, runs a small synthetic benchmark.
"""

import argparse
import time

from sns import SaccadicSegmenter, SNSConfig


def synthetic_benchmark() -> None:
    """Run a small synthetic benchmark with built-in vocabulary."""
    vocab = [
        "купить", "купол", "купе", "купец", "куплет",
        "прибор", "пример", "природа", "привет",
        "хороший", "хорошо", "хор",
        "новый", "новость", "нова",
        "слово", "словарь",
        "быстро", "быстрый",
        "программа", "программист", "программирование",
        "работа", "работать",
        "компьютер", "компания",
        "сегодня", "завтра", "вчера",
        "большой", "маленький",
        "делать", "сделать",
        "можно", "нужно",
        "человек", "люди",
        "время", "место",
        "дом", "домой",
    ]

    seg = SaccadicSegmenter.from_vocabulary(vocab)

    test_inputs = [
        "купитьприбор",
        "хорошийпрограммист",
        "быстраяработакомпьютера",
        "новыйбольшойдомвремя",
        "программированиесловарь",
    ] * 100

    total_chars = sum(len(t) for t in test_inputs)

    # Warm up
    for t in test_inputs[:5]:
        seg.segment(t)

    # Benchmark
    t0 = time.perf_counter()
    for t in test_inputs:
        seg.segment(t)
    elapsed = time.perf_counter() - t0

    print(f"Vocabulary: {seg.vocab_size} words")
    print(f"Inputs: {len(test_inputs)} strings, {total_chars} total chars")
    print(f"Time: {elapsed:.3f}s")
    print(f"Throughput: {total_chars / elapsed:.0f} chars/s")


def file_benchmark(vocab_file: str, text_file: str) -> None:
    """Benchmark with user-provided vocabulary and text."""
    with open(vocab_file, encoding="utf-8") as f:
        vocab = [line.strip() for line in f if line.strip()]

    with open(text_file, encoding="utf-8") as f:
        text = f.read()

    print(f"Loading vocabulary ({len(vocab)} words)...")
    seg = SaccadicSegmenter.from_vocabulary(vocab)
    print(f"Vocabulary loaded. Index: {seg.vocab_size} words")

    # Split text into paragraphs
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    total_chars = sum(len(p) for p in paragraphs)

    print(f"Text: {len(paragraphs)} paragraphs, {total_chars} chars")
    print("Benchmarking segment_text()...")

    t0 = time.perf_counter()
    for p in paragraphs:
        seg.segment_text(p)
    elapsed = time.perf_counter() - t0

    print(f"Time: {elapsed:.3f}s")
    print(f"Throughput: {total_chars / elapsed:.0f} chars/s")


def main() -> None:
    parser = argparse.ArgumentParser(description="SNS Benchmark")
    parser.add_argument("--vocab-file", help="Path to vocabulary file (one word per line)")
    parser.add_argument("--text-file", help="Path to text file")
    args = parser.parse_args()

    if args.vocab_file and args.text_file:
        file_benchmark(args.vocab_file, args.text_file)
    else:
        print("No files provided, running synthetic benchmark.\n")
        synthetic_benchmark()


if __name__ == "__main__":
    main()
