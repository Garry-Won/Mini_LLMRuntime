"""Compare the C++ codec with tokenizer.json using Hugging Face Tokenizers."""

import argparse
import json
from pathlib import Path
import random
import subprocess

from tokenizers import Tokenizer


def compare(executable, tokenizer_path):
    reference = Tokenizer.from_file(str(tokenizer_path))
    data = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    special = [token["content"] for token in data["added_tokens"]]
    special_ids = [token["id"] for token in data["added_tokens"]]
    rng = random.Random(2026)
    samples = [
        "", "Once upon a time", "The capital of France is", "Hi 123!", "x  123",
        "2026-12-01", "²Ⅻ① ١٢３", "  a  b  ", "a  \tb", "a\r\nb",
        "\r \n\t", "a\u00a0b\u0085c\u2028d\u3000e", "A\0B", "A\x04B",
        "don't I'm we’re I'll", " hello!? 👩🏽\u200d💻", "中文，日本語 한글 العربية",
        "é e\u0301", "𐍈𐍉 𐄇", "goodbye<|endoftext|>hello",
        "".join(special), "AAAAAAA 55555 aaaa",
    ]
    samples.extend(sample for token in special for sample in (token, f"  a{token} 12"))
    fragments = ["a", "Z", " ", "  ", "\t", "\n", ".", "'", "s", "ing", "10", "\0",
                 "Ⅻ", "１", "٣", "中", "漢", "😃", "\u0301", "\u200d", "\u00a0", *special]
    samples.extend("".join(rng.choices(fragments, k=rng.randrange(1, 30))) for _ in range(200))
    encoded = reference.encode_batch(samples, add_special_tokens=False)
    dialogs = [(f"E {text.encode('utf-8').hex()}", tuple(tokens.ids), repr(text))
               for text, tokens in zip(samples, encoded)]

    def add_decode(ids, skip_special_tokens=False):
        args = " ".join(map(str, ids))
        expected = reference.decode(ids, skip_special_tokens=skip_special_tokens)
        dialogs.append((f"D {int(skip_special_tokens)} {args}", expected, f"IDs {ids}, skip={skip_special_tokens}"))

    vocab_size = reference.get_vocab_size()
    for id_ in range(vocab_size):
        add_decode([id_])
    for id_ in special_ids:
        add_decode([id_], True)
    for tokens in encoded:
        add_decode(tokens.ids)
        add_decode(tokens.ids, True)
    for _ in range(200):
        ids = rng.choices(range(vocab_size), k=rng.randrange(1, 15))
        ids.insert(rng.randrange(len(ids) + 1), rng.choice(special_ids))
        add_decode(ids)
        add_decode(ids, True)

    result = subprocess.run([str(executable), str(tokenizer_path)], input="\n".join(row[0] for row in dialogs) + "\n",
                            text=True, encoding="ascii", capture_output=True)
    if result.returncode:
        raise RuntimeError(f"Tokenizer probe failed: {result.stderr.strip()}")
    rows = result.stdout.splitlines()
    if len(rows) != len(dialogs):
        raise AssertionError(f"Expected {len(dialogs)} response lines, got {len(rows)}")
    for line, (command, expected, label) in zip(rows, dialogs):
        actual = tuple(map(int, line.split())) if command.startswith("E") else bytes.fromhex(line).decode("utf-8")
        if actual != expected:
            raise AssertionError(f"{label}: C++ {actual!r}, HF {expected!r}")
    print(f"Encode ID match: {len(samples)}/{len(samples)}")
    print(f"Single-ID decode match: {vocab_size}/{vocab_size} (all vocabulary IDs)")
    print(f"Other decode match: {len(dialogs) - vocab_size - len(samples)} "
          "(special skipping, text fixtures and mixed ID sequences)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("tokenizer_json", type=Path)
    args = parser.parse_args()
    compare(args.probe.resolve(), args.tokenizer_json.resolve())
