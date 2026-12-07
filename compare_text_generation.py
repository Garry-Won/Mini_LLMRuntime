"""Check C++ text continuation against the original tokenizer and weights."""

import argparse
from pathlib import Path
import subprocess

import torch
from tokenizers import Tokenizer, __version__ as tokenizers_version
from transformers import AutoModelForCausalLM, __version__ as transformers_version


def cpp_generate(executable, bundle, tokenizer_path, steps, text):
    command = [str(executable), str(bundle), "--generate-text", str(tokenizer_path), str(steps), text]
    output = subprocess.check_output(command).decode("utf-8")
    header, separator, continuation = output.partition("\nContinuation:\n")
    labels = ("Prompt token IDs: ", "Generated token IDs: ", "Stop reason: ")
    rows = header.splitlines()
    if not separator or len(rows) != len(labels) or not all(row.startswith(label) for row, label in zip(rows, labels)):
        raise ValueError(f"Unexpected C++ generation output: {output!r}")
    prompt, generated, stop = (row[len(label):] for row, label in zip(rows, labels))
    return list(map(int, prompt.split())), list(map(int, generated.split())), stop, continuation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("bundle", type=Path, help="C++ FP32 export directory")
    parser.add_argument("source", type=Path, help="directory containing tokenizer.json and the original weights")
    args = parser.parse_args()

    torch.set_num_threads(1)
    tokenizer_path = args.source / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    model = AutoModelForCausalLM.from_pretrained(
        args.source, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    eos = model.config.eos_token_id
    print(f"Tokenizers {tokenizers_version}, Transformers {transformers_version}, PyTorch {torch.__version__}, "
          "CPU FP32, use_cache=False", flush=True)

    for text, steps in (("Once upon a time", 5), ("The capital of France is", 6),
                        ("你好，世界！", 4)):
        prompt = tokenizer.encode(text, add_special_tokens=False).ids
        inputs = torch.tensor([prompt], dtype=torch.long)
        with torch.inference_mode():
            sequence = model.generate(
                input_ids=inputs, attention_mask=torch.ones_like(inputs),
                max_new_tokens=steps, do_sample=False, use_cache=False,
                eos_token_id=eos, pad_token_id=eos,
            )
        generated = sequence[0, len(prompt):].tolist()
        stop = "eos" if generated[-1] == eos else "max_new_tokens"
        expected = prompt, generated, stop, tokenizer.decode(generated, skip_special_tokens=True)
        actual = cpp_generate(args.executable.resolve(), args.bundle, tokenizer_path, steps, text)
        for label, cpp, reference in zip(("prompt IDs", "generated IDs", "stop", "continuation"), actual, expected):
            if cpp != reference:
                raise AssertionError(f"{text!r} {label}: C++ {cpp!r}, Hugging Face/PyTorch {reference!r}")
        print(f"{text!r}: prompt={prompt}, new={generated}, stop={stop}, continuation={actual[3]!r}", flush=True)

    print("All 3 real-model text continuations match")


if __name__ == "__main__":
    main()
