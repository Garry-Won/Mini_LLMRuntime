import argparse
from itertools import zip_longest
from pathlib import Path
import subprocess

import torch
import transformers
from transformers import AutoModelForCausalLM


def cpp_generate(executable, bundle, prompt, steps, mode):
    command = [str(executable), str(bundle), mode, str(steps), *map(str, prompt)]
    output = subprocess.check_output(command, text=True).splitlines()
    if len(output) != 2 or not output[0].startswith("Generated token IDs:") or not output[1].startswith("Stop reason: "):
        raise ValueError(f"Unexpected C++ generation output: {output}")
    return [int(value) for value in output[0].split(":")[1].split()], output[1].split(": ", 1)[1]


def main():
    parser = argparse.ArgumentParser(description="Compare C++ greedy generation with Transformers on CPU.")
    parser.add_argument("executable", type=Path)
    parser.add_argument("bundle", type=Path, help="C++ FP32 export directory")
    parser.add_argument("source", type=Path, help="directory containing the original Safetensors")
    args = parser.parse_args()

    torch.set_num_threads(1)
    model = AutoModelForCausalLM.from_pretrained(
        args.source, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    eos = model.config.eos_token_id
    print(f"PyTorch {torch.__version__}, Transformers {transformers.__version__}, CPU FP32, use_cache=False")

    for prompt, steps in (([42], 4), ([42, 314, 1592, 2718, 0], 3)):
        if len(prompt) + steps > model.config.max_position_embeddings:
            raise ValueError("Real-model comparison prompt exceeds the context limit")
        inputs = torch.tensor([prompt], dtype=torch.long)
        with torch.inference_mode():
            sequence = model.generate(
                input_ids=inputs, attention_mask=torch.ones_like(inputs),
                max_new_tokens=steps, do_sample=False, use_cache=False,
                eos_token_id=eos, pad_token_id=eos,
            )
        expected = sequence[0, len(prompt):].tolist()
        expected_stop = "eos" if expected[-1] == eos else "max_new_tokens"
        for mode in ("--generate", "--generate-cached"):
            actual, stop = cpp_generate(args.executable.resolve(), args.bundle, prompt, steps, mode)
            for step, (cpp_id, reference_id) in enumerate(zip_longest(actual, expected), start=1):
                if cpp_id != reference_id:
                    raise ValueError(f"{mode} {prompt}, step {step}: C++ {cpp_id}, PyTorch {reference_id}")
            if stop != expected_stop:
                raise ValueError(f"{mode} {prompt}: C++ stop {stop}, expected {expected_stop}")
            print(f"{mode}: prompt={prompt}, generated={actual}, stop={stop}", flush=True)

    print("Real-model greedy generation comparison passed")


if __name__ == "__main__":
    main()
