import argparse
from pathlib import Path
import subprocess

import torch
from transformers import AutoModelForCausalLM

from compare_model_forward import reference_trace


def main():
    parser = argparse.ArgumentParser(description="Check the real SmolLM2 layer-zero KV Cache.")
    parser.add_argument("executable", type=Path)
    parser.add_argument("bundle", type=Path, help="C++ FP32 export directory")
    parser.add_argument("source", type=Path, help="directory containing the original Safetensors")
    args = parser.parse_args()

    output = subprocess.check_output(
        [str(args.executable.resolve()), "--real-model", str(args.bundle)], text=True
    )
    name, rows, width, *values = output.split()
    if name != "layer.0":
        raise ValueError(f"Unexpected C++ tensor: {name}")
    cached = torch.tensor(list(map(float, values)), dtype=torch.float32).reshape(int(rows), int(width))

    torch.set_num_threads(1)
    model = AutoModelForCausalLM.from_pretrained(
        args.source, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    ids = [42, 314, 1592, 2718, 0]
    reference = reference_trace(model, ids)["layer.0"]
    torch.testing.assert_close(cached, reference, atol=1e-5, rtol=1e-5)
    max_error = (cached - reference).abs().max().item()
    print(f"ids={ids}, prefill=2, decode=3, layer_shape={list(cached.shape)}")
    print("C++ cached vs full layer: both residual outputs and K/V equal at every position")
    print(f"PyTorch CPU FP32 full layer: max_abs={max_error:.9g}")


if __name__ == "__main__":
    main()
