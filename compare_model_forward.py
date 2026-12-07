import argparse
from pathlib import Path
import subprocess

import torch
import transformers
from transformers import AutoModelForCausalLM


def read_trace(executable, bundle, ids):
    command = [str(executable), str(bundle), "--trace", *map(str, ids)]
    result = subprocess.check_output(command, text=True)
    tensors = {}
    argmax = None
    for line in result.splitlines():
        name, *fields = line.split()
        if name == "argmax":
            if argmax is not None or len(fields) != 1:
                raise ValueError("Unexpected argmax line")
            argmax = int(fields[0])
        else:
            if name in tensors:
                raise ValueError(f"Duplicate trace tensor: {name}")
            rows, cols = map(int, fields[:2])
            tensors[name] = torch.tensor(list(map(float, fields[2:])), dtype=torch.float32).reshape(rows, cols)
    if argmax is None:
        raise ValueError("Missing argmax line")
    return tensors, argmax


def reference_trace(model, ids):
    layers = []
    handles = [
        layer.register_forward_hook(lambda module, inputs, output: layers.append(output[0].detach()))
        for layer in model.model.layers
    ]
    try:
        input_ids = torch.tensor([ids], dtype=torch.long)
        positions = torch.arange(len(ids), dtype=torch.long).unsqueeze(0)
        with torch.inference_mode():
            result = model(input_ids=input_ids, position_ids=positions, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()

    reference = {f"layer.{i}": hidden for i, hidden in enumerate(layers)}
    reference["logits"] = result.logits[0].detach()
    return reference


def compare_trace(actual, reference, hidden_tolerance, logits_tolerance):
    if actual.keys() != reference.keys():
        raise ValueError("C++ and PyTorch produced different trace tensor names")
    first_mismatch = None
    for name, expected in reference.items():
        atol, rtol = logits_tolerance if name == "logits" else hidden_tolerance
        found = actual[name]
        if found.shape != expected.shape:
            raise ValueError(f"{name}: C++ {list(found.shape)} vs PyTorch {list(expected.shape)}")
        if not (torch.isfinite(found).all() and torch.isfinite(expected).all()):
            raise ValueError(f"{name}: non-finite value")
        error = (found - expected).abs().max().item()
        bad = ~torch.isclose(found, expected, atol=atol, rtol=rtol)
        mismatches = int(bad.sum())
        if mismatches and first_mismatch is None:
            row, column = bad.nonzero()[0].tolist()
            first_mismatch = (name, row, column, float(found[row, column]), float(expected[row, column]))
        print(f"{name} {list(expected.shape)}: max_abs={error:.9g}, outside_tolerance={mismatches}")
    print(f"first_mismatch={first_mismatch}")
    return first_mismatch is None


def main():
    parser = argparse.ArgumentParser(description="Compare fixed-token SmolLM2 FP32 forward passes.")
    parser.add_argument("executable", type=Path)
    parser.add_argument("bundle", type=Path, help="C++ FP32 export directory")
    parser.add_argument("source", type=Path, help="directory with the original Safetensors")
    parser.add_argument("--strict", action="store_true", help="use the operator tolerance of 1e-5 for diagnosis")
    args = parser.parse_args()
    strict_tolerance = (1e-5, 1e-5)
    hidden_tolerance = strict_tolerance if args.strict else (3e-4, 3e-5)
    logits_tolerance = strict_tolerance if args.strict else (1e-4, 1e-5)

    torch.set_num_threads(1)
    model = AutoModelForCausalLM.from_pretrained(
        args.source, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    if any(param.dtype != torch.float32 or param.device.type != "cpu" for param in model.parameters()):
        raise ValueError("Reference model must use CPU FP32 parameters")
    print(f"PyTorch {torch.__version__}, Transformers {transformers.__version__}, CPU FP32, 1 thread")
    print(f"atol/rtol: hidden={hidden_tolerance}, logits={logits_tolerance}")

    prefix = None
    reference_prefix = None
    passed = True
    for ids in ([42], [42, 314, 1592, 2718, 0]):
        print(f"token_ids={ids}")
        cpp, argmax = read_trace(args.executable.resolve(), args.bundle, ids)
        reference = reference_trace(model, ids)
        matched = compare_trace(cpp, reference, hidden_tolerance, logits_tolerance)
        expected_argmax = int(reference["logits"][-1].argmax())
        print(f"last_position_argmax: cpp={argmax}, pytorch={expected_argmax}")
        passed &= matched and argmax == expected_argmax
        if prefix is None:
            prefix = cpp
            reference_prefix = reference
        else:
            prefix_matched = all(torch.equal(first[0], cpp[name][0]) for name, first in prefix.items())
            print(f"C++ first position unchanged after appending tokens: {prefix_matched}")
            reference_prefix_errors = {
                name: (first[0] - reference[name][0]).abs().max().item()
                for name, first in reference_prefix.items()
            }
            block_error = max(value for name, value in reference_prefix_errors.items() if name.startswith("layer."))
            print(f"PyTorch first-position length effect: layers={block_error:.9g}, "
                  f"logits={reference_prefix_errors['logits']:.9g}")
            passed &= prefix_matched

    if not passed:
        raise SystemExit(1)
    print("Real-model FP32 forward comparison passed")


if __name__ == "__main__":
    main()
