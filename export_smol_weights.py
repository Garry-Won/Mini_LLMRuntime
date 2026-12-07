import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors import safe_open


REVISION = "28e66ca6931668447a3bac213f23d990ad3b0e2b"
SOURCE_SHA256 = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"
CONFIG_GIT_BLOB = "ccf3dac2f33905d152adbdf3886b5e38a4eb7579"
TIED_HEAD = "lm_head.weight"
EMBEDDING = "model.embed_tokens.weight"
FP32_LE = np.dtype("<f4")


def read_source(source):
    config_bytes = (source / "config.json").read_bytes()
    git_blob = f"blob {len(config_bytes)}\0".encode() + config_bytes
    if hashlib.sha1(git_blob).hexdigest() != CONFIG_GIT_BLOB:
        raise ValueError("config.json is not from the pinned SmolLM2-135M revision")

    checkpoint = source / "model.safetensors"
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("model.safetensors SHA-256 does not match the pinned revision")

    return config_bytes, json.loads(config_bytes), checkpoint


def expected_shapes(config):
    hidden = config["hidden_size"]
    ffn = config["intermediate_size"]
    query_heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    head_dim = hidden // query_heads
    kv_width = kv_heads * head_dim

    shapes = {EMBEDDING: (config["vocab_size"], hidden)}
    for layer in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}."
        shapes.update({
            prefix + "input_layernorm.weight": (hidden,),
            prefix + "self_attn.q_proj.weight": (query_heads * head_dim, hidden),
            prefix + "self_attn.k_proj.weight": (kv_width, hidden),
            prefix + "self_attn.v_proj.weight": (kv_width, hidden),
            prefix + "self_attn.o_proj.weight": (hidden, query_heads * head_dim),
            prefix + "post_attention_layernorm.weight": (hidden,),
            prefix + "mlp.gate_proj.weight": (ffn, hidden),
            prefix + "mlp.up_proj.weight": (ffn, hidden),
            prefix + "mlp.down_proj.weight": (hidden, ffn),
        })
    shapes["model.norm.weight"] = (hidden,)
    return shapes


def tensor_manifest(shapes):
    rows = [
        f"# mini_llm_fp32_v1\t{REVISION}\t{SOURCE_SHA256}",
        "name\tdtype\tshape\toffset_bytes\tsize_bytes",
    ]
    offset = 0
    for name, shape in shapes.items():
        dims = ",".join(str(dim) for dim in shape)
        size = math.prod(shape) * FP32_LE.itemsize
        rows.append(f"{name}\tf32le\t{dims}\t{offset}\t{size}")
        offset += size
    return "\n".join(rows) + "\n", offset


def check_keys(checkpoint, shapes, config):
    if not config["tie_word_embeddings"]:
        raise ValueError("This runtime requires tied input and output embedding weights")

    keys = set(checkpoint.keys())
    missing = shapes.keys() - keys
    extra = keys - shapes.keys() - {TIED_HEAD}
    if missing or extra:
        raise ValueError(f"Tensor names differ: missing={sorted(missing)}, extra={sorted(extra)}")
    if TIED_HEAD in keys:
        head = checkpoint.get_tensor(TIED_HEAD)
        embedding = checkpoint.get_tensor(EMBEDDING)
        if head.dtype != embedding.dtype or not torch.equal(head, embedding):
            raise ValueError("lm_head.weight differs from the tied token embedding")
        return "duplicate LM Head matches the embedding"
    return "LM Head reuses the embedding"


def as_fp32(checkpoint, name, shape):
    tensor = checkpoint.get_tensor(name)
    if tuple(tensor.shape) != shape or tensor.dtype != torch.bfloat16:
        raise ValueError(f"{name}: expected BF16 {shape}, got {tensor.dtype} {tuple(tensor.shape)}")
    # Safetensors uses [out, in] weight matrices, as does linear.hpp.
    return np.asarray(tensor.float().numpy(), dtype=FP32_LE, order="C")


def export(source, output):
    if output.exists():
        verify(source, output)
        print("Existing FP32 export reused")
        return

    config_bytes, config, path = read_source(source)
    shapes = expected_shapes(config)
    manifest, expected_bytes = tensor_manifest(shapes)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".smol-fp32-", dir=output.parent) as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir()
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            tied_status = check_keys(checkpoint, shapes, config)
            with (bundle / "weights.bin").open("wb") as payload:
                for name, shape in shapes.items():
                    as_fp32(checkpoint, name, shape).tofile(payload)
        if (bundle / "weights.bin").stat().st_size != expected_bytes:
            raise ValueError("Exported payload size differs from the manifest")
        (bundle / "tensors.tsv").write_text(manifest, encoding="utf-8", newline="\n")
        (bundle / "config.json").write_bytes(config_bytes)
        bundle.rename(output)

    print(f"Exported {len(shapes)} FP32 tensors, {expected_bytes} bytes; {tied_status}")


def verify(source, output):
    config_bytes, config, path = read_source(source)
    if (output / "config.json").read_bytes() != config_bytes:
        raise ValueError("Exported configuration differs from the pinned source")
    shapes = expected_shapes(config)
    manifest, expected_bytes = tensor_manifest(shapes)
    if (output / "tensors.tsv").read_bytes() != manifest.encode():
        raise ValueError("Exported manifest differs from the expected tensor layout")

    payload_path = output / "weights.bin"
    if payload_path.stat().st_size != expected_bytes:
        raise ValueError(f"weights.bin must contain exactly {expected_bytes} bytes")

    digest = hashlib.sha256()
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        tied_status = check_keys(checkpoint, shapes, config)
        with payload_path.open("rb") as payload:
            for name, shape in shapes.items():
                expected = as_fp32(checkpoint, name, shape)
                actual = np.fromfile(payload, dtype=FP32_LE, count=expected.size).reshape(shape)
                if not np.isfinite(actual).all():
                    raise ValueError(f"{name}: non-finite FP32 weight")
                if not np.array_equal(actual.view("<u4"), expected.view("<u4")):
                    raise ValueError(f"{name}: FP32 values differ from the source")
                digest.update(actual)

    print(f"Verified {len(shapes)} tensors, {expected_bytes // FP32_LE.itemsize} FP32 values; {tied_status}")
    print(f"weights.bin SHA-256: {digest.hexdigest()}")


def main():
    parser = argparse.ArgumentParser(description="Export or verify the pinned SmolLM2-135M FP32 bundle")
    parser.add_argument("action", choices=["export", "verify"])
    parser.add_argument("source", type=Path, help="folder containing the pinned Hugging Face files")
    parser.add_argument("output", type=Path, help="folder containing config.json, tensors.tsv and weights.bin")
    args = parser.parse_args()
    torch.set_num_threads(1)
    action = export if args.action == "export" else verify
    action(args.source, args.output)


if __name__ == "__main__":
    main()
