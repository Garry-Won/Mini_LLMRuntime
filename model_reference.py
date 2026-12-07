import argparse
import subprocess

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def read_fixture(executable):
    result = subprocess.run(
        [executable, "--dump-fixture"], check=True, capture_output=True, text=True
    )
    records = {}
    for line in result.stdout.splitlines():
        name, *fields = line.split()
        records[name] = fields

    q_heads, kv_heads, head_dim = map(int, records["config"][:3])
    epsilon, theta = map(float, records["config"][3:])
    ids = torch.tensor([int(value) for value in records["tokens"]], dtype=torch.long)

    tensors = {}
    for name, fields in records.items():
        if name in ("config", "tokens"):
            continue
        rank = int(fields[0])
        shape = tuple(map(int, fields[1 : 1 + rank]))
        data = [float(value) for value in fields[1 + rank :]]
        tensors[name] = torch.tensor(data, dtype=torch.float32).reshape(shape)
    return ids, tensors, (q_heads, kv_heads, head_dim, epsilon, theta)


def rotate_half_pairs(value, cosine, sine):
    first, second = value.double().chunk(2, dim=-1)
    return torch.cat((first * cosine - second * sine, second * cosine + first * sine), dim=-1).float()


def reference_layer(hidden, weights, prefix, config):
    q_heads, kv_heads, head_dim, epsilon, theta = config
    tokens, width = hidden.shape
    normalized = F.rms_norm(hidden, (width,), weights[prefix + "attention_norm"], eps=epsilon)
    query = F.linear(normalized, weights[prefix + "query"]).reshape(tokens, q_heads, head_dim)
    key = F.linear(normalized, weights[prefix + "key"]).reshape(tokens, kv_heads, head_dim)
    value = F.linear(normalized, weights[prefix + "value"]).reshape(tokens, kv_heads, head_dim)

    positions = torch.arange(tokens, dtype=torch.float64)
    frequencies = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    angles = (positions[:, None] * frequencies[None, :])[:, None, :]
    cosine, sine = angles.cos(), angles.sin()
    query = rotate_half_pairs(query, cosine, sine)
    key = rotate_half_pairs(key, cosine, sine)
    with sdpa_kernel(SDPBackend.MATH):
        attended = F.scaled_dot_product_attention(
            query.transpose(0, 1).unsqueeze(0),
            key.transpose(0, 1).unsqueeze(0),
            value.transpose(0, 1).unsqueeze(0),
            is_causal=True,
            enable_gqa=True,
        )
    joined = attended[0].transpose(0, 1).reshape(tokens, q_heads * head_dim)
    after_attention = hidden + F.linear(joined, weights[prefix + "attention_out"])
    normalized = F.rms_norm(after_attention, (width,), weights[prefix + "ffn_norm"], eps=epsilon)
    gate = F.linear(normalized, weights[prefix + "gate"])
    up = F.linear(normalized, weights[prefix + "up"])
    return after_attention + F.linear(F.silu(gate) * up, weights[prefix + "down"])


def compare(name, actual, expected):
    if not (torch.isfinite(actual).all() and torch.isfinite(expected).all()):
        raise ValueError(f"{name}: non-finite value")
    torch.testing.assert_close(
        actual, expected, atol=1e-5, rtol=1e-5, msg=lambda message: f"{name}: {message}"
    )
    error = (actual - expected).abs().max().item()
    print(f"{name} {list(expected.shape)}: max_abs_error={error:.9g}")


def main():
    parser = argparse.ArgumentParser(description="Compare the C++ two-layer fixture with PyTorch CPU.")
    parser.add_argument("executable", help="path to the CMake-built model_test executable")
    args = parser.parse_args()
    torch.set_num_threads(1)

    ids, weights, config = read_fixture(args.executable)
    print(f"PyTorch {torch.__version__}, CPU FP32, 1 thread")
    print(f"token_ids={ids.tolist()}")
    table = weights["embedding"]
    hidden = F.embedding(ids, table)
    for index in range(2):
        prefix = f"layer{index}."
        hidden = reference_layer(hidden, weights, prefix, config)
        compare(prefix + "output", weights[prefix + "output"], hidden)

    hidden = F.rms_norm(hidden, (table.shape[1],), weights["final_norm"], eps=config[3])
    logits = F.linear(hidden, table)
    compare("logits", weights["logits"], logits)
    print("two-layer PyTorch reference ok")


if __name__ == "__main__":
    main()
