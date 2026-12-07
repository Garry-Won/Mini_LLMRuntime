import argparse
import csv
import math
import mmap
from pathlib import Path
import struct
import subprocess


def main():
    parser = argparse.ArgumentParser(description="Compare loaded C++ weights with the FP32 bundle.")
    parser.add_argument("executable", type=Path)
    parser.add_argument("model_directory", type=Path)
    args = parser.parse_args()

    output = subprocess.check_output(
        [str(args.executable.resolve()), "--sample", str(args.model_directory)], text=True
    )
    samples = {}
    for line in output.splitlines():
        name, count, *bits = line.split("\t")
        if name in samples:
            raise ValueError(f"Duplicate sample row: {name}")
        samples[name] = int(count), [int(value) for value in bits]

    with (args.model_directory / "tensors.tsv").open() as manifest:
        next(manifest)
        entries = list(csv.DictReader(manifest, delimiter="\t"))
    with (args.model_directory / "weights.bin").open("rb") as binary:
        with mmap.mmap(binary.fileno(), 0, access=mmap.ACCESS_READ) as weights:
            for entry in entries:
                name = entry["name"]
                count = math.prod(map(int, entry["shape"].split(",")))
                offset = int(entry["offset_bytes"])
                expected = [
                    struct.unpack_from("<I", weights, offset + 4 * index)[0]
                    for index in (0, count // 2, count - 1)
                ]
                if samples.pop(name, None) != (count, expected):
                    raise ValueError(f"Loaded FP32 values differ for {name}")
    if samples:
        raise ValueError(f"Unexpected sample rows: {sorted(samples)}")
    print(f"Verified {len(entries)} loaded tensors and {3 * len(entries)} FP32 samples bit for bit")


if __name__ == "__main__":
    main()
