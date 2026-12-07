#!/usr/bin/env bash
set -Eeuo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

model_dir=build/models/smollm2-135m-28e66ca-fp32
tokenizer=build/models/smollm2-135m-28e66ca-hf/tokenizer.json
cublas_dir="$HOME/.venvs/edgellm-lite/lib/python3.14/site-packages/nvidia/cu13"
max_new=${MAX_NEW_TOKENS:-8}
warmups=${WARMUPS:-1}
repeats=${REPEATS:-3}
lengths=("$@")
if (( ${#lengths[@]} == 0 )); then
    lengths=(512 1024)
fi

die() {
    printf '错误：%s\n' "$1" >&2
    exit 1
}

[[ $max_new =~ ^[1-9][0-9]*$ && $repeats =~ ^[1-9][0-9]*$ && $warmups =~ ^(0|[1-9][0-9]*)$ ]] ||
    die "MAX_NEW_TOKENS 和 REPEATS 必须是正整数，WARMUPS 必须是非负整数。"
declare -A seen=()
for length in "${lengths[@]}"; do
    [[ $length =~ ^[1-9][0-9]*$ ]] || die "Prefill 长度必须是正整数，收到 $length。"
    [[ -z ${seen[$length]+yes} ]] || die "Prefill 长度重复：$length。"
    seen[$length]=1
done

command -v nvcc >/dev/null || die "找不到 nvcc。"
command -v python3 >/dev/null || die "找不到 python3。"
[[ -x /usr/bin/time ]] || die "找不到 /usr/bin/time。"
[[ -r $cublas_dir/include/cublas_v2.h && -r $cublas_dir/lib/libcublas.so.13 ]] ||
    die "找不到课程使用的 cuBLAS，路径为 $cublas_dir。"
[[ -r $model_dir/weights.bin && -r $tokenizer ]] || die "找不到 L1 的 FP32 权重或官方分词器。"

mkdir -p build/benchmarks
report_dir=$(mktemp -d "build/benchmarks/long-prefill-$(date +%Y%m%d-%H%M%S)-XXXXXX")
prompt_file="$report_dir/prompt-source.md"
cp -- student.md "$prompt_file"

sampler_pid=
stop_sampler() {
    if [[ -n $sampler_pid ]]; then
        kill "$sampler_pid" 2>/dev/null || true
        wait "$sampler_pid" 2>/dev/null || true
        sampler_pid=
    fi
}
finish() {
    local status=$?
    stop_sampler
    if (( status != 0 )); then
        printf '运行中断，已收集的数据保存在 %s/%s\n' "$PWD" "$report_dir" >&2
    fi
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

printf '本次输出目录：%s/%s\n' "$PWD" "$report_dir"
printf '正在以 Release 优化编译 CPU/GPU 共用基准程序。\n'
nvcc -std=c++17 -O3 -Xcompiler -O3 -DNDEBUG -arch=sm_86 \
    -I"$cublas_dir/include" -L"$cublas_dir/lib" \
    -Xlinker "-rpath=$cublas_dir/lib" -Xlinker "-rpath-link=$cublas_dir/lib" \
    long_prefill_benchmark.cu model_loader.cpp tokenizer.cpp \
    -l:libcublas.so.13 -l:libpcre2-8.so.0 -o build/long_prefill_benchmark \
    2>&1 | tee "$report_dir/build.log"

cpu_affinity=()
affinity_note="CPU 线程保持当前进程亲和性"
if command -v taskset >/dev/null && taskset -c 2 true >/dev/null 2>&1; then
    cpu_affinity=(taskset -c 2)
    affinity_note="CPU 进程固定到逻辑核 2，与 L1 设置一致"
fi

{
    uname -sr
    if command -v lscpu >/dev/null; then
        LC_ALL=C lscpu | sed -n '/^Model name:/p'
    fi
    nvcc --version
    if command -v nvidia-smi >/dev/null; then
        nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
    fi
} > "$report_dir/environment.txt"

start_sampler() {
    local prefix=$1
    if command -v nvidia-smi >/dev/null; then
        if nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits \
            > "$prefix.vram-baseline-mib" 2> "$prefix.vram.stderr"; then
            stdbuf -oL nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 \
                > "$prefix.vram-samples-mib" 2>> "$prefix.vram.stderr" &
            sampler_pid=$!
        fi
    fi
}

for backend in gpu cpu; do
    for length in "${lengths[@]}"; do
        launch_prefix=()
        prefix="$report_dir/$backend-$length"
        printf '\n运行 %s，Prefill %s token，预热 %s 次，实测 %s 次。\n' \
            "$backend" "$length" "$warmups" "$repeats"
        if [[ $backend == gpu ]]; then
            start_sampler "$prefix"
        else
            launch_prefix=("${cpu_affinity[@]}")
        fi
        /usr/bin/time -f '%M' -o "$prefix.peak-rss-kib" \
            "${launch_prefix[@]}" \
            ./build/long_prefill_benchmark "$backend" "$model_dir" "$tokenizer" "$prompt_file" \
            "$length" "$max_new" "$warmups" "$repeats" \
            2> >(tee "$prefix.stderr" >&2) | tee "$prefix.stdout.tsv" | \
            awk -F '\t' '$1 == "TIMING" {
                printf "  实测第 %s 次完成，Prefill %.1f ms，整次生成 %.1f ms。\n", $4, $7, $10
                fflush()
            }'
        stop_sampler
    done
done

python3 - "$report_dir" "$affinity_note" "$max_new" "$warmups" "$repeats" "${lengths[@]}" <<'PY'
import csv
import hashlib
import math
from pathlib import Path
import statistics
import sys

directory = Path(sys.argv[1])
affinity_note = sys.argv[2]
max_new, warmups, repeats, *lengths = map(int, sys.argv[3:])
columns = [
    "backend", "prompt_tokens", "trial", "new_tokens", "setup_ms", "prefill_ms",
    "ttft_ms", "decode_ms", "generation_ms", "stop", "new_ids",
]


def read_case(backend, length, writer):
    path = directory / f"{backend}-{length}.stdout.tsv"
    prompt = None
    trials = []
    with path.open(encoding="utf-8") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if len(row) == 2 and row[0] == "PROMPT" and prompt is None:
                prompt = tuple(map(int, row[1].split(",")))
            elif len(row) == 12 and row[0] == "TIMING":
                writer.writerow(row[1:])
                record = dict(zip(columns, row[1:]))
                if (record["backend"] != backend or int(record["prompt_tokens"]) != length
                        or int(record["trial"]) != len(trials) + 1):
                    raise ValueError(f"Unexpected benchmark case or trial in {path}")
                tokens = tuple(map(int, record["new_ids"].split(","))) if record["new_ids"] else ()
                count = int(record["new_tokens"])
                if len(tokens) != count:
                    raise ValueError(f"Output count does not match generated IDs in {path}")
                for name in columns[4:9]:
                    record[name] = float(record[name])
                    if not math.isfinite(record[name]) or record[name] < 0:
                        raise ValueError(f"Invalid timing for {name} in {path}")
                record["new_tokens"] = count
                record["new_ids"] = tokens
                trials.append(record)
            else:
                raise ValueError(f"Unexpected output in {path}: {row}")
    if prompt is None or len(prompt) != length or len(trials) != repeats:
        raise ValueError(f"Incomplete prompt or trial records in {path}")
    return prompt, trials


def samples(path):
    if not path.exists():
        return []
    return [int(line.strip()) for line in path.read_text().splitlines() if line.strip().isdigit()]


def median(trials, name):
    return statistics.median(row[name] for row in trials)


def range_text(trials, name):
    values = [row[name] for row in trials]
    return f"{statistics.median(values):.2f} [{min(values):.2f}, {max(values):.2f}]"


def number(value):
    return f"{value:.2f}" if value is not None else "N/A"


def secondary(trials, length):
    step_ms = []
    input_rate = []
    output_rate = []
    for row in trials:
        steps = row["new_tokens"] - 1
        if steps > 0 and row["decode_ms"] > 0:
            step_ms.append(row["decode_ms"] / steps)
        if row["prefill_ms"] > 0:
            input_rate.append(1000 * length / row["prefill_ms"])
        if row["generation_ms"] > 0:
            output_rate.append(1000 * row["new_tokens"] / row["generation_ms"])
    return [statistics.median(values) if values else None for values in (step_ms, input_rate, output_rate)]


def outcomes(trials):
    return {(row["new_ids"], row["stop"]) for row in trials}


cases = {}
with (directory / "results.tsv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(columns)
    for length in lengths:
        for backend in ("cpu", "gpu"):
            cases[backend, length] = read_case(backend, length, writer)

sha = hashlib.sha256((directory / "prompt-source.md").read_bytes()).hexdigest()
length_list = ", ".join(map(str, lengths))
report = [
    "# 长 Prefill CPU/GPU 基线报告", "",
    f"SmolLM2-135M FP32，batch=1，KV Cache，贪心生成。Prefill 长度 {length_list} token，"
    f"生成上限 {max_new}，每组预热 {warmups} 次、实测 {repeats} 次。",
    f"{affinity_note}。GPU 路径保留通常的 CPU 亲和性。",
    f"输入来源为本次的 student.md 快照，SHA-256 为 {sha}。每组的完整输入 ID 在原始 TSV 中。",
    "",
    "## 延迟与吞吐", "",
    "时间单位为毫秒。带方括号的列格式为中位数 [最小值, 最大值]。",
    "",
    "| Prefill token | 路径 | 实际新 token | 请求准备 | Prefill | TTFT | 后续 ms/token | 整次生成 | Prefill token/s | 输出 token/s |",
    "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
]
for length in lengths:
    for backend in ("cpu", "gpu"):
        _, trials = cases[backend, length]
        counts = "/".join(map(str, sorted({row["new_tokens"] for row in trials})))
        decode, prefill_rate, output_rate = secondary(trials, length)
        report.append(
            f"| {length} | {backend} | {counts} | {number(median(trials, 'setup_ms'))} | "
            f"{range_text(trials, 'prefill_ms')} | {range_text(trials, 'ttft_ms')} | {number(decode)} | "
            f"{range_text(trials, 'generation_ms')} | {number(prefill_rate)} | {number(output_rate)} |"
        )

report += [
    "",
    "请求准备从进入生成函数计到 Prefill 开始，GPU 包含本次权重上传与缓存准备。Prefill 包含本轮完整前向，"
    "TTFT 截止首个新 ID 就绪。后续耗时按实际生成数减 1 计算。磁盘加载与分词在计时区间之外。",
    "", "## 正确性与速度比", "",
    "| Prefill token | 输入/输出核对 | 生成 ID 与停止原因 | Prefill CPU/GPU | TTFT CPU/GPU | 整次生成 CPU/GPU |",
    "| ---: | --- | --- | ---: | ---: | ---: |",
]
for length in lengths:
    cpu_prompt, cpu = cases["cpu", length]
    gpu_prompt, gpu = cases["gpu", length]
    cpu_outputs, gpu_outputs = outcomes(cpu), outcomes(gpu)
    matched = cpu_prompt == gpu_prompt and len(cpu_outputs) == 1 and cpu_outputs == gpu_outputs
    if matched:
        ids, stop = next(iter(cpu_outputs))
        info = f"\x60{list(ids)}\x60，\x60{stop}\x60"
        ratios = [median(cpu, name) / median(gpu, name) if median(gpu, name) > 0 else None
                  for name in ("prefill_ms", "ttft_ms", "generation_ms")]
        ratios = [f"{value:.2f}×" if value is not None else "N/A" for value in ratios]
    else:
        info = f"输入{'一致' if cpu_prompt == gpu_prompt else '有差异'}，核对各轮原始 TSV"
        ratios = ["—", "—", "—"]
    report.append(f"| {length} | {'一致' if matched else '有差异'} | {info} | {' | '.join(ratios)} |")

report += [
    "", "## 内存", "",
    "| Prefill token | CPU 进程峰值 RSS MiB | GPU 路径进程峰值主机 RSS MiB | GPU 测前整卡显存 MiB | GPU 观测到的整卡显存峰值 MiB |",
    "| ---: | ---: | ---: | ---: | ---: |",
]
for length in lengths:
    cpu_rss = samples(directory / f"cpu-{length}.peak-rss-kib")
    gpu_rss = samples(directory / f"gpu-{length}.peak-rss-kib")
    baseline = samples(directory / f"gpu-{length}.vram-baseline-mib")
    vram = samples(directory / f"gpu-{length}.vram-samples-mib")
    report.append(
        f"| {length} | {number(cpu_rss[0] / 1024 if cpu_rss else None)} "
        f"| {number(gpu_rss[0] / 1024 if gpu_rss else None)} | {baseline[0] if baseline else 'N/A'} "
        f"| {max(vram) if vram else 'N/A'} |"
    )

report += [
    "",
    "RSS 按整个进程测量。显存为 GPU 0 上约每 100 ms 采样的整卡占用，包含系统及其他进程，"
    "观测值可能漏掉更短的峰值。",
    "",
    "原始数据在 results.tsv 和各场景的 stdout.tsv，显存采样和环境信息也保存在同一目录。",
    "",
]
(directory / "report.md").write_text("\n".join(report), encoding="utf-8")
PY

printf '\n报告：%s/%s/report.md\n' "$PWD" "$report_dir"
cat "$report_dir/report.md"
