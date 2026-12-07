# Mini_LLMRuntime

用 C++17 和 CUDA 实现 SmolLM2-135M 的 FP32 推理，覆盖官方分词器、Transformer 前向、Prefill、30 层 KV Cache 和逐 token 贪心生成。

## 已验证内容

- CPU 与 GPU 均可运行真实模型的文本续写。
- 单层、两层和真实模型通过 C++ CPU 或 PyTorch 数值对照。
- 512 和 1024 token 长提示基线已完成。同档 CPU/GPU 的生成 ID 和停止原因一致。
- 下一项实验是 GPU Decode 的单变量优化前后对照。

## CPU 构建与测试

需要 CMake 3.20+、支持 C++17 的编译器和系统 PCRE2 8-bit 库。

~~~bash
cmake -S . -B build/debug -DCMAKE_BUILD_TYPE=Debug
cmake --build build/debug -j 4
ctest --test-dir build/debug --output-on-failure --no-tests=error
~~~

## 真实模型与 GPU

上游模型为 [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)，
实验使用 revision `28e66ca6931668447a3bac213f23d990ad3b0e2b`。
下载该版本的配置、权重和分词器后，用
`python export_smol_weights.py export <source> <output>` 在本地生成 FP32 权重包。

CUDA 路径需要 nvcc 和 cuBLAS。现有 WSL 基准脚本中的 cuBLAS 路径和 `sm_86` 对应本次实验环境。
真实模型入口与复跑步骤见 [学生手册](student.md)。

## 结果

- [项目总结](docs/project-summary.md)
- [长 Prefill 实验报告](docs/benchmarks/long-prefill/report.md)
- [逐轮实验数据](docs/benchmarks/long-prefill/results.tsv)