# Mini_LLMRuntime · L2 第 6 步 · SmolLM2 GPU 文本续写

本课用固定的 SmolLM2-135M 和官方分词器。载入的是 L1 已经验证的 FP32 权重包。GPU 为本条请求上传一次模型权重，在多轮前向之间保留权重和各层的 K、V。

```text
提示文本 → 分词得到 token IDs → GPU Prefill → 用末行 logits 选首个新 ID
上一轮选出的 ID → GPU Decode → 在各层追加该位置的 K/V → 用新一行 logits 选下一 ID
```

以 `Once upon a time` 为例，4 个提示 token 在 Prefill 一起进入 GPU，占位置 0–3。Prefill 的最后一行 logits 选出 ID 28。下一轮才将 28 送入模型，占位置 4，所以缓存长度变成 5。生成到上限时，最后一个采样出的 ID 已经可以输出，只有继续生成才会把它送进下一轮前向。本例共输出 5 个新 ID，各层实际缓存长度依次为 `4 → 5 → 6 → 7 → 8`。

| 文件 | 本课职责 |
| --- | --- |
| [cached_model_cuda.cuh](cached_model_cuda.cuh) | 保留设备端权重与每层的 K/V，按当前批次大小申请工作区并在 30 层之间复用。一个批次成功后推进缓存位置 |
| [attention_cuda.cuh](attention_cuda.cuh) | 当前查询读取之前缓存的 K/V 和本批截至自身的 K/V。Decode 时当前查询只有一行 |
| [generation_cuda.cuh](generation_cuda.cuh) · [generation.hpp](generation.hpp) | GPU 和 CPU 复用同一个贪心选择、EOS、生成上限和上下文上限循环 |
| [main_cuda.cu](main_cuda.cu) | 用官方分词器走文本入口。核验模式逐轮比较 CPU、GPU 的末位置 logits，并回放检查 30 层缓存长度 |

一层里，K 和 V 的缓存容量形状各为 `[capacity,3,64]`，其中 `capacity` 是本次请求需要的最大已处理 token 数，3 是 KV 头数，64 是每头宽度。RoPE 用绝对位置计算角度，缓存存入旋转后的 K 和原始 V。Q 只参与当前前向，跨轮保留的是 K 和 V。

### 在 WSL 中复跑

```bash
cublas_dir="$HOME/.venvs/edgellm-lite/lib/python3.14/site-packages/nvidia/cu13"
bundle=build/models/smollm2-135m-28e66ca-fp32
source_dir=build/models/smollm2-135m-28e66ca-hf
cmake --build build/debug &&
nvcc -std=c++17 -O2 -arch=sm_86 -I"$cublas_dir/include" -L"$cublas_dir/lib" \
  -Xlinker "-rpath=$cublas_dir/lib" -Xlinker "-rpath-link=$cublas_dir/lib" \
  main_cuda.cu build/debug/libmodel_loader.a build/debug/libsmol_tokenizer.a \
  -l:libcublas.so.13 -l:libpcre2-8.so.0 -o build/mini_llm_runtime_cuda &&
./build/mini_llm_runtime_cuda "$bundle" --generate-text "$source_dir/tokenizer.json" 5 'Once upon a time'
```

把 `--generate-text` 换成 `--verify-text`，可复跑同一提示的 C++ CPU/GPU 对照和缓存长度检查。还可以用已有的 [compare_text_generation.py](compare_text_generation.py) 对照 Hugging Face 的分词、生成和解码。

```bash
~/.venvs/edgellm-gguf/bin/python -B compare_text_generation.py \
  build/mini_llm_runtime_cuda "$bundle" "$source_dir"
```

### CPU/GPU 实测

| 提示 | GPU 生成 ID，与 CPU 一致 | 各层缓存长度 | 续写 |
| --- | --- | --- | --- |
| `Once upon a time` | `[28,665,436,253,1838]` | `4 → 5 → 6 → 7 → 8` | `, there was a little` |
| `The capital of France is` | `[260,3575,282,260,1798,30]` | `5 → 6 → 7 → 8 → 9 → 10` | ` the capital of the country.` |

两组的停止原因均为 `max_new_tokens`。两次 Prefill 和九次 Decode 共比较 `540672` 个末位置 logits，容差为 `atol=1e-4, rtol=1e-5`。Prefill 的最大绝对误差为 `6.58e-5`，Decode 为 `8.30e-5`。每轮均检查了 30 层缓存长度。

与 Hugging Face Tokenizers 0.22.2、Transformers 4.57.6 和 PyTorch 2.11.0 CPU FP32 额外对照了表中两条英文和 `你好，世界！`。三组的提示 ID、生成 ID、停止原因和解码文本都一致。中文提示有 12 个 token，生成 ID 为 `[573,198,198,1585]`。

两层小模型回归覆盖了错误 token ID、容量超限、拒绝后的合法重试、EOS 和上下文上限。原有 GPU 单层、两层以及 PyTorch 数值对照通过，CPU CTest `16/16` 通过。

## 已完成 · L2 第 5 步 · GPU Transformer 前向

本课把 CPU 课的计算顺序搬到 GPU。以两层用例为例，`T=4` 是 token 数，`H=16` 是隐藏宽度，`V=7` 是词表大小。

```text
token IDs [T] → Embedding [T,H] → 第 1 层 [T,H] → 第 2 层 [T,H] → 最终 RMSNorm → LM Head [T,V]
每层 [T,H] → RMSNorm → Q/K/V → Q/K 应用 RoPE → 因果 GQA → 投影 + 残差 → RMSNorm → SwiGLU 投影 + 残差
```

| 文件 | 本课职责 |
| --- | --- |
| [model_cuda.cuh](model_cuda.cuh) | 串联两条残差和本层算子。两层之间交换显存缓冲区，同一份设备端词嵌入表既用来按 token ID 取行，也用作 LM Head |
| [attention_cuda.cuh](attention_cuda.cuh) | 原地旋转 Q、K，按查询头找到对应 KV 头，只对当前位置及之前的分数做稳定 Softmax，再聚合 V |
| [rms_norm_cuda.cuh](rms_norm_cuda.cuh) · [linear_cuda.cuh](linear_cuda.cuh) | 复用第二步的 RMSNorm 和第四步通过验收的 GEMV、GEMM 路径 |
| [model_cuda_test.cu](model_cuda_test.cu) · [model_reference.py](model_reference.py) | 对照手算、项目的 C++ CPU 前向和独立 PyTorch 前向 |

例如输入只有一个 token 时，它只看得见自己，Attention 的 Softmax 权重就是 1。手算用例从 `[1,2]` 开始，Attention 输出投影得到 `[4,0]`，做第一次残差相加得到 `[5,2]`，FFN 再计算并相加得到约 `[7.924234,0.537883]`。

两层用例中，各层权重在本层执行前上传，层间的隐藏状态直接在 GPU 传递。测试需要定位数值偏差时，额外把检查点拷回 CPU。普通前向在结束时读回 logits。本课使用小型合成权重和完整序列前向，Attention 分数缓冲区为每个 token 的每个查询头预留一行。

### 编译与实测

在 WSL 项目目录运行以下命令。

```bash
cublas_dir="$HOME/.venvs/edgellm-lite/lib/python3.14/site-packages/nvidia/cu13"
nvcc -std=c++17 -O2 -arch=sm_86 -I"$cublas_dir/include" -L"$cublas_dir/lib" \
  -Xlinker "-rpath=$cublas_dir/lib" -Xlinker "-rpath-link=$cublas_dir/lib" \
  model_cuda_test.cu -l:libcublas.so.13 -o build/model_cuda_test &&
./build/model_cuda_test &&
~/.venvs/edgellm-gguf/bin/python model_reference.py ./build/model_cuda_test
```

| 验收 | WSL GPU 结果 |
| --- | --- |
| 单 token 手算 | 两次残差误差分别为 `0` 和 `5.96e-8` |
| 单层分组注意力 | 从位置 17 开始，9 项张量逐项通过，最大绝对误差为 `4.77e-7` |
| 两层 C++ CPU 对照 | 两层输出通过，完整 `[4,7]` logits 最大绝对误差为 `7.90e-7` |
| 两层 PyTorch 2.11.0 CPU FP32 对照 | 两层输出通过，完整 `[4,7]` logits 最大绝对误差为 `8.49e-7` |
| 因果性 | 单独输入前两个 token，与追加两个 token 后的前两行 logits 逐元素一致 |

回归结果包括第二步 GPU RMSNorm 的两组用例和 L1 的 16 项 CTest，均通过。

## 已完成 · L2 第 4 步 · GPU Buffer 与 cuBLAS Linear

Linear 读入 `X[T,H]` 和权重 `W[O,H]`，计算 `Y = X × Wᵀ`，输出 `Y[T,O]`。`T` 是 token 数，`H` 是输入宽度，`O` 是输出宽度。单 token 把这一行当向量，用 GEMV（矩阵乘向量）。多个 token 用 GEMM（矩阵乘矩阵）。[CPU Linear](linear.hpp)

| 文件 | 本课职责 |
| --- | --- |
| [gpu_buffer.cuh](gpu_buffer.cuh) | 构造时用 `cudaMalloc` 申请显存，按容量检查拷贝，出作用域时用 `cudaFree` 释放 |
| [linear_cuda.cuh](linear_cuda.cuh) | 使用输入、权重和输出三个已分配缓冲区，调用 cuBLAS |
| [linear_cuda_test.cu](linear_cuda_test.cu) | 每组只上传一次权重，复用缓冲区跑单 token 和多 token，再把结果拷回和 CPU 逐元素对照 |

项目的连续数组按行存储。cuBLAS 按列读同一段字节，因此行主序的 `W[O,H]` 会被读成列主序的 `Wᵀ[H,O]`。例如测试的权重是 `[4,3]`，第一行 `[2,0,1]` 在 cuBLAS 视角变成第一列。输入向量 `[1,2,-1]` 和权重第一行做点积得到 `1`，完整输出是 `[1,3,7,-4]`。 [cuBLAS 数据布局](https://docs.nvidia.com/cuda/archive/13.1.0/cublas/index.html#data-layout)

`linear_cuda.cuh` 已提供多 token 路径。cuBLAS 将 `X[T,H]` 的字节读为 `Xᵀ[H,T]`，计算 `Yᵀ = W × Xᵀ`，结果可由项目直接按 `Y[T,O]` 读取。 [cuBLAS GEMM 参数](https://docs.nvidia.com/cuda/archive/13.1.0/cublas/index.html#cublas-t-gemm)

学生补全了 `tokens == 1` 分支的 `cublasSgemv` 调用。矩阵行数 `m`、列数 `n` 和相邻两列的地址间隔 `lda` 取自 cuBLAS 读到的 `Wᵀ`，再用 `CUBLAS_OP_T` 得到所需的 `W × x`。两个向量均连续，`incx = incy = 1`。`alpha = 1` 保留点积，`beta = 0` 让结果覆盖输出。 [cuBLAS GEMV 参数](https://docs.nvidia.com/cuda/archive/13.1.0/cublas/index.html#cublas-t-gemv)

在 WSL 项目目录复跑。编译和链接使用已有的 EdgeLLM-Lite 环境中的 cuBLAS 头文件与共享库。

```bash
cublas_dir="$HOME/.venvs/edgellm-lite/lib/python3.14/site-packages/nvidia/cu13"
nvcc -std=c++17 -O2 -arch=sm_86 -I"$cublas_dir/include" -L"$cublas_dir/lib" \
  -Xlinker "-rpath=$cublas_dir/lib" -Xlinker "-rpath-link=$cublas_dir/lib" \
  linear_cuda_test.cu -l:libcublas.so.13 -o build/linear_cuda_test &&
./build/linear_cuda_test
```

导师重新编译了学生的修改，WSL GPU 实跑四组均输出 `PASS`，对照项目的 C++ CPU Linear 如下。

| 测试 | 输入 → 输出 | 相对 C++ CPU 的最大绝对误差 |
| --- | --- | ---: |
| 非方阵 GEMV | `[1,3] → [1,4]` | 0 |
| 非方阵 GEMM | `[2,3] → [2,4]` | 0 |
| K 投影 GEMV | `[1,576] → [1,192]` | `3.81e-6` |
| K 投影 GEMM | `[4,576] → [4,192]` | `7.63e-6` |

K 投影用合成数据复核 SmolLM2-135M 的形状，输出宽度 `192 = 3 × 64`，即 KV 头数乘每头宽度。与 PyTorch 2.11.0 CPU FP32 逐项对照，共 972 个结果通过 `atol=rtol=1e-5` 的组合误差检查。

## 已完成 · L2 第 3 步 · CUDA 稳定 Softmax

Attention 对一个查询产生一行分数，每列对应一个可见的 key。Softmax 沿这一行把分数转换为和接近 1 的权重，之后用这些权重对对应的 Value 向量求加权和。 [CPU Attention](attention.hpp)

| 输入分数 | 减去最大值 | 取指数得到的权重分子 | 除以分子之和 |
| --- | --- | --- | --- |
| `[1000,1001,1002]` | `[-2,-1,0]` | 约 `[0.135335,0.367879,1]` | 约 `[0.090031,0.244728,0.665241]` |

直接求 `exp(1002)` 会让 FP32 溢出。同一行都减去最大值，等价于给分子和分母乘同一个系数，概率保持不变。减法后最大值为 0，最大的指数项是 1，指数和至少是 1。

[softmax_cuda.cuh](softmax_cuda.cuh) 提供单行计算，[softmax_cuda_test.cu](softmax_cuda_test.cu) 用一个线程处理一行并核对结果。阅读时顺着三遍循环，先找本行最大值，再存指数并累加，最后逐项除以和。

```bash
nvcc -std=c++17 -O2 -arch=sm_86 softmax_cuda_test.cu -o build/softmax_cuda_test &&
./build/softmax_cuda_test
```

| GPU 测试 | 行数 × 行宽 | 最大绝对误差，对照 C++ CPU | 最大行概率和偏差 |
| --- | --- | ---: | ---: |
| 单 key | `2 × 1` | 0 | 0 |
| 大分数与同一行整体平移 | `5 × 3` | `7.19e-8` | `7.45e-8` |
| 跨线程块的多行 | `35 × 257` | `2.34e-8` | `5.47e-7` |
| 长行 | `1 × 8192` | `9.08e-10` | `6.56e-7` |

四组均在 WSL GPU 通过。与 PyTorch 2.11.0 CPU FP32 的 `torch.softmax(dim=-1)` 对照，17204 个概率在 `atol=rtol=1e-5` 下全部匹配，最大绝对误差为 `5.96e-8`。

## 已完成 · L2 第 2 步 · CUDA RMSNorm

RMSNorm 位于 Attention 和前馈网络的输入端。输入 `x` 和输出 `y` 都是 `[T,H]`，`T` 是 token 数，`H` 是隐藏宽度。每个 token 对应一行，所有行共享长度为 `H` 的列权重 `g`。

```text
均方根分母[t] = sqrt(本行平方和 / H + epsilon)
y[t,h]       = x[t,h] / 均方根分母[t] * g[h]
```

取 `x=[1,2,2]`、`g=[2,1,0.5]`、`epsilon=1`。平方和是 9，均方根分母是 `sqrt(9/3+1)=2`，输出为 `[1,1,0.5]`。全零行的分母是 `sqrt(epsilon)`，输出仍为零。

学生手写了 `rms_norm_rows`。第五步将它提取到 [rms_norm_cuda.cuh](rms_norm_cuda.cuh)，单测入口仍在 [rms_norm_cuda.cu](rms_norm_cuda.cu)。用全局线程下标确定行号，跳过超出行数的线程。该行的起始偏移是 `row * H`。第一遍循环累加本行平方和，第二遍用同一个分母和各列自己的权重写回相同位置。

```bash
nvcc -std=c++17 -O2 -arch=sm_86 rms_norm_cuda.cu -o build/rms_norm_cuda &&
./build/rms_norm_cuda
```

学生实跑和导师复跑均通过。第一组 `[3,3]` 对照手算，含全零行，最大绝对误差为 `1.19209e-7`。第二组 `[3,576]` 使用 SmolLM2-135M 的隐藏宽度和 `epsilon=1e-5`，逐元素对照 [CPU RMSNorm](rms_norm.hpp)，最大绝对误差为 `2.38419e-7`。两组的绝对和相对容差均为 `1e-5`。宽度 576 的用例也通过了 PyTorch 2.11.0 CPU FP32 数值对照。

并行版可以让一个线程块处理一行。每个线程先求一部分列的平方和，块内把这些部分和加总，再让各线程用同一个分母写回各自负责的列。

## 已完成 · L2 第 1 步 · 向量加法与计时

学生在 WSL 的 RTX 3060 Laptop GPU 上对 1000 个 FP32 元素实跑。两种线程块大小均通过 CPU 逐元素对照，末尾 24 个保护元素保持完整。全局下标为 `blockIdx.x * blockDim.x + threadIdx.x`，其中 `blockDim.x` 用来计算相邻线程块的起始位置间隔。

| 线程数/块 | 块数 | CUDA Events 平均每次（µs） | 主机墙钟平均每次（µs） |
| --- | ---: | ---: | ---: |
| 256 | 4 | 17.171 | 174.920 |
| 128 | 8 | 20.098 | 188.175 |

两组均先预热 20 次，再用 CUDA Events 测同一队列内 1000 次 kernel 的区间，主机墙钟测 100 次包含输入拷贝、kernel 提交和结果拷回的往返。

```bash
nvcc -std=c++17 -O2 -arch=sm_86 vector_add_cuda.cu -o build/vector_add_cuda &&
./build/vector_add_cuda
```

## 已完成示例 · CPU 推理性能

本课用真实 SmolLM2-135M 测量单请求 CPU 续写。先用同一提示、相同的贪心选择和生成上限对照 KV Cache 和整段重算，再分别调整生成长度、提示长度。每组先核对提示 ID、新 ID、实际生成数量和停止原因，再解释耗时。

## 在哪里计时

`权重加载 → 分词器加载 → 文本转 ID → 请求初始化 → Prefill → 首个 ID → 后续 Decode → 生成返回 → ID 转文本`

| 指标 | 本课的计时边界 | 这个数字回答什么 |
| --- | --- | --- |
| `model_load_ms` | 从调用 `load_model` 到返回 | 从本地文件读入并构造权重需要多久。进程首次加载测一次，结果受文件系统缓存影响 |
| `tokenizer_load_ms` / `tokenize_ms` | 分别测配置加载和本条提示的文本转 ID | 文本进入模型前各有多少处理时间。每个进程各测一次 |
| `prefill_ms` | 第一轮完整提示前向，含最终 LM Head | 批量处理整段提示需要多久。输入吞吐是 `P / prefill 秒数`，其中 `P` 是提示 token 数 |
| `model_ttft_ms` | 从进入生成函数到选出首个新 ID | 模型内部的首 token 延迟（Time to First Token）。含请求初始校验、缓存分配、Prefill 和首轮贪心选择 |
| `decode_ms` | 首个 ID 就绪到最后一个 ID 就绪 | 后续生成共花多久，包含后续前向、选 ID 和循环开销。实际生成 `G` 个 ID 时，这段只有 `G − 1` 步 |
| `decode_ms_per_token` / `decode_tokens_per_second` | `decode 毫秒数 / (G − 1)` 与 `(G − 1) / decode 秒数` | 后续每个 ID 平均等多久和每秒生成多少个。前者是本请求的平均，单步延迟的分布需要逐步记录。只有一个新 ID 时显示 `N/A` |
| `generation_ms` / `generation_tokens_per_second` | 调用生成函数到返回，吞吐为 `G / generation 秒数` | 模型生成一条请求的整体耗时和每秒输出量，含 Prefill、Decode 和请求本地资源释放 |
| `text_decode_ms` | 全部新 ID 转回 UTF-8 | 把 token ID 还原为字符串的时间。这个 Decode 指字符串解码，表中的 Decode 阶段指模型逐 token 前向 |

例如提示 4 个 ID，实际生成 5 个 ID。第一轮把 4 个提示 ID 一起送进模型，用最后一行 logits 选择首个新 ID。后面再运行 4 轮，才能得到其余 4 个新 ID。用 `5 / decode 秒数` 会把 Prefill 产生的那个 ID 多算一次。提前生成 EOS 时，用实际返回的 ID 数计算，EOS 也占一次生成步。服务端若报告用户看见首个 token 的 TTFT，还要交代请求排队、分词、传输和输出的边界。本课记录首个 ID 在进程内就绪的时间，终端在生成完成后一次性打印文本。服务吞吐另需记录并发数、批大小和整个测量窗口内的输出 token 数。

### C++ 怎样插入计时

| 文件 | 职责 | 阅读时看什么 |
| --- | --- | --- |
| [generation.hpp](generation.hpp) | 在现有生成函数上加可选的 `GenerationTiming*` | `nullptr` 表示普通调用。基准程序传入对象地址，生成函数用同一套前向和贪心代码采集时间。它用 `steady_clock` 取两次时间点之差，时钟单调递增，适合计算间隔 |
| [cpu_benchmark.cpp](cpu_benchmark.cpp) | 加载一次权重和 tokenizer，预热并重复调用，打印每轮值与统计 | 权重对象在循环外，缓存对象在每次请求内。查输出 ID、排序算中位数、打印都在生成计时区间外。测试阶段不开 logits 跟踪，避免额外复制 |
| [CMakeLists.txt](CMakeLists.txt) | 把基准程序编为独立可执行文件 | 用 Release 构建测速度，用保留断言的 Debug 构建跑 CTest |

`时间点 − 时间点` 的结果是 `duration`，它带着时钟的单位。打印前用 `std::chrono::duration<double, std::milli>` 转为毫秒，再用 `count()` 取数值。这样不用猜测原始计数是纳秒还是微秒，也能保留小数部分。

成熟运行时也会单独报告提示处理和 token 生成测试。读它的表格时，先确认测试是否把分词、KV 初始化和采样纳入计时，再决定能否比较。 [llama-bench 的 pp、tg 和 pg](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/tools/llama-bench/README.md)

## 指令与实验设置

在 Ubuntu WSL 的项目根目录执行。使用 i7-10870H、GNU C++ 15.2.0、Release（本机构建为 `-O3 -DNDEBUG`）、FP32 权重与张量、单线程、batch size 1。当前 `linear` 用 `double` 做点积累加。两种模式限定在 WSL 的逻辑 CPU 2，使用同一份权重和 tokenizer。

```bash
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --target cpu_benchmark -j 4
cmake --build build/debug -j 4
ctest --test-dir build/debug --output-on-failure --no-tests=error

lscpu
taskset -pc $$
bundle=build/models/smollm2-135m-28e66ca-fp32
tokenizer=build/models/smollm2-135m-28e66ca-hf/tokenizer.json
short='Once upon a time'
long='In a little house near the forest, there lived a family. Once upon a time'
logdir=build/cpu-benchmark
mkdir -p "$logdir"
set -o pipefail

measure() {
    local label=$1 mode=$2 steps=$3 prompt=$4
    /usr/bin/time -f 'process_wall_s=%e user_s=%U sys_s=%S cpu=%P peak_rss_kib=%M' \
        taskset -c 2 ./build/release/cpu_benchmark "$bundle" "$tokenizer" \
        "$mode" "$steps" 1 5 "$prompt" 2>&1 | tee "$logdir/${label}_${mode}.log"
}

# 基线
measure short5 cached    5 "$short"
measure short5 recompute 5 "$short"
diff -u <(grep -E '^(prompt_ids|new_ids|stop=)' "$logdir/short5_cached.log") \
        <(grep -E '^(prompt_ids|new_ids|stop=)' "$logdir/short5_recompute.log")

# 生成长度、提示长度各改变一次
measure short9 recompute 9 "$short"
measure short9 cached    9 "$short"
measure long5  cached    5 "$long"
measure long5  recompute 5 "$long"
```

`-j 4` 只让编译并行。运行时的 `taskset -c 2` 约束进程可使用的逻辑 CPU，减少迁移带来的干扰。`1 5` 表示先预热一次，再测量五次。预热会让代码和数据页经过访问，并减少首次运行的影响。每次测量都重新启动一条生成请求，模型权重留在本进程。基准程序集中在该命令完成时打印结果。五次结果报告中位数和最小至最大范围，仍可能受到系统调度和 CPU 频率影响。以每个阶段的耗时中位数计算表中的速率。五个样本适合这一课观察变化。服务尾延迟如 p95（约 95% 的请求在这个时间内结束）需要更多请求和稳定的负载。

`/usr/bin/time` 观测整个进程。实际经过时间 `%e` 包括加载、预热和所有重复，`%U` 和 `%S` 分别是用户态、内核态 CPU 时间。`%P` 把 CPU 时间与实际经过时间相除。单线程接近 100% 大致表示占满一个逻辑 CPU。`%M` 是进程峰值 RSS（驻留内存集合大小），Linux 上以 KiB 记录，除以 1024 可换成 MiB。它覆盖了权重、分词器、KV Cache、临时张量等实际驻留页。 [GNU time 字段](https://man7.org/linux/man-pages/man1/time.1.html)

## CPU 实测结果

基线提示为 `Once upon a time`。两条路径都生成 `[28, 665, 436, 253, 1838]`，续写为 `, there was a little`，均达到生成上限。Debug CTest **16/16** 通过。

| 提示 / 生成 | 路径 | Prefill | 模型 TTFT | 后续 Decode | 整条模型生成 | 峰值 RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 / 5 | KV Cache | 1,014.94 ms | 1,015.10 ms | 260.06 ms/token，3.845 token/s | 2,055.53 ms | 531.15 MiB |
| 4 / 5 | 整段重算 | 1,019.81 ms | 1,019.93 ms | 1,647.13 ms/token，0.607 token/s | 7,635.44 ms | 531.53 MiB |
| 4 / 9 | KV Cache | 1,013.55 ms | 1,013.72 ms | 260.16 ms/token，3.844 token/s | 3,094.94 ms | 531.27 MiB |
| 4 / 9 | 整段重算 | 1,016.56 ms | 1,016.68 ms | 2,145.91 ms/token，0.466 token/s | 18,192.52 ms | 531.41 MiB |
| 17 / 5 | KV Cache | 4,290.32 ms | 4,290.52 ms | 260.50 ms/token，3.839 token/s | 5,332.54 ms | 531.25 MiB |
| 17 / 5 | 整段重算 | 4,275.79 ms | 4,275.92 ms | 4,896.51 ms/token，0.204 token/s | 23,849.23 ms | 538.75 MiB |

基线缓存版的 Decode 总计 `1,040.226 ms`，除以 4 得 `260.057 ms/token`。换成速率是 `4 / 1.040226 ≈ 3.845 token/s`。如果把 Prefill 一起算进去，整条模型生成的吞吐就是 `5 / 2.055527 ≈ 2.432 token/s`。同组总体耗时加速比是 `7635.440 / 2055.527 ≈ 3.71`。

固定 4 个提示 token，把生成上限从 5 改为 9，首 token 所需的 Prefill 仍约 1.02 秒。缓存版每个后续 token 约 260 ms，整段重算的平均值由 1,647 ms/token 升到 2,146 ms/token。每多生成一个 token，整段重算的下一轮输入就会更长。

固定生成 5 个 token，把提示从 4 个增加到 17 个，缓存版的模型 TTFT 从 1.02 秒增至 4.29 秒。这组短上下文里，缓存版的后续 Decode 变化较小。随上下文进一步增长，注意力读取的历史 K/V 也会增加。

三组的两条路径都在生成上限停止，提示 ID 和新 ID 精确一致。表中时间是五轮中位数，逐轮结果、最小值和最大值在 `build/cpu-benchmark/` 的日志中。另用生成上限 1 验证，首个 token 仍由 Prefill 产生，后续 Decode 的时长为 0，单 token 延迟和速率均显示 `N/A`。上表六个进程的模型加载单独测得约 5.37–5.74 秒，权重从 WSL 的 `/mnt/e` 读取，文件系统缓存由系统管理。

### 从模型结构解释时间和内存

| 生成路径 | 对每轮前向的贡献 | 总共处理的输入位置 |
| --- | --- | --- |
| KV Cache | Prefill 接收 `P` 个位置，后来每轮只接收 1 个位置。新查询依然要读历史 K/V | `P + G − 1` |
| 整段重算 | 第一轮接收 `P` 个位置，下一轮接收 `P + 1` 个，直到 `P + G − 1` 个。每轮重走投影、FFN 和 LM Head | `G × P + G × (G − 1) / 2` |

以 `P=4, G=5` 为例，缓存路径处理 8 个位置，重算是 `4 + 5 + 6 + 7 + 8 = 30`。这是前向处理位置数。真实耗时还受注意力前缀长度、缓存访问、内存分配和循环成本影响。这个实现的完整前向会算所有输入位置的 logits，实际贪心选择只读取最后一行。

每个已经处理的位置，在每层保存一个 K 与一个 V，各含 3 个 KV 头，每个头有 64 个 FP32 元素。30 层缓存每个位置的有效数据是 `30 × 2 × 3 × 64 × 4 = 46080` 字节，即 **45 KiB**。这里的 3 取自 KV 头数。4 个提示和 5 个生成步的缓存容量是 8 个位置，数据缓冲合计 **360 KiB**，而模型权重约 **513 MiB**。峰值 RSS 同时受工作区和分配器影响，短序列上差异很小也合理。 [K/V 内存布局](kv_cache.hpp) · [缓存初始化](generation.hpp) · [Linear](linear.hpp)

## 这套口径怎样带到 GPU

| 要回答的问题 | 手段与应保持的变量 |
| --- | --- |
| 从请求开始到首个 ID 就绪多久 | 继续用主机墙钟，明确 H2D/D2H 数据传输、分配、等待和采样是否算在内。GPU 工作异步提交，结束计时要确保所测工作已完成 |
| 一个 kernel 或一段 GPU 工作占多少设备时间 | 用同一 CUDA stream 上的 CUDA Events，结束 event 完成后再读时间。预热后重复，保持形状、数据类型和测试边界一致 |
| 时间堵在哪个阶段 | 先看端到端与分阶段时间，再用 profiler（性能剖析工具）。Linux `perf stat` 能查可用的周期、指令或缓存事件，本次 WSL 没有 `perf` 命令，CPU 结论只使用现有计时与数据流证据。GPU 再用 Nsight Systems 看 API、拷贝与 kernel 时间线，用 Nsight Compute 分析选定 kernel |
| 算得慢还是搬得慢 | 算术强度是每搬运一个字节执行多少浮点运算。单 token Decode 往往更容易暴露权重与 KV 的访存成本，批量处理提示能够复用权重。真实瓶颈需要结合计算吞吐和内存带宽的测量来判断 |

进入 GPU 模型生成时，复用本课的提示 ID、生成上限、batch size 1 和采样规则，分别报告模型 TTFT、后续每 token 时间和峰值内存。显存单独记录。比较 FP32 与混合精度时，明确各路径的权重类型与累加精度，并复核生成结果或 logits 误差。 [NVIDIA CUDA 计时](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#timing)

## 上一课 · 官方分词器与真实文本续写

输入一段 UTF-8 文本，C++ 用 SmolLM2 的官方配置把它编码成 token ID，再交给上一课的 30 层 KV Cache 生成循环。最后只解码新生成的 ID，得到可以接在提示词后面的文本。

### 做了什么

| 环节 | 过程 | 源码 |
| --- | --- | --- |
| 读取官方配置 | 从固定版本的 `tokenizer.json` 读取词表、48900 条合并规则、17 个特殊 token 以及预分词和解码配置 | [tokenizer.cpp](tokenizer.cpp) |
| 文本转 ID | 先识别特殊标记。普通文本通过 `Digits → ByteLevel` 预分词，再映射 UTF-8 字节。对每一段按规则原始排名反复合并相邻符号，从词表取 ID | [tokenizer.hpp](tokenizer.hpp) · [tokenizer.cpp](tokenizer.cpp) |
| ID 转文本 | 按 ID 查回原始字节，过滤选定的特殊 ID，拼接全部字节后再处理 UTF-8。一个中文字符的字节可能分散在几个 token 里 | [tokenizer.cpp](tokenizer.cpp) |
| 文本续写 | 新入口核对词表大小和 EOS（结束 token）ID，再用原有缓存式贪心生成循环选出新 ID。输出包含提示 ID、新 ID、停止原因和续写文本 | [main.cpp](main.cpp) · [generation.hpp](generation.hpp) |

例如输入 `"x  123"` 会编码成 `[104, 256, 33, 34, 35]`。`Digits` 先隔开三个数字，`ByteLevel` 再处理 `x` 和两个空格。词表用一个 ID 表示那两个空格。对解码则可以观察同一批 ID 合在一起时的文本，包括开头或中间的空格。 [官方 tokenizer.json](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/28e66ca6931668447a3bac213f23d990ad3b0e2b/tokenizer.json) · [Digits](https://github.com/huggingface/tokenizers/blob/v0.22.2/tokenizers/src/pre_tokenizers/digits.rs) · [ByteLevel](https://github.com/huggingface/tokenizers/blob/v0.22.2/tokenizers/src/pre_tokenizers/byte_level.rs)

C++ 接口用 `std::string_view` 查看输入和其中的一段，它不持有字符缓冲区。词表与合并规则由分词器持有，输出的 `vector` 和 `string` 持有各自的数据。正则句柄交给带释放函数的 `unique_ptr`，对象退出作用域时会释放，异常退出也一样。llama.cpp 的最小例子同样先用 `llama_tokenize` 得到提示 ID，模型采样后通过 `llama_token_to_piece` 得到输出字节。 [llama.cpp 最小生成示例](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/examples/simple/simple.cpp)

### 工具与复跑

在 Ubuntu WSL 的项目根目录执行。CMake 构建 C++17 代码。PicoJSON 读取配置，PCRE2 的 8 位运行库 `libpcre2-8.so.0` 提供 Unicode 正则，项目内附该库的上游公开头文件。Python 脚本使用现有环境中的 Hugging Face Tokenizers `0.22.2`、Transformers `4.57.6` 和 PyTorch `2.11.0+cpu` 作参考。

```bash
bundle=build/models/smollm2-135m-28e66ca-fp32
source_dir=build/models/smollm2-135m-28e66ca-hf
reference_python=~/.venvs/edgellm-gguf/bin/python

cmake --build build/debug
ctest --test-dir build/debug --output-on-failure --no-tests=error
"$reference_python" -B compare_tokenizer.py build/debug/tokenizer_probe "$source_dir/tokenizer.json"
"$reference_python" -B compare_text_generation.py build/debug/mini_llm_runtime "$bundle" "$source_dir"
./build/debug/mini_llm_runtime "$bundle" --generate-text "$source_dir/tokenizer.json" 5 'Once upon a time'
```

`tokenizer_probe` 单独调用 C++ 的编码和解码。分词对照脚本逐个比较整数 ID，并逐字节核对解码文本。续写对照脚本让 C++ 使用缓存，PyTorch 关闭缓存，双方使用同一版本的原始权重、FP32 和贪心选择。 [分词对照](compare_tokenizer.py) · [续写对照](compare_text_generation.py)

### 官方分词与文本续写的实测结果

| 对照 | 实测结果 |
| --- | --- |
| 文本 → 编码 ID | **256/256** 组逐 ID 一致，覆盖中英文、多种数字、空白、控制字符和特殊标记 |
| 单 ID → 文本 | **49152/49152** 个词表 ID 一致 |
| 其他解码 | **929/929** 组一致，包含保留或跳过特殊标记、多 token 和混合 ID 序列 |
| 真实模型续写 | **3/3** 组的提示 ID、新 ID、停止原因和续写文本均一致 |
| CTest | **16/16** 通过 |

| 提示词 | 两端一致的新 ID | 续写文本 |
| --- | --- | --- |
| `Once upon a time` | `[28, 665, 436, 253, 1838]` | `, there was a little` |
| `The capital of France is` | `[260, 3575, 282, 260, 1798, 30]` | ` the capital of the country.`，保留了开头空格 |
| `你好，世界！` | `[573, 198, 198, 1585]` | `”\n\n“`，中间两个换行 |

三组均达到生成步数上限。此前运行时已经能从固定 ID 生成，现在可以从原始提示词开始，到终端输出续写文本结束。当前实现面向固定版本 SmolLM2-135M 的分词配置。

## 上一课 · 30 层 KV Cache 与贪心生成

本课把单层缓存接入真实 SmolLM2-135M 的 30 层。每层从自己的隐藏状态计算 K/V，所以每层各有一份缓存。所有层的有效长度一起推进，记录已送入模型的 token 数。模型权重继续由已加载的模型持有，缓存随一次生成创建和释放。[模型缓存](model.hpp) · [生成循环](generation.hpp)

### 做了什么

| 阶段 | 送进模型的数据 | 缓存如何变化 |
| --- | --- | --- |
| Prefill | 完整提示，共 `P` 个 token | 每层写入位置 `0…P-1`，用最后一行 logits 选出第一个新 token |
| Decode | 上一步刚选出的一个 token | 在下一位置追加 K/V，用这一行 logits 选出下一个 token |
| 停止 | 生成循环按原有 EOS、步数或上下文规则结束 | 最后选出的 token 已在生成结果里。只有还有下一轮时，它才会送入模型并写入缓存 |

例如提示长度为 5、要生成 3 个 token 时，三轮实际前向分别处理位置 `0…4`、`5`、`6`，每层长度依次为 `5 → 6 → 7`。缓存按本次最多要送进模型的位置数预分配，即提示长度加可执行步数再减 1。如果后面的层或最终归一化报错，所有层会恢复到调用前的长度，下一次可以从同一个位置重试。

llama.cpp 的最小示例同样先把完整提示装入 batch，采样后将新 token 放入下一批，并把位置推进到 `n_pos`。 [提示批次](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/examples/simple/simple.cpp#L156-L161) · [生成循环](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/examples/simple/simple.cpp#L184-L215)

### 30 层 KV Cache 的复跑命令

在 Ubuntu WSL 2 的项目根目录运行。CMake 编译 C++17，CTest 覆盖同步长度、跨层失败回滚、EOS 和容量边界。真实权重测试逐轮比较 C++ 缓存与整段重算的最后一行 logits。PyTorch `2.11.0+cpu` 和 Transformers `4.57.6` 从原始 Safetensors 加载 FP32 权重，关闭 KV Cache，比较生成 ID 和停止原因。

```bash
bundle=build/models/smollm2-135m-28e66ca-fp32
source_dir=build/models/smollm2-135m-28e66ca-hf
cmake --build build/debug
ctest --test-dir build/debug --output-on-failure --no-tests=error
./build/debug/cached_model_test --real-model "$bundle"
./build/debug/mini_llm_runtime "$bundle" --generate-cached 4 42
~/.venvs/edgellm-gguf/bin/python -B compare_greedy.py ./build/debug/mini_llm_runtime "$bundle" "$source_dir"
```

`--generate-cached` 走缓存路径，`--generate` 继续作为整段重算入口。两者共用同一套贪心选择和停止逻辑。[C++ 对照测试](cached_model_test.cpp) · [PyTorch 对照脚本](compare_greedy.py)

### 30 层 KV Cache 的实测结果

| 固定提示 ID | 两条 C++ 路径与 PyTorch 一致的新 ID | 各轮累计送进模型的 token 数 |
| --- | --- | --- |
| `[42]` | `[198,198,504,808]` | 缓存 4 个，重算 10 个 |
| `[42,314,1592,2718,0]` | `[504,216,33]` | 缓存 7 个，重算 18 个 |

真实模型共比较了 7 轮，每轮最后一行有 49152 个 logits。缓存版与重算版的 **344064 个值逐元素精确相等**，各轮送入的位置、生成 ID 和停止原因也符合预期。上表统计的是各轮前向实际收到的 token 数。

Ubuntu WSL 的 CTest **16/16** 通过。小模型覆盖了 EOS、零步数、上下文填满以及后一层或最终归一化失败后的回滚重试。真实命令行在提示达到 8192 个 token 时返回 `context_limit`，8193 个 token 报错。至此，两条路径都可用于固定 token ID 生成，下一课接入模型官方 tokenizer。

## 已完成示例 · 单层 KV Cache

本课让一个 Transformer block 保存已经算过的 K/V。提示阶段（prefill）写入多行，逐 token 阶段（decode）每次写入一行。新查询读取已有 K/V，已有位置的 K/V 投影只需计算一次。

## 做了什么

| 环节 | 作用 |
| --- | --- |
| 缓存布局 | K 和 V 各用一块连续的 `std::vector<float>`，形状为 `[容量, KV 头数, 每头维度]`。`size()` 记录已写入的 token 数，读取范围由这个长度决定 |
| 追加位置 | 追加前的长度为 `L`，本批第 `i` 行的绝对位置为 `L+i`。写入的 K 已应用该位置的 RoPE，V 保持投影结果 |
| 因果 Attention | 本批第 `i` 个查询只读位置 `0…L+i`。GQA 中同组查询头读取同一个 KV 头，直接访问缓存里的连续数据 |
| 失败恢复 | 如果一层前向抛出异常，将逻辑长度恢复到调用前。历史位置仍可用，重试会覆盖未提交的槽位 |

例如 prefill 有两个 token，两行查询分别只看位置 `0` 和 `0…1`。第一次 decode 追加位置 `2`，此时唯一的查询能看 `0…2`。手算测试中令三个位置的分数相同，第一组的 V 依次为 `[2,4]`、`[6,8]`、`[10,12]`，则 decode 输出为 `[6,8]`。

传入 `KVCache&` 会更新调用者持有的缓存。Attention 使用缓存的只读指针访问数据，旧 K/V 继续留在已分配的缓冲区内。SmolLM2-135M 每个位置、每层的 FP32 K/V 数据占 `2 × 3 × 64 × 4 = 1536` 字节。[缓存实现](kv_cache.hpp) · [单层入口](transformer_block.hpp)

固定版本的 llama.cpp 也先对 K 应用 RoPE，再写入缓存，并在 Attention 中读取缓存里的 K/V。 [RoPE 调用](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/llama.cpp#L136-L159) · [写入与读取缓存](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-graph.cpp#L3518-L3532)

### 单层 KV Cache 的复跑命令

在 Ubuntu WSL 2 的项目根目录运行。CMake 编译 C++17，CTest 跑手算、形状和容量边界及回滚重试。PyTorch 与 Transformers 加载同一真实权重，为第 0 层提供整段 FP32 参考。

```bash
bundle=build/models/smollm2-135m-28e66ca-fp32
source_dir=build/models/smollm2-135m-28e66ca-hf
cmake --build build/debug
ctest --test-dir build/debug --output-on-failure --no-tests=error
~/.venvs/edgellm-gguf/bin/python -B compare_kv_layer.py ./build/debug/kv_cache_test "$bundle" "$source_dir"
```

### 单层 KV Cache 的实测结果

| 检查 | 结果 |
| --- | --- |
| 手算与边界 | CTest **15/15** 通过，覆盖 GQA 分组、空缓存、形状错误、容量耗尽和失败后的重试 |
| 真实第 0 层，C++ 缓存对比整段重算 | 输入 `[42,314,1592,2718,0]`，先 prefill 两个 token，再 decode 三次。每个已写入位置的 K/V、两次残差输出均逐元素精确相等 |
| 真实第 0 层，PyTorch 参考 | 缓存版的 `[5,576]` 层输出与 PyTorch 整段 FP32 前向满足 `atol=rtol=1e-5`，最大绝对误差为 `6.68e-6` |

使用 g++ 的 `-fsanitize=address,undefined` 单独运行缓存测试通过。启用 `-Werror` 的额外编译在已有配置加载器触发 `-Wdangling-reference`。GCC 指向用于查找的临时字符串，实际返回的引用指向仍在作用域内的配置对象。上一课的整模型无缓存生成也完成了回归，两组真实提示的生成 ID 与停止原因仍一致。

验证通过后，下一课可以让 30 层各自持有缓存，在同一个序列位置推进，再用本课的整段重算基线比较生成结果。[测试入口](kv_cache_test.cpp) · [真实模型对照](compare_kv_layer.py)

## 已完成示例 · 无缓存贪心生成

上一课得到了一次前向的 logits。这一课用它生成连续的 token ID。权重加载一次，每步把当前完整序列交给 `model_logits`，取最后一行的最高分 ID，追加到序列后继续。返回的结果只含新生成的 ID。这条重算路径将作为后续 KV Cache 的对照基线。

## 做了什么

| 环节 | 作用 |
| --- | --- |
| 选下一个 token | logits 的每一行对应一个输入位置。最后一行已经看到整个当前序列，其最大值的下标就是下一 token ID。同分时取较小的 ID |
| 更新序列 | 例如测试中的 `[2]` 先生成 `1`，下一次送进模型的是 `[2,1]`，随后生成 `0` |
| 判断停止 | 新生成的 EOS 会保留在结果中并结束。SmolLM2-135M 的 EOS 是配置里的 `0`，提示本身含 `0` 仍会开始生成。步数预算和上下文余量取较小值，二者同时到达时报告生成步数上限 |

上下文余量是 `max_position_embeddings - 提示长度`。如果剩下一个位置，最多追加一个 token。`GenerationResult` 把生成 ID 和停止原因放在一起，命令行可以分别打印。每轮的 logits 由局部临时对象持有，这一轮取完 ID 后释放。[生成实现](generation.hpp) · [命令行入口](main.cpp)

### 无缓存贪心生成的复跑命令

从 Ubuntu WSL 2 的项目根目录运行。CMake 构建 C++17 目标，CTest 用小模型检查 EOS、步数、上下文边界和同分行为。PyTorch `2.11.0+cpu` 和 Transformers `4.57.6` 在 CPU 上加载原始 Safetensors，以 FP32、`do_sample=False` 和 `use_cache=False` 生成，逐步比较 ID 与停止原因。

```bash
bundle=build/models/smollm2-135m-28e66ca-fp32
source_dir=build/models/smollm2-135m-28e66ca-hf
cmake --build build/debug
ctest --test-dir build/debug --output-on-failure --no-tests=error
./build/debug/mini_llm_runtime "$bundle" --generate 4 42
~/.venvs/edgellm-gguf/bin/python compare_greedy.py ./build/debug/mini_llm_runtime "$bundle" "$source_dir"
```

### 无缓存贪心生成的实测结果

| 固定提示 ID | C++ 与 PyTorch 一致的新 ID | 停止原因 |
| --- | --- | --- |
| `[42]` | `[198,198,504,808]` | 达到 4 步 |
| `[42,314,1592,2718,0]` | `[504,216,33]` | 达到 3 步 |

CTest **14/14** 通过。小模型验证了新生成 EOS 时提前停止、零步数、剩余一个位置和同分规则。真实配置的容量检查也通过，提示达到 8192 个 token 时返回 `context_limit`，8193 个 token 在生成前报错。第二个真实用例的提示以 `0` 结尾，仍生成了三个新 token。[C++ 边界测试](generation_test.cpp) · [真实模型对照](compare_greedy.py)

## 已完成示例 · 真实模型的固定 token 前向

本课把真实 SmolLM2-135M 的 30 层接进之前用小模型验证过的前向入口。固定输入 token ID，可以直接比较两边对同一批数值的计算。验证通过后，生成循环就有了可核对的单次前向。

## 做了什么

| 环节 | 作用 |
| --- | --- |
| C++ 命令行 | 从参数解析 token ID，加载 FP32 权重，调用原有的 `model_logits`。普通模式显示 logits 形状和最后一个位置分数最高的 token ID |
| C++ 追踪 | `--trace` 保存并输出每层第二次残差相加后的 `[T,576]` 张量，以及最后的 `[T,49152]` logits |
| PyTorch 参考 | Transformers 从本地原始 Safetensors 加载同一份权重并转为 CPU FP32。用 hook 在每层返回时取值，输入相同的 token ID 与位置，逐层比较，并核对最后一个位置的最高分 ID |

两个输入共享第一个 token `42`。追加后续四个 token 会用到非零 RoPE 位置和多位置 Attention，同时可以检查因果性。第一个位置在两次 C++ 计算中的各层输出应该逐元素相等。[C++ 入口](main.cpp) · [PyTorch 对照脚本](compare_model_forward.py)

### 固定 token 前向的复跑命令

在 Ubuntu WSL 2 的项目根目录运行。CMake 编译 C++17 程序，CTest 跑既有回归。参考使用已有 CPU 虚拟环境中的 PyTorch `2.11.0+cpu` 与 Transformers `4.57.6`，单线程、eager Attention（直接执行 Attention 计算），关闭 KV Cache。

```bash
bundle=build/models/smollm2-135m-28e66ca-fp32
source_dir=build/models/smollm2-135m-28e66ca-hf
cmake --build build/debug
ctest --test-dir build/debug --output-on-failure --no-tests=error
./build/debug/mini_llm_runtime "$bundle" 42 314 1592 2718 0
~/.venvs/edgellm-gguf/bin/python compare_model_forward.py ./build/debug/mini_llm_runtime "$bundle" "$source_dir"
```

### 怎样定位数值差异

原来的逐项 FP32 累加在基础算子容差 `atol=rtol=1e-5` 下，单 token 首次超差在第 10 层，多 token 在第 8 层。两组 logits 的最大绝对误差分别为 `2.70e-4` 和 `2.78e-4`。隔离实验把线性层的点积用 `double` 乘加，最后只舍入一次存回 FP32，显著缩小了两组误差。实现保留这一改动，并用 `1e8 + 1 - 1e8` 测试累加时保住小项。[线性层实现](linear.hpp) · [回归用例](linear_test.cpp)

参考端也做了自查。PyTorch 分别计算 1 和 5 个 token 时，首位置 logits 的最大绝对差为 `9.68e-5`。五 token 用例只改变参考端线性层的累加精度时，最后一层隐藏状态的最大绝对差达到 `1.46e-3`，说明这层对点积的舍入差异较敏感。

正式对照使用原生 FP32 PyTorch。隐藏状态的 `atol/rtol` 为 `3e-4 / 3e-5`，logits 为 `1e-4 / 1e-5`。每个元素都按 `|C++ - 参考| ≤ atol + rtol × |参考|` 判断。给脚本加上 `--strict` 可用基础算子的 `atol=rtol=1e-5` 复查首次超差的层、行和列。

### 固定 token 前向的实测结果

| 固定 token ID | 30 层隐藏状态最大绝对误差 | 全部 logits 最大绝对误差 | 最后位置最高分 ID |
| --- | ---: | ---: | ---: |
| `[42]` | `4.27e-4` | `4.29e-5` | `198` |
| `[42,314,1592,2718,0]` | `3.91e-3` | `7.43e-5` | `504` |

两组的全量逐元素对照均通过，最高分 ID 也和 PyTorch 一致。大幅度隐藏状态按相对项一起判断。严格模式下，采用双精度累加后的首次超差位置分别为 `layer.24` 的第 0 行、第 13 列和 `layer.11` 的第 4 行、第 232 列，索引从 0 开始。

追加 token 后，C++ 首位置的 30 层输出和全部 logits 逐元素精确相等。本课覆盖位置 0 至 4。CTest `13/13` 通过，命令行检查也验证了非法 ID、空追踪、词表越界和超出模型位置上限的报错。下一课把最后一行的最高分 ID 追加到输入，进入无缓存贪心生成。

## 已完成示例 · 用 C++ 加载真实权重

本课把上一课导出的三个文件装入现有的 `ModelWeights`。二进制文件里的字节通过这一步成为 C++ 算子可以使用的 `Tensor`，下一课可以直接拿这些真实张量做前向。

## 做了什么

| 文件 | 加载时的作用 |
| --- | --- |
| `config.json` | 读取词表大小、层数、隐藏宽度、Attention 头数和归一化配置，从而推导每层需要的张量形状 |
| `tensors.tsv` | 核对清单版本、名称、类型、形状和字节范围。每条记录必须紧接上一条，合起来必须恰好覆盖整个权重文件 |
| `weights.bin` | 按名称找到清单记录，用 `seekg` 定位到偏移，再读取该张量的 FP32 数据 |

例如词嵌入的形状由配置推导为 `[49152,576]`，清单指定从偏移 `0` 读取 `113246208` 字节。C++ 先读到 `std::vector<float>`，再将缓冲区移入 `Tensor`。容器负责释放内存。组装 `ModelWeights` 时只保留一份词嵌入，查表和 LM Head 使用同一个矩阵。[加载器源码](model_loader.cpp) · [权重结构](model.hpp)

### 加载的工具与复跑

在 Ubuntu WSL 2 项目根目录运行。CMake 和 g++ 构建加载器，PicoJSON 解析 `config.json`。该头文件固定到上游提交，构建时可以直接使用本地副本。CTest 运行无需真实模型的小样本测试。Python 用标准库的 `mmap` 和 `struct` 从磁盘抽样，对照 C++ 内存中的 FP32 位表示。 [PicoJSON 上游源码](https://github.com/kazuho/picojson/blob/111c9be5188f7350c2eac9ddaedd8cca3d7bf394/picojson.h)

```bash
model_dir=build/models/smollm2-135m-28e66ca-fp32
cmake -S . -B build/debug -DCMAKE_BUILD_TYPE=Debug
cmake --build build/debug
ctest --test-dir build/debug --output-on-failure --no-tests=error
./build/debug/mini_llm_runtime "$model_dir"
python3 verify_model_load.py ./build/debug/model_loader_test "$model_dir"
```

### 实测结果

| 检查 | 结果 |
| --- | --- |
| 真实模型加载 | 输出 `Loaded 30 layers, vocab=49152, hidden=576, max_positions=8192` |
| 权重抽查 | 从每个张量取首、中、末三个位置。272 个张量共 816 个 FP32 值与磁盘文件逐位一致 |
| C++ 回归 | CTest **13/13** 通过。小样本覆盖正常加载，以及文件截断、缺少最终 RMSNorm、词嵌入形状不符三种报错 |

形状错误用例把词嵌入的 `[3,2]` 改成 `[2,3]`。两者的元素数和文件长度相同，因此加载器还要核对每个维度。通过本课后，可以用固定 token ID 和真实权重验证每层计算及最终 logits。[C++ 测试](model_loader_test.cpp) · [Python 权重抽查](verify_model_load.py)

## 已完成示例 · 导出真实 SmolLM2-135M 权重

本课把 Hugging Face 的真实模型文件转换为后续 C++ 加载器可读的数据。输入固定为 `HuggingFaceTB/SmolLM2-135M` 的 revision `28e66ca6931668447a3bac213f23d990ad3b0e2b`。同时固定这版 tokenizer 的文件，供后续实现 C++ 分词器时对照。 [固定仓库版本](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/28e66ca6931668447a3bac213f23d990ad3b0e2b) · [模型配置](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/28e66ca6931668447a3bac213f23d990ad3b0e2b/config.json)

### 实现过程与约定

| 顺序 | 工具或代码 | 做了什么，以及为什么 |
| --- | --- | --- |
| 1 | Windows PowerShell、`curl.exe` | 先读取固定 revision 的文件清单。按该版本下载配置、Safetensors 和 tokenizer 文件，把原始文件集中放在 `build/models/smollm2-135m-28e66ca-hf` |
| 2 | `export_smol_weights.py` 的 `read_source`、`expected_shapes` | 先验证配置和源权重的哈希，再从配置推导 30 层每个张量的预期名称与形状。逐一检查源张量的实际名称、形状和 BF16 类型 |
| 3 | `tensor_manifest`、`export` | 将每个张量转换为小端 FP32，按行优先顺序写入连续的二进制文件。为每个张量记录从文件开头算起的字节偏移和长度。临时目录写完并检查大小后，再移动到正式目录 |
| 4 | `verify` | 重算清单与总字节数，按清单顺序回读二进制文件。将每个值的 32 位表示与源 BF16 转 FP32 后的位表示逐元素比较，并检查全部权重都是有限值 |

### 形状、字节和权重共享

C++ 的 `linear` 使用 `[输出宽度, 输入宽度]` 格式。源权重已经是这个顺序。以第 0 层为例，Q 为 `[576,576]`，K 和 V 各为 `[192,576]`，gate 和 up 各为 `[1536,576]`，down 为 `[576,1536]`。保留 Hugging Face 原始 Q/K 的行序，继续使用现有 RoPE 的前后半维配对。 [项目 Linear 实现](linear.hpp) · [项目 RoPE 实现](rope.hpp)

配置中的 `tie_word_embeddings=true` 对应当前 C++ 前向中同一个 `token_embedding` 对象的两次使用。导出的 `model.embed_tokens.weight` 只有一条记录，形状是 `[49152,576]`。它的 FP32 字节数是 `49152 × 576 × 4 = 113246208`，所以下一条记录的偏移就是 `113246208`。这个例子可以用来核对字节偏移和元素下标的关系。

| 导出文件 | 内容 |
| --- | --- |
| `config.json` | 官方配置的逐字节副本 |
| `tensors.tsv` | 首行为格式版本、源 revision 和源权重 SHA-256。其后是列名与数据行，每行记录张量名称、`f32le` 类型、逗号分隔的形状、字节偏移和字节数 |
| `weights.bin` | 按清单顺序排列的裸 FP32 数据。张量之间连续存放，形状和名称在清单里读取 |

下一课写 C++ 加载器时，可以用清单的 `offset_bytes` 定位到张量开头，再读取 `size_bytes`。矩阵第 `r` 行、第 `c` 列的字节位置是 `offset_bytes + 4 × (r × 列数 + c)`。这正对应现有 `Tensor` 的行优先索引。

### 导出的工具与复跑

下载在 Windows PowerShell 中进行。curl 下载固定版本的模型文件，Git 和 `Get-FileHash` 分别核对小文件的官方 blob ID 和权重的 SHA-256。整文件下载超时后，按 HTTP Range 续传，再合并并验证整文件。原始文件已保存在 `build/models/smollm2-135m-28e66ca-hf`。

导出和验收在 Ubuntu WSL 2 的 Bash 中进行。已有 CPU 环境的 Python 3.14.4 调用 Safetensors 0.8.0 读取张量，PyTorch 2.11.0+cpu 做 BF16 到 FP32 转换，NumPy 2.5.5 负责小端二进制读写。在项目根目录可复跑以下命令，源文件已在本地。

```bash
python_bin="$HOME/.venvs/edgellm-gguf/bin/python"
source_dir=build/models/smollm2-135m-28e66ca-hf
output_dir=build/models/smollm2-135m-28e66ca-fp32
"$python_bin" export_smol_weights.py export "$source_dir" "$output_dir"
"$python_bin" export_smol_weights.py verify "$source_dir" "$output_dir"
```

导出器已有目标目录时会校验并复用。小样本测试确认单比特损坏和截断能被发现。[源码入口](export_smol_weights.py)
### 验收结果

| 检查 | 实测结果 |
| --- | --- |
| 固定源文件 | `model.safetensors` 为 `269060552` 字节，整文件 SHA-256 与官方 `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1` 一致。配置和 5 个 tokenizer 文件的 Git blob ID 也全部一致 |
| 真实张量布局 | 272 个 BF16 张量的名称和形状与模型配置一致。源文件没有单独的 `lm_head.weight`，导出后的 Embedding 和 LM Head 共用 `model.embed_tokens.weight` |
| FP32 文件 | 输出 `538060032` 字节，数据文件 SHA-256 为 `9056f31801140a6c7063b7ae535a19adf6fc5c913be712f3ba5c170c9ae3a694` |
| 回读验证 | 重新读取全部 272 个张量、`134515008` 个 FP32 值，与源 BF16 扩展后的位表示逐项一致，并全部通过有限性检查 |
| C++ 回归 | `ctest` 的 12 项均通过。本课的真实权重验证在 Python 导出和回读路径完成 |

清单首条是 `model.embed_tokens.weight`，偏移 `0`、长度 `113246208`。末条是 `model.norm.weight`，偏移 `538057728`、长度 `2304`，两数相加正好是文件总长度。下一课用 C++ 读出这些张量，组装 `ModelWeights`。逐层前向与 logits 对照沿用已固定的原始文件。

## 已完成示例 · 两层模型的完整 logits

本课的输入是固定 token ID 和两层合成权重。验收时要得到两个 block 的完整输出，并逐项比较每个位置、每个词表项的 logits（词表分数）。这条前向入口以后可以直接接收从文件加载的权重。

```text
token IDs [T] → Embedding [T,H] → 第 1 层 [T,H] → 第 2 层 [T,H] → 最终 RMSNorm [T,H] → LM Head [T,V]
```

### 实现过程

| 顺序 | 文件 | 做了什么，以及为什么 |
| --- | --- | --- |
| 1 | `model.hpp` | 用 `ModelWeights` 保存一份词嵌入、按执行顺序排列的 block 权重、最终 RMSNorm 权重。调用 `embedding` 按 ID 取行，用 `std::iota` 生成与行一一对应的 RoPE 位置 `0…T-1` |
| 2 | `model.hpp` | 逐层调用 `transformer_block`。每次把该层的最终 `output` 交给下一层。最后对第二层结果做模型级 RMSNorm，再调用 `linear` 得到 `[T,V]` |
| 3 | `model_test.cpp`、`CMakeLists.txt` | 用两组不同的层权重做固定手算测试，并注册为 CTest 的 `model_forward`。同一个可执行文件的 `--dump-fixture` 模式另提供多 token 样例，输出 token ID、配置、权重、两层输出和 logits |
| 4 | `model_reference.py` | 从上一步的标准输出读取同一份配置和数据。用 PyTorch 独立完成 Embedding、RoPE、因果 GQA、两条残差、SwiGLU、最终归一化和 LM Head。检查两层输出和 logits 的形状、有限性及逐元素误差 |

Embedding 和 LM Head 共用 `weights.token_embedding`，形状为 `[V,H]`。Embedding 按 token ID 取一行。LM Head 将归一化后的每一行和词表矩阵的各行做点积，得到每个 token ID 的一个分数。固定版本的 llama.cpp 也把每层末尾的张量交给下一层，最后执行模型级归一化和 LM Head。 [llama.cpp 模型前向](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/llama.cpp#L204-L227) · [llama.cpp 共享权重入口](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/llama.cpp#L37-L45)

### C++ 怎样管理层间结果

`const ModelWeights&` 让函数借用整个模型的权重。循环里的 `const TransformerBlockWeights& layer` 也按引用取当前层。每次用新层的 `output` 移动赋值给 `hidden`，下一轮就继续读同一个变量。测试传入 `&layer_outputs` 时，函数会为验收保存每层输出的副本。省略该参数会使用默认值 `nullptr`，正常前向只保留当前隐藏状态和计算所需的临时张量。

### 跟着手算用例走一遍

词嵌入的三行依次是 `[1,0]`、`[0,1]`、`[1,2]`，输入 token ID 是 `2`，所以查到 `[1,2]`。本例使用 `eps=1.5`，两层 FFN 的 down 输出为零，便于只追踪层间数据。

| 节点 | 计算 | 结果 |
| --- | --- | --- |
| 第 1 层 | Attention RMSNorm 除以 `2`。唯一可见位置的 V 投影是 `[4,0]`，输出投影保留这个向量 | `[1,2] + [4,0] = [5,2]` |
| 第 2 层 | 用 `[5,2]` 重新计算 RMSNorm，分母为 `4`。本层的 V 权重给出 `[0,-4]`，输出投影保留这个向量 | `[5,2] + [0,-4] = [5,-2]` |
| 最终 RMSNorm | 分母仍为 `4`，再逐列乘最终权重 `[1,2]` | `[1.25,-1]` |
| 共享 LM Head | 将 `[1.25,-1]` 与词嵌入的三行分别做点积 | `[1.25,-1,-0.75]`，形状是 `[1,3]` |

### 实测命令与工具

在 Ubuntu WSL 2 的 Bash 中，从项目根目录按顺序运行。最后一条使用已有的 CPU PyTorch 虚拟环境，路径里的 `~` 是 WSL 用户的主目录。

```bash
cd '/mnt/e/SJTU_Professional Progress/AI_Infra_Learning/Project/Mini_LLMRuntime'
g++ --version
cmake --version
ctest --version
~/.venvs/edgellm-gguf/bin/python --version
cmake -S . -B build/debug -DCMAKE_BUILD_TYPE=Debug
cmake --build build/debug
./build/debug/model_test
ctest --test-dir build/debug --output-on-failure --no-tests=error
~/.venvs/edgellm-gguf/bin/python model_reference.py ./build/debug/model_test
```

实测环境为 Ubuntu WSL 2，g++ `15.2.0`，CMake 和 CTest `4.2.3`，CPU 虚拟环境中的 Python `3.14.4` 和 PyTorch `2.11.0+cpu`。构建目录使用 `Unix Makefiles`，由 CMake 调用系统的 GNU Make（`/usr/bin/gmake`）。数值对照使用该虚拟环境的 Python，PyTorch 单线程运行。

| 命令或工具 | 作用 | 看哪里确认结果 |
| --- | --- | --- |
| `cmake -S . -B build/debug -DCMAKE_BUILD_TYPE=Debug` | 从当前目录读取 `CMakeLists.txt`，生成或更新 Debug 构建目录 | 检查配置和生成已完成 |
| `cmake --build build/debug` | 让构建工具调用 g++ 编译和链接目标 | 检查生成了 `build/debug/model_test` |
| `./build/debug/model_test` | 执行固定手算用例，检查两层各自的输出、最终 logits 和越界 token ID | 输出 `two-layer model ok` |
| `ctest --test-dir build/debug --output-on-failure --no-tests=error` | 执行全量 C++ 回归。失败时显示输出，未发现测试时返回错误 | 检查通过数和失败数 |
| `python model_reference.py ./build/debug/model_test` | 脚本运行 `model_test --dump-fixture`。C++ 以文本发送名称、维数、形状和 FP32 值，Python 还原张量并独立计算 | 检查两层输出、logits 的形状和最大绝对误差，以及最后的通过提示 |

### 验收结果

固定手算用例输出 `two-layer model ok`，全量 CTest **12/12 通过**。手算测试还确认省略层输出采集参数时 logits 一致，以及越界 ID 会报错。

PyTorch 对照用固定的 `[3,1,3,0]` 和种子 `20261201` 生成的 C++ 权重。这里 `T=4,H=8,V=5,F=11`，两个查询头共享一个 KV 头，单头宽度为 `4`。两组 block 权重各自生成。RoPE 用双精度计算角度和旋转，再转回 FP32。所有输出形状一致、元素均为有限值，并逐元素满足 `atol=rtol=1e-5`。

| 比较节点 | 形状 | 最大绝对误差 |
| --- | --- | ---: |
| 第一层最终输出 | `[4,8]` | `4.47e-7` |
| 第二层最终输出 | `[4,8]` | `1.01e-6` |
| 全部 logits | `[4,5]` | `7.15e-7` |

参考脚本最后输出 `two-layer PyTorch reference ok`。本课验证合成权重的完整前向。下一课固定真实 SmolLM2-135M 权重来源并做 FP32 导出。

## 已完成示例 · 组装单个 Transformer block

这一课把已有算子接成一个完整的 block，输入和输出都是 `[T,H]`。关注两次残差相加前保存的是哪个张量，以及两组 RMSNorm 权重各用在哪里。

```text
x [T,H] → Attention RMSNorm → QKV / RoPE → 因果 GQA → 输出投影 → + x → y [T,H]
y [T,H] → FFN RMSNorm → SwiGLU → down 投影                      → + y → out [T,H]
```

| 相加节点 | 变换分支 | 加回的张量 |
| --- | --- | --- |
| `y`，Attention 之后 | 对 `x` 归一化后做 Attention，再投影回 `[T,H]` | 原始层输入 `x` |
| `out`，FFN 之后 | 对 `y` 归一化后做 SwiGLU，再经 down 投影 | 第一条残差的结果 `y` |

### 跟着测试算一次

沿用 Attention 课的单 token 输入 `x=[1,2]`，使用 `eps=1.5` 方便手算。两组 RMSNorm 权重分别取 `[1,1]` 和 `[1,2]`。

| 位置 | 运算 | 一行的值 |
| --- | --- | --- |
| Attention RMSNorm | 除以 `sqrt((1²+2²)/2+1.5)=2`，逐列乘 `[1,1]` | `[0.5,1]` |
| 第一条残差 | 一个可见 token，两个查询头各取共享的 V。合头投影给出 `[4,0]`，再加 `x` | `y=[5,2]` |
| FFN RMSNorm | 除以 `sqrt((5²+2²)/2+1.5)=4`，逐列乘 `[1,2]` | `[1.25,1]` |
| FFN down | gate、up 的投影分别是 `1`、`2`。用 `SiLU(1)*2` 乘 down 权重的两行 `[2]`、`[-1]` | `[2.924234,-1.462117]` |
| 第二条残差 | 把 down 投影加回 `y=[5,2]` | `out≈[7.924234,0.537883]` |

可以用第二列检查最后一步。第一条残差把这一列留在 `2`，FFN 分支贡献约 `-1.462117`，两路相加约等于 `0.537883`。

### C++ 中怎样组织一层的权重和结果

| 文件 | 职责 |
| --- | --- |
| `transformer_block.hpp` | 组织一层的权重、计算配置和两个可检查的边界张量，按顺序调用已验证的算子 |
| `transformer_block_test.cpp` | 检查两个手算残差、追加 token 后的首行，以及两条变换分支输出为零时的结果 |
| `CMakeLists.txt` | 构建测试，并注册 `transformer_block_forward` |

`TransformerBlockWeights` 的成员是拥有数据的 `Tensor`。函数用 `const TransformerBlockWeights&` 访问已有权重，调用时无需复制其中的矩阵。两组 RMSNorm 权重有各自的字段，共用配置中的 `rms_epsilon`。结果结构体的 `after_attention` 和 `output` 都是拥有数据的 Tensor，分别对应 `y` 和 `out`。组装多层时，下一层接收 `output`。

源码中的 `[&] { ... }()` 定义并立刻调用一个 lambda（局部匿名函数）。`[&]` 让它通过引用读取外层的输入、位置、配置和权重。Attention 的中间张量只在 lambda 内存活，算出 `y` 后就离开作用域。最外层在完成第二次相加后用 `std::move(after_attention)` 把 `y` 的缓冲区交给结果结构体。

这个接口接收一段按顺序排列的 token。行顺序决定每个查询可见的前缀，传入的 `positions` 则提供各行的 RoPE 位置。测试对照包含从非零位置开始的连续序列。

### 对照 llama.cpp

固定版本的 Llama 先用 `inpSA` 保存原始层输入。第一次 `ggml_add` 产生 `ffn_inp`，对应本课的 `after_attention`。FFN 以 `ffn_inp` 做 RMSNorm，再经门控和 down 投影。第二次 `ggml_add` 加回 `ffn_inp`，最后把结果交给下一层。 [保存层输入](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/llama.cpp#L126-L134) · [第一条残差与 FFN](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/llama.cpp#L156-L183) · [第二条残差与层间传递](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/llama.cpp#L204-L212)

### 实测与复跑

```bash
cmake --build build/debug &&
./build/debug/transformer_block_test &&
ctest --test-dir build/debug --output-on-failure --no-tests=error
```

Ubuntu WSL 2 实测输出 `transformer block ok`，全量 CTest `11/11`。追加第二个 token 后，首行的 `y` 和 `out` 逐元素精确相等。把 Attention 输出投影权重与 FFN down 权重都置零时，两个残差节点均保留原始输入。

PyTorch `2.11.0+cpu` 用 `F.rms_norm`、`F.linear`、数学后端的因果 GQA 和 `F.silu` 拼出同一层。参考和 C++ 都用双精度计算 RoPE 角度及旋转，旋转结果再转回 FP32。其余参考计算用 FP32，单线程、种子 `20261201`，`eps=1e-5`，`theta=100000`。按表顺序生成输入和权重，张量顺序与 C++ 的权重字段一致。输入用 `torch.randn`，RMSNorm 权重用 `0.75 + 0.5 * torch.rand(H)`，投影权重用标准正态随机数除以各自输入宽度的平方根。四组对照的形状与有限性均通过，两个残差节点的逐元素比较均满足 `atol=rtol=1e-5`。

| `(T,H,h_q,h_kv,D,F)` | 起始位置 | `y` 最大绝对误差 | `out` 最大绝对误差 |
| --- | ---: | ---: | ---: |
| `(2,4,2,1,2,7)` | 0 | `1.49e-7` | `3.58e-7` |
| `(4,8,2,1,4,11)` | 7 | `2.38e-7` | `4.17e-7` |
| `(1,576,9,3,64,1536)` | 0 | `2.09e-6` | `2.86e-6` |
| `(5,576,9,3,64,1536)` | 17 | `4.29e-6` | `4.29e-6` |

## L1 工程记录约定

每课记录做了什么、用了什么工具、实际结果怎样，以及这一步在完整推理链路中解决了什么问题。涉及构建、运行或验收时，保留最短可复跑的命令、环境和结果。排错写清关键现象、处理办法和复测结果。讲义链接到完整实现或测试入口，示例只保留解释关键逻辑所需的片段。

## 已完成示例 · 前馈网络的 RMSNorm 与 SwiGLU

上一课把 Attention 投影加回原始层输入，得到了前馈网络的输入 `y=[T,H]`。这一课沿着前馈网络（FFN）走到 down 投影，为下一课组装完整 Transformer block 做准备。

```text
y [T,H] → RMSNorm → z [T,H] → gate、up 各 [T,F] → SiLU(gate) * up [T,F] → down [T,H]
```

### 三个线性层怎样配合

这里 `T` 是 token 数，`H` 是隐藏宽度，`F` 是前馈网络的中间宽度。每个 token 独立计算一行，所有位置共享同一组权重。SmolLM2-135M 采用 `H=576`、`F=1536` 和 SiLU 激活。[模型固定配置](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/28e66ca6931668447a3bac213f23d990ad3b0e2b/config.json)

| 操作 | 权重形状 | 输出形状 | 对一行的作用 |
| --- | --- | --- | --- |
| RMSNorm | `[H]` | `[T,H]` | 用这一行的均方根分母做归一化，再逐列乘权重 |
| gate 和 up | 各为 `[F,H]` | 各为 `[T,F]` | 用同一个归一化结果做两次投影 |
| SwiGLU | 沿用 gate 和 up 的结果 | `[T,F]` | 同一位置、同一列做 `SiLU(gate) * up` |
| down | `[H,F]` | `[T,H]` | 将门控后的中间特征投影回隐藏宽度 |

SiLU 的公式是 `SiLU(g) = g * sigmoid(g)`。例如 `g=0` 时，门控后的这列就是零，即使对应的 up 值为 `4`。对 `g=-1`，SiLU 仍有一个小的负值，乘上 up 后会进入 down 投影。

### 跟着测试算一次

取第一行输入 `[1,2]`、归一化权重 `[2,1]`，用 `eps=1.5` 便于手算。RMSNorm 的分母是 `sqrt((1²+2²)/2+1.5)=2`，再乘归一化权重得到 `z=[1,1]`。

| 步骤 | 固定权重或算式 | 第一行结果，保留六位小数 |
| --- | --- | --- |
| gate | 权重行 `[1,0]`、`[-1,0]`、`[1,-1]` | `[1,-1,0]` |
| up | 权重行 `[0,2]`、`[0,3]`、`[3,1]` | `[2,3,4]` |
| SwiGLU | `[2*SiLU(1), 3*SiLU(-1), 4*SiLU(0)]` | `[1.462117,-0.806824,0]` |
| down | 权重行 `[1,1,0]`、`[0,-1,2]` | `[0.655293,0.806824]` |

可以沿着上表独立算一下第一列。此处是 `SiLU(1)*2≈1.462117`。把 SiLU 用在 up 上会得到 `1*SiLU(2)≈1.761594`，两个结果可以直接用来核对门控方向。

### C++ 中怎样表达形状约束和所有权

| 文件 | 职责 |
| --- | --- |
| `feed_forward.hpp` | 在计算前检查形状，复用 `rms_norm` 和 `linear`，用一个循环完成门控 |
| `rms_norm.hpp`、`linear.hpp` | 提供已有的逐行归一化和无偏置投影 |
| `feed_forward_test.cpp`、`CMakeLists.txt` | 检查手算结果、大幅正负 gate、错误形状，并注册 `swiglu_feed_forward` |

先检查参与投影的张量是二维，再访问 `shape()[0]`、`shape()[1]`。把相等的形状作为门控成立的条件，之后一个线性下标 `i` 就能访问同一 token、同一列的 gate 和 up。输入与权重用 `const Tensor&` 借用，局部变量持有每步产生的缓冲区。`std::move(gated)` 让构造出的 `activated` 接管 `std::vector<float>` 的缓冲区，避免为这一步再复制元素。

代码先求 `e = exp(-abs(g))`。当 `g >= 0` 时，`sigmoid(g)=1/(1+e)`。当 `g < 0` 时，`sigmoid(g)=e/(1+e)`。两支都只对非正值求指数，因此像 `g=-1000` 这样的有限输入也能得到有限的 SiLU 值。

### 对照 llama.cpp

固定版本的 Llama 图先归一化 `ffn_inp`，再用 `LLM_FFN_SILU` 和 `LLM_FFN_PAR` 选择并行的 gate 与 up 投影。通用图构造函数把 gate 和 up 传给 `ggml_swiglu_split`，随后做 down 投影。公式也可以跟 Transformers 的 `LlamaMLP` 逐项对照。 [Llama FFN 入口](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/llama.cpp#L166-L183) · [gate、up 与 SwiGLU](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-graph.cpp#L2158-L2217) · [down 投影](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-graph.cpp#L2305-L2309) · [Transformers LlamaMLP](https://github.com/huggingface/transformers/blob/9fe3f585bb4ea29f209dc705d269fbe292e1128f/src/transformers/models/llama/modeling_llama.py#L211-L242)

### 实测与复跑

```bash
cmake --build build/debug &&
./build/debug/feed_forward_test &&
ctest --test-dir build/debug --output-on-failure --no-tests=error
```

Ubuntu WSL 2 实测输出 `feed forward ok`，全量 CTest `10/10`。手算用例覆盖正、负和零的 gate，并检查第二行使用自己的输入。另一组固定用例覆盖 `±1000`，形状用例检查错误输入能明确报错。

PyTorch `2.11.0+cpu` 用 `F.rms_norm`、`F.linear` 和 `F.silu` 拼出同一条前馈路径。FP32 单线程，随机种子为 `20261129`，`eps=1e-5`。按表顺序生成输入、归一化权重、gate、up、down。输入用 `torch.randn`，归一化权重用 `0.75 + 0.5 * torch.rand(H)`。三个投影权重由 `torch.randn` 生成，再分别除以各自输入宽度的平方根。四组输出形状一致，逐元素满足 `atol=rtol=1e-5`。

| `(T,H,F)` | 输出形状 | 最大绝对误差 |
| --- | --- | ---: |
| `(2,2,3)` | `[2,2]` | `7.45e-8` |
| `(3,7,4)` | `[3,7]` | `2.98e-7` |
| `(1,576,1536)` | `[1,576]` | `2.44e-6` |
| `(5,576,1536)` | `[5,576]` | `2.50e-6` |

## 已完成示例 · Attention 输出投影与第一条残差

这一课接完 Transformer block 的 Attention 分支。设原始层输入为 `x`，前置 RMSNorm 的结果用于计算 Q、K、V，GQA 给出每个查询头的结果。将各头合并并做输出投影后，加回 `x`，得到下一课前馈网络的输入。

```text
x [T,H] → RMSNorm → QKV / RoPE → GQA [T,h_q,D] → 合头 [T,h_q*D] → Linear(W_o) [T,H] → + x [T,H]
```

### 合头以后怎样连到残差

在一个 token 内，行主序先放头 0 的 `D` 个值，再放头 1 的 `D` 个值。原坐标 `[t,h,d]` 对应合头矩阵的 `[t,h*D+d]`。两者的内存偏移相同，因此可以直接调用 `reshape({tokens, combined_width})`。SmolLM2-135M 的 `9*64=576`，合头后的宽度和隐藏宽度刚好相同。算子仍根据 `W_o=[H,h_q*D]` 的行数决定输出宽度。

对每个位置，`linear` 用合头后的这一行与 `W_o` 的每一行做一次点积。整个运算是 `attended_2d @ W_o.T`，得到 `[T,H]`，再与 `x` 同位置、同列相加。

### 跟着测试算一次

取 `T=2,h_q=2,D=2,H=3`。手算用例的 `W_o` 三行分别是 `[1,0,0,1]`、`[0,1,-1,0]`、`[2,0,1,-1]`。

| 位置 | 两个头合并后的行 | 与三行权重做点积 | 原始层输入 | 相加结果 |
| --- | --- | --- | --- | --- |
| 0 | `[1,2,3,4]` | `[5,-1,1]` | `[10,20,30]` | `[15,19,31]` |
| 1 | `[-1,0,2,1]` | `[0,-2,-1]` | `[-2,4,6]` | `[-2,2,5]` |

位置 0 的第 0 个输出是 `1*1+2*0+3*0+4*1=5`，再加原输入同一列的 `10` 得到 `15`。测试用零残差单独检查点积，再用表中的残差检查完整结果。

单 token 连通用例从原始输入 `[1,2]` 出发。RMSNorm 除以 `sqrt((1²+2²)/2+1.5)=2`，得到 `[0.5,1]`。两个查询头各自只有一个可见位置，都取共享 V `[2,-0.5]`。输出投影得到 `[4,0]`，加回原有 `[1,2]` 后为 `[5,2]`。

### C++ 中怎样传递张量

| 文件 | 职责 |
| --- | --- |
| `attention_output.hpp` | 校验秩和宽度，合头，调用 `linear`，逐元素相加 |
| `tensor.hpp`、`linear.hpp` | 分别提供连续存储和形状变换，以及无偏置线性投影 |
| `attention_output_test.cpp`、`CMakeLists.txt` | 检查固定权重用例、连通的 Attention 分支和非法形状，并注册 `attention_output_residual` |

函数把 `attended` 按值接收，因为它要在内部改变该对象的形状。传入 `causal_gqa(...)` 的临时结果时，C++17 直接用该结果构造参数。传入已有名字的 Tensor 时，默认复制其数据，调用方仍能用原来的形状访问它。只读的权重和原始输入用 `const Tensor&` 借用，调用时无需复制。先确认残差与投影的形状完全一致，再用一个线性下标遍历两个连续缓冲区，确保加的是同一个 token、同一列。

### 对照 llama.cpp

固定版本的 Llama 图先用 `inpSA` 保存前置归一化前的输入。Attention 内部按连续布局合头，再用 `wo` 做投影。回到 Llama 图，`ggml_add(ctx0, cur, inpSA)` 得到 `ffn_inp`，它将进入前馈网络的 RMSNorm。 [合头](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-graph.cpp#L3292-L3304) · [输出投影](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-graph.cpp#L3529-L3546) · [保留原输入并相加](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/llama.cpp#L126-L174)

### 实测与复跑

```bash
cmake --build build/debug &&
./build/debug/attention_output_test &&
ctest --test-dir build/debug --output-on-failure --no-tests=error
```

Ubuntu WSL 2 实测输出 `attention output ok`，全量 CTest `9/9`。新增测试检查了两个手算矩阵、单 token 的 Attention 连通结果，以及秩、token 数或特征宽度不匹配时的报错。

在 PyTorch `2.11.0+cpu` 中用 `F.linear(attended.flatten(start_dim=1), weight) + residual` 做参考。FP32 单线程，随机种子为 `20261128`。按表顺序生成 `attended`、`weight`、`residual`，都用 `torch.randn`，其中权重再除以 `sqrt(h_q*D)`。四组输出形状一致且逐元素满足 `atol=rtol=1e-5`，两组使用 SmolLM2-135M 的 Attention 尺寸和合成数据。

| `(T,h_q,D,H)` | 输出形状 | 最大绝对误差 |
| --- | --- | ---: |
| `(2,2,2,3)` | `[2,3]` | `0` |
| `(1,9,64,576)` | `[1,576]` | `1.91e-6` |
| `(5,9,64,576)` | `[5,576]` | `2.38e-6` |
| `(3,3,4,7)` | `[3,7]` | `7.15e-7` |

## 已完成示例 · 因果 GQA

这一课把上一课旋转后的 Q、K 和投影出的 V 接起来。采用整段前向的接口，Q 为 `[T,h_q,D]`，K/V 为 `[T,h_kv,D]`，输出仍是 `[T,h_q,D]`。`T` 是本段长度，`D` 是单头宽度。每个查询头得到一行自己的输出。

### 一个查询头如何读前缀

```text
选共享 KV 头 → 与可见 K 做点积 → 除以 sqrt(D) → 沿可见位置做 Softmax → 对 V 加权
```

组大小为 `h_q/h_kv`，查询头 `h` 使用的 KV 头是 `h/(h_q/h_kv)`，用整数除法。例如 `h_q=4,h_kv=2` 时，Q 头 `0、1` 共享 KV 头 `0`，Q 头 `2、3` 共享 KV 头 `1`。同组的查询头各用自己的 Q 计算分数。

位置 `t` 的查询只访问 `0…t`，包含当前位置。逻辑上，每个查询头的完整分数矩阵是 `[T,T]`。在因果遮罩里，未来位置的分数会加上 `-∞`，可见位置加 `0`。本实现直接循环可见的前缀，Softmax 沿 key 位置归一化。

### 跟着测试算一次

取 `T=2,h_q=4,h_kv=2,D=2`。KV 头 `0` 在位置 `0、1` 的 V 分别是 `[2,4]`、`[6,8]`。在位置 `1`，手算用例令 Q 头 `0` 的缩放后分数为 `[0,ln(3)]`，Q 头 `1` 的分数为 `[0,0]`。

| 查询位置与头 | 可见 V | Softmax 权重 | 输出 |
| --- | --- | --- | --- |
| `t=0`、`h=0` | `[2,4]` | `[1]` | `[2,4]` |
| `t=1`、`h=0` | `[2,4]`、`[6,8]` | `[1/4,3/4]` | `[5,7]` |
| `t=1`、`h=1` | `[2,4]`、`[6,8]` | `[1/2,1/2]` | `[4,6]` |

算 Softmax 时先减掉这一行的最大分。以 `[0,ln(3)]` 为例，移位后求指数得到 `[1/3,1]`，再除以总和 `4/3` 就得到表中的权重。移位给每项乘了同一个缩放因子，归一化后概率相同，最大的指数稳定在 `exp(0)=1`。测试还用 `[1000,1002]` 的分数检查这种计算。

### 代码怎样落到内存上

| 文件 | 这一步做什么 |
| --- | --- |
| `attention.hpp` | 校验 Q/K/V 尺寸和整除关系，沿可见前缀累加点积、Softmax 指数及 V 的加权值。使用 `double` 做中间计算，返回 FP32 Tensor |
| `attention_test.cpp` | 比对手算、单 token、变更未来 K/V、很大的有限分数和非法形状 |
| `CMakeLists.txt` | 构建 `attention_test`，注册 CTest 的 `causal_gqa` |

`kv_head = head / group_size` 得到共享的 KV 头。行主序下，`(source * kv_heads + kv_head) * head_dim` 定位对应的 K 或 V 向量。每轮只暂存一个查询、一个头的指数权重，最多 `T` 项。输出缓冲区与 Q 使用相同的布局，`query_offset` 也能定位输出位置。最后的 `weighted_value / weight_sum` 将 V 加权和除以指数总和。

### 对照 llama.cpp

固定提交 `171527522610996f5f0acf12334e185156ca8f44` 的 Llama 默认缩放是 `1/sqrt(D)`。非 Flash 路径先构造 `QKᵀ`，再用 `ggml_soft_max_ext` 做缩放、加掩码和归一化，随后乘 V。普通 CPU 矩阵乘法在头轴上用分组比例选 KV 头。llama.cpp 的 KV Cache 遮罩比较逻辑位置。本课的整段输入位置连续，直接使用 `source <= token`。 [Llama 缩放](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/llama.cpp#L122) · [Softmax 和 V 加权](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-graph.cpp#L3282-L3304) · [CPU 头映射](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-cpu/ggml-cpu.c#L1250-L1262) · [缓存中的因果判断](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-kv-cache.cpp#L1804-L1831)

### 实测与复跑

```bash
cmake --build build/debug &&
./build/debug/attention_test &&
ctest --test-dir build/debug --output-on-failure --no-tests=error
```

Ubuntu WSL 2 实测 `attention ok`，CTest `8/8`。改动未来位置 K/V 后，首位置输出逐元素精确相等，第二位置输出按预期改变。单 token 用例中，唯一可见位置的权重为 `1`，每个 Q 头得到对应 KV 头的 V。

用 PyTorch `2.11.0+cpu` 的数学后端 `scaled_dot_product_attention` 对照，参数为 `is_causal=True, enable_gqa=True`，FP32 单线程，随机种子 `20261128`。五组随机输入和一组 QKV → RoPE → GQA 连通输入均满足 `atol=rtol=1e-5`。

| `(T,h_q,h_kv,D)` | 输出形状 | 最大绝对误差 |
| --- | --- | ---: |
| `(2,4,2,2)` | `[2,4,2]` | `1.19e-7` |
| `(1,9,3,64)` | `[1,9,64]` | `0` |
| `(5,9,3,64)` | `[5,9,64]` | `4.77e-7` |
| `(7,3,3,5)` | `[7,3,5]` | `2.38e-7` |
| `(3,4,1,8)` | `[3,4,8]` | `2.38e-7` |
| `(2,2,1,2)`，从 QKV 和 RoPE 接入 | `[2,2,2]` | `4.77e-7` |

## 已完成示例 · 给 Q 和 K 加上 RoPE

上一课已经把 Q 和 K 排成 `[T,heads,D]`。RoPE（旋转位置编码）为每个位置、每个头向量施加一组二维旋转，输出仍用 `[T,heads,D]`。同一维度对里，旋转后的 Q、K 做点积时，两个旋转角的差取决于它们的位置差。后续 Attention 可以利用这部分相对位置信息。

### 一个维度对怎样旋转

这里采用 SmolLM2-135M 原始 Hugging Face 权重的前后半维配对。`D` 是每头宽度，`j` 从 `0` 到 `D/2-1`。第 `j` 对的两个分量是 `x[j]` 和 `x[j+D/2]`。

```text
freq[j] = theta^(-2*j/D)
angle   = position * freq[j]
y[j]         = x[j] * cos(angle) - x[j+D/2] * sin(angle)
y[j + D/2]   = x[j] * sin(angle) + x[j+D/2] * cos(angle)
```

用 `D=4`、输入 `[1,2,3,4]`、`theta=10000` 验证下标。如果位置为 `0`，两对的角度均为 `0`，输出是 `[1,2,3,4]`。如果位置为 `1`，两对如下。

| 配对下标 | 输入值 | 角度（弧度） | 两个输出值 |
| --- | --- | ---: | --- |
| `(0,2)` | `(1,3)` | `1` | `(-1.98411065,2.46237790)` |
| `(1,3)` | `(2,4)` | `0.01` | `(1.95990067,4.01979967)` |

各分量按下标写回，完整输出为 `[-1.98411065,1.95990067,2.46237790,4.01979967]`。SmolLM2-135M 使用 `D=64` 和 `theta=100000`。 [SmolLM2-135M 固定配置](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/28e66ca6931668447a3bac213f23d990ad3b0e2b/config.json) · [Transformers 的频率计算](https://github.com/huggingface/transformers/blob/9fe3f585bb4ea29f209dc705d269fbe292e1128f/src/transformers/models/llama/modeling_llama.py#L96-L113) · [前后半维配对](https://github.com/huggingface/transformers/blob/9fe3f585bb4ea29f209dc705d269fbe292e1128f/src/transformers/models/llama/modeling_llama.py#L177-L207)

### 坐标、角度和数据怎样传递

| 文件 | 这一步做什么 |
| --- | --- |
| `rope.hpp` | 校验三维形状、偶数头宽、每行一个位置和有限的 `theta >= 1`。使用 `double` 计算频率、角度和旋转，将结果写入 FP32 Tensor |
| `rope_test.cpp` | 核对 `D=4` 手算、位置 `0`、拆头后的 Q/K、单 token 的非零位置、位置 `8191` 以及非法参数 |
| `CMakeLists.txt` | 构建 `rope_test`，接入 CTest 的 `rope_rotation` |

`positions[token]` 保存 token 在完整序列中的绝对位置。比如单 token decode 可以传入 `{2}`，它的输出仍只有一行，但旋转角由位置 `2` 决定。同一个 token 的所有头共用每对的 `cosine` 和 `sine`，代码在头循环外求它们。每头起点为 `(token * heads + head) * head_dim`，所以两半上的下标相差 `head_dim/2`。

```cpp
const auto projection = project_qkv(hidden, q_weight, k_weight, v_weight, 2, 1, 2);
const Tensor q_rotated = rope(projection.q, {2}, 1.0);
const Tensor k_rotated = rope(projection.k, {2}, 1.0);
```

这里复用上课的 QKV 投影测试，`theta=1` 使每对频率均为 `1`。Q 的两个二维向量各自旋转，K 有一个头，V 由投影直接传给后续 Attention。

### 对照 llama.cpp 时对齐权重排列

llama.cpp 固定提交 `171527522610996f5f0acf12334e185156ca8f44` 的 Llama 图先调用 `build_qkv`，对 Q 和 K 调用 `build_rope`，然后把旋转后的 Q、K 和投影出的 V 交给 Attention。其 Llama 的 GGUF 路径选用 `NORM` 相邻配对。转换器在写入 GGUF 时重排每头 Q/K 的输出行，使原始坐标 `[0,1,2,3]` 排成 `[0,2,1,3]`。这样原权重的 `(0,2)`、`(1,3)` 各自成为相邻的一对。后续比较两端中间值时，先把 Q、K 对齐到同一排列。 [Q/K 调用](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/llama.cpp#L140-L159) · [Llama 选用的配对模式](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-model.cpp#L3906-L3957) · [Q/K 权重重排](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/conversion/llama.py#L176-L182) · [转换器使用位置](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/conversion/llama.py#L255-L265)

### 实测与复跑

```bash
cmake --build build/debug &&
./build/debug/rope_test &&
ctest --test-dir build/debug --output-on-failure --no-tests=error
```

Ubuntu WSL 2 实测 `rope ok`，CTest `7/7`。另用 PyTorch `2.11.0+cpu`、Transformers `4.57.6` 的 `apply_rotary_pos_emb` 对照固定种子 `20261128` 生成的 Q/K。用 `float64` 参考相位与旋转，再将结果转为 FP32。也记录默认 FP32 路径的差异。表中取 Q、K 两者的最大绝对误差。

| 绝对位置 | `(h_q,h_kv,D)` | 同精度参考 | 默认 FP32 路径 |
| --- | --- | ---: | ---: |
| `[0,1]` | `(2,1,4)` | `0` | `1.19e-7` |
| `[2]` | `(2,1,2)` | `0` | `1.19e-7` |
| `[0,51,127]` | `(9,3,64)` | `0` | `8.00e-6` |
| `[8191]` | `(9,3,64)` | `0` | `3.45e-4` |

位置 `8191` 的额外检查固定 FP32 旋转运算，只切换相位的计算精度，最大差仍为 `3.45e-4`。固定双精度相位再切换旋转运算的精度，差为 `2.38e-7`。因此后续核对真实模型的长上下文 logits 时，需把相位精度作为一项对齐条件。

## 已完成示例 · Q、K、V 投影与拆头

上一课的 RMSNorm 给出 `X=[T,H]`。其中 `T` 是本批 token 数，`H` 是层输入的隐藏宽度。用三组权重对同一个 `X` 做线性投影，得到查询 `Q`、键 `K`、值 `V`。后续 Attention 用 `Q` 和 `K` 的点积计算权重，再用这些权重对 `V` 求加权和。

### 先投影，再按头读

`h_q` 是查询头数，`h_kv` 是键和值各自的头数，`D` 是每头宽度。本课用同一个 `D` 描述三种投影。

| 张量 | 权重形状 | `linear` 输出 | 拆头后的形状 |
| --- | --- | --- | --- |
| `Q` | `[h_q*D,H]` | `[T,h_q*D]` | `[T,h_q,D]` |
| `K` | `[h_kv*D,H]` | `[T,h_kv*D]` | `[T,h_kv,D]` |
| `V` | `[h_kv*D,H]` | `[T,h_kv*D]` | `[T,h_kv,D]` |

手算用例取 `T=2, H=2, h_q=2, h_kv=1, D=2`。首个 token 的输入 `[1,2]` 与 Q 权重的四行 `[1,0]`、`[0,1]`、`[1,1]`、`[2,-1]` 各做一次点积，得到 `[1,2,3,0]`。拆头后，这一行对应两个连续的向量 `[1,2]`、`[3,0]`。例如 `Q[0,1,0]` 对应首行的第 `1×2+0=2` 列，所以是 `1×1+2×1=3`。首个 token 的 K 和 V 各有一头，值分别为 `[3,-1]` 和 `[4,-1]`。

### 这几个文件怎样协作

| 文件 | 这一步做什么 |
| --- | --- |
| `qkv.hpp` | 检查头数和投影宽度，调用三次已有的 `linear`，分别返回 `q`、`k`、`v` |
| `tensor.hpp` | 新增 `reshape`。先校验新形状的维数与元素总数，再更新形状；浮点数据留在原缓冲区 |
| `qkv_test.cpp` | 逐元素核对手算结果，覆盖单 token、非法分组和权重尺寸。还比较 reshape 前后的数据地址及失败后的形状与元素 |
| `CMakeLists.txt` | 构建 `qkv_test`，接入 CTest 的 `qkv_projection` |

同一个局部函数负责三组投影。`linear` 返回拥有浮点数据的 Tensor，`reshape` 把最后一轴按原有顺序拆成 `heads` 和 `head_dim` 两轴。

```cpp
Tensor projected = linear(input, weight);
const std::size_t tokens = projected.shape()[0];
projected.reshape({tokens, heads, head_dim});
```

分组查询 Attention（GQA）让同一组内的查询头共享一个 KV 头。代码用 `query_heads % kv_heads == 0` 检查是否能等分。SmolLM2-135M 配置中的 `H=576`、`h_q=9`、`h_kv=3` 给出 `D=64`。因此它的 Q 是 `[T,9,64]`，K 和 V 是 `[T,3,64]`。每个 KV 头对应三个查询头，具体共享映射在后续 Attention 中使用。 [SmolLM2-135M 固定配置](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/28e66ca6931668447a3bac213f23d990ad3b0e2b/config.json) · [llama.cpp 的分组大小](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-hparams.cpp#L99-L108)

### 对照 llama.cpp

固定提交 `171527522610996f5f0acf12334e185156ca8f44` 的 `build_qkv` 有一条分别投影 Q、K、V 的路径，并调用 `ggml_reshape_3d` 拆头，本课对应这条路径的无偏置计算。ggml 用 `[D,heads,T]` 表示轴顺序，`D` 放在连续的内轴上，对应本课的 `[T,heads,D]`。Llama 图在这一步之后把 RoPE 接到 Q 和 K，然后用三组张量构造 Attention。 [分开投影与拆头](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-graph.cpp#L2080-L2128) · [RMSNorm、投影和 RoPE 调用](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/llama.cpp#L126-L159)

### 实测与复跑

```bash
cmake --build build/debug &&
./build/debug/qkv_test &&
ctest --test-dir build/debug --output-on-failure --no-tests=error
```

Ubuntu WSL 2 实测 `qkv ok`，CTest `6/6`。用 PyTorch `2.11.0+cpu` 另做参考对照，FP32 单线程、种子 `20261128`。输入按标准正态生成，三组权重按同一随机序列生成并除以 `sqrt(H)`。C++ 与 PyTorch 对同一数据做三次线性投影并拆头。

| 输入形状 | `(h_q,h_kv,D)` | Q、K、V 的最大绝对误差 |
| --- | --- | --- |
| `[2,2]` | `(2,1,2)` | `(0,0,0)` |
| `[3,5]` | `(4,4,3)` | `(1.19e-7,2.38e-7,1.19e-7)` |
| `[2,64]` | `(8,2,8)` | `(7.15e-7,3.58e-7,3.58e-7)` |
| `[1,576]` | `(9,3,64)` | `(2.62e-6,2.38e-6,1.43e-6)` |

四组 Q、K、V 的形状均与 PyTorch 相同，数值逐元素满足 `atol=rtol=1e-5`。最后一行采用 SmolLM2-135M 的尺寸和合成权重。

## 已完成示例 · Attention 前的 RMSNorm

上一课的词嵌入已经把每个 token 变成一行浮点特征。第一层 Attention 之前，Llama 会对这些向量逐行做 RMSNorm，得到后续 Q、K、V 投影用的输入。若有 `T` 个位置、隐藏宽度为 `H`，输入和输出均为 `[T,H]`，权重 `g` 为 `[H]`。

```text
token ID → 词嵌入 [T,H] → RMSNorm [T,H] → Q、K、V 投影
```

### 每个位置算一个分母

RMS 是均方根。对第 `t` 行，先把 `H` 个元素平方求平均，加上 `epsilon` 后开平方。该行的每个元素共用这个分母，再乘自己这一列的可学习权重 `g[h]`。所有 token 位置共用同一组列权重。

```text
rms[t]  = sqrt(sum_j(x[t,j]²) / H + epsilon)
y[t,h]  = (x[t,h] / rms[t]) * g[h]
```

取权重 `[2,1,0.5]`，手算用 `epsilon = 1` 便于核对根号内的数。

| 输入行 | 平方均值 | 分母 | 乘列权重后的输出 |
| --- | ---: | --- | --- |
| `[1,2,2]` | `(1+4+4)/3 = 3` | `sqrt(3+1) = 2` | `[1,1,0.5]` |
| `[-1,0,-1]` | `(1+0+1)/3 = 2/3` | `sqrt(2/3+1)` | 约 `[-1.5491934,0,-0.38729835]` |

比如第 0 行的第 0 列是 `1 ÷ 2 × 2 = 1`。两个 `2` 分别是本行分母和本列权重。全零行的分母是 `sqrt(epsilon)`，输出仍是零。

### 两次遍历同一行

| 文件 | 职责 |
| --- | --- |
| `rms_norm.hpp` | 检查输入为 `[T,H]`、权重为 `[H]`、`epsilon` 有限且大于零。逐行计算 RMSNorm 并返回同形状 Tensor |
| `rms_norm_test.cpp` | 核对手算结果和异常，并把上一课 `embedding({2,0,2}, table)` 的输出送入 RMSNorm，逐项比对归一化值 |
| `CMakeLists.txt` | 构建 `rms_norm_test`，注册 CTest 的 `rms_normalization` |

实现中，外层按 token 位置走到 `input.data() + row * hidden_width`。进入新行时将 `sum_squares` 清零，第一次内层循环求这行的平方和，第二次用同一个 `inverse_rms` 处理这一行的每个通道。

```cpp
const double mean_square = sum_squares / static_cast<double>(hidden_width);
const double inverse_rms = 1.0 / std::sqrt(mean_square + epsilon);
// 对当前行的每个通道 h 写回。
output_row[h] = static_cast<float>(input_row[h] * inverse_rms * scales[h]);
```

Tensor 的输入和输出仍存为 `float`。代码先把元素提升到 `double` 再平方，再用 `double` 累加。这样即使有限的 `float` 输入接近类型上限，平方仍能表示。写回结果时，`static_cast<float>` 把这一元素转回 FP32。

### 对照 llama.cpp 的第一层 Attention

固定提交 `171527522610996f5f0acf12334e185156ca8f44` 的 Llama 图先保存指向原层输入的张量指针，供残差分支使用。随后用本层的 `attn_norm` 权重调用 `build_norm`，把归一化后的结果交给 `build_qkv`。`build_norm` 先构造 `ggml_rms_norm`，再将 `[H]` 权重广播到各行相乘。`epsilon` 来自模型的 GGUF 元数据，CPU 归一化同样把它加在根号内。 [Attention 前的调用](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/llama.cpp#L126-L141) · [归一化与乘权重](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-graph.cpp#L1976-L2008) · [epsilon 读取](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/llama.cpp#L3-L7) · [CPU 计算](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-cpu/ops.cpp#L4253-L4289)

### 实测与复跑

```bash
cmake --build build/debug &&
./build/debug/rms_norm_test &&
ctest --test-dir build/debug --output-on-failure --no-tests=error
```

Ubuntu WSL 2 实测 `rms_norm ok`，CTest `5/5` 通过。用例覆盖两行分别归一化、全零行、单通道、Embedding 连通、极大有限输入、错误形状和非法 `epsilon`。连通用例的两个重复 ID 对应相同的输入行，归一化后的两行也相同。

另用 PyTorch `2.11.0+cpu` 的 `torch.nn.functional.rms_norm` 逐元素比较 C++ 输出。输入和权重都是 FP32，随机样例用种子 `20261128`，归一化轴都是最后一维。

| 输入形状 | epsilon | 样例 | 最大绝对误差 |
| --- | ---: | --- | ---: |
| `[2,3]` | `1` | 上面的两行手算 | `1.1921e-7` |
| `[1,3]` | `1e-5` | 单位置 | `1.1921e-7` |
| `[5,64]` | `1e-5` | 第一行全零 | `3.5763e-7` |
| `[4,576]` | `1e-5` | 末行缩小到原来的 `1e-4` | `9.5367e-7` |

四组输出形状均与输入一致，逐元素满足 `atol=rtol=1e-5`。

## 已完成示例 · 从 token ID 查到词嵌入

分词得到的是整数 ID。Transformer 第一层需要每个位置的一行浮点特征，这一步由词嵌入（Embedding）完成。设本批输入 `T` 个 token、词表大小为 `V`、隐藏宽度为 `H`，词嵌入权重 `E` 的形状为 `[V,H]`，输出为 `[T,H]`。

```text
token ID 序列 [T] → 从 E 按 ID 取行 → 输入特征 [T,H] → Transformer 层 → LM Head → logits
```

### 用同一组权重走一次查表

沿用上课的 `[4,3]` 权重。它的第 0 行是 `[2,0,1]`，第 2 行是 `[0,2,-3]`。输入 `[2,0,2]` 时，`token_ids[position]` 决定从权重表里取哪一行，`position` 决定写到输出的哪一行。

| 输入序列的位置 | 位置上的 token ID | 从 E 取出的行 | 写入输出 |
| ---: | ---: | --- | --- |
| 0 | 2 | `[0,2,-3]` | 第 0 行 |
| 1 | 0 | `[2,0,1]` | 第 1 行 |
| 2 | 2 | `[0,2,-3]` | 第 2 行 |

这里两个 `2` 对应相同的嵌入向量，各自保留在原来的序列位置。后续模型层还会使用位置和上下文信息。Prefill 一次查多行，单 token decode 一次查一行，两种情况都可以用这个接口。

### 代码里怎样找到一整行

| 文件 | 职责 |
| --- | --- |
| `embedding.hpp` | 接收 `std::vector<std::int32_t>` 的 token ID 与 FP32 权重 Tensor。检查维数、长度和 ID 范围，再生成拥有自己数据的 `[T,H]` Tensor |
| `embedding_test.cpp` | 比较固定 ID 的输出形状与实际元素，检查边界输入，并调用现有的 `linear` 验证两个接口可以接起来 |
| `CMakeLists.txt` | 构建 `embedding_test` 并注册为 CTest 的 `embedding_lookup` |

权重按行连续存储，`token_id * hidden_width` 是源行偏移，`position * hidden_width` 是目标行偏移。第一枚 ID 是 `2`，所以从权重偏移 `2 × 3 = 6` 开始，到输出偏移 `0` 处复制三个 `float`。

```cpp
const float* weight_row = weight_data + static_cast<std::size_t>(token_id) * hidden_width;
float* output_row = output.data() + position * hidden_width;
std::copy_n(weight_row, hidden_width, output_row);
```

`std::int32_t` 保留 token ID 的符号。校验时，`token_id < 0` 放在逻辑或 `||` 的左边。条件成立就抛出异常，右边的无符号转换会被短路跳过。通过检查的 ID 才会参与偏移计算。当前 Tensor 的轴长须为正，因此这个接口把空序列作为非法输入。

### 对照 llama.cpp 的输入路径

固定提交 `171527522610996f5f0acf12334e185156ca8f44` 的 Llama 图调用 `build_inp_embd(model.tok_embd)`，并单独准备位置输入。图构建器把 token ID 接到 I32 张量上，用 `ggml_get_rows(ctx0, tok_embd, inp->tokens)` 取出嵌入。ggml 把连续内轴记在 `ne[0]`，因此它的权重 `ne=[H,V]` 和输出 `ne=[H,T]` 对应本课的 `[V,H]` 和 `[T,H]`。FP32 CPU 内核同样先核对 ID，再复制一整行。 [Llama 图的输入](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/llama.cpp#L105-L111) · [查表节点](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-graph.cpp#L2794-L2819) · [FP32 CPU 实现](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-cpu/ops.cpp#L5541-L5551)

### 实测与复跑

```bash
cmake --build build/debug &&
./build/debug/embedding_test &&
ctest --test-dir build/debug --output-on-failure --no-tests=error
```

Ubuntu WSL 2 实测 `embedding ok`，CTest `4/4` 通过。测试也覆盖末个合法 ID、空序列、错误权重维数、负 ID 和 ID 等于词表大小。连通用例把查表得到的 `[3,3]` 直接交给现有 `linear`，用同一张权重表算出 `[3,4]` 的小矩阵。

```text
[[-3, 0, 13, -7],
 [ 5, 0, -3,  3],
 [-3, 0, 13, -7]]
```

直接连接的目的是核对两个接口的形状和输出行序。完整模型中，Transformer 层和最终归一化会产生 LM Head 所需的隐藏状态。

用固定种子 `20261128` 生成 FP32 权重，在 CPU 上与 PyTorch `2.11.0+cpu` 的 `torch.nn.functional.embedding` 对照。各组的实际值与参考值逐元素精确相等。

| token ID 序列 | 权重形状 | 输出形状 | 最大绝对误差 |
| --- | --- | --- | ---: |
| `[2,0,2]` | `[4,3]` | `[3,3]` | `0` |
| `[1,403,407,261,378]` | `[512,64]` | `[5,64]` | `0` |
| `[16,0,16,4]` | `[17,576]` | `[4,576]` | `0` |

第二组复用了首个 token 实验的 ID 序列和形状，权重由固定种子重新生成。

## 已完成示例 · 用输出投影算出 logits

上一课在 llama.cpp 实测，提示词最后一个位置产生一行 `512` 个 logits，采样器从中选出 token `432`。这一步把模型打分的最后一次计算接到 Mini_LLMRuntime 的 Tensor 上，用 CPU FP32 实现输出投影（LM Head）。输入是前面模型层已经算好的隐藏状态，输出是一行或多行词表候选分数。

```text
最后一个位置的隐藏状态 [1,H] → LM Head 乘词表权重 → logits [1,V] → 采样得到 token ID
```

### 权重的一行对应一个候选 token

`H` 是隐藏维度，`V` 是词表大小，`T` 是本次要投影的位置数。隐藏状态 `X` 的形状是 `[T,H]`，权重 `W` 按 `[V,H]` 存放，每个词表 ID 对应一行权重。计算 `X @ Wᵀ` 得到 `[T,V]`，其中 `logits[t,v]` 是位置 `t` 的隐藏状态与候选 `v` 的权重行做点积。

测试用一个 `[1,3]` 的输入 `[1,2,-1]`，配四行权重。

| 候选 token ID | 权重行 | 与输入行的点积 |
| ---: | --- | --- |
| 0 | `[2,0,1]` | `1×2 + 2×0 + (-1)×1 = 1` |
| 1 | `[-1,3,2]` | `1×(-1) + 2×3 + (-1)×2 = 3` |
| 2 | `[0,2,-3]` | `1×0 + 2×2 + (-1)×(-3) = 7` |
| 3 | `[1,-2,1]` | `1×1 + 2×(-2) + (-1)×1 = -4` |

输出是 `[1,4]` 的 Tensor，值为 `[1,3,7,-4]`。最大分 `7` 的下标是 `2`，所以如果把这行交给上一课的 greedy 采样，选出的是 token ID `2`。

### 这几份 C++ 文件怎样配合

| 文件 | 职责 |
| --- | --- |
| `tensor.hpp` | 持有形状与 FP32 数据，提供只读的 `shape()`、`data()` 和受检索引 |
| `linear.hpp` | 实现 `linear(input, weight)`。检查两个输入均为二维且隐藏宽度相同，再计算 `X @ Wᵀ` 并返回 Tensor。这个接口对应本课的无偏置投影 |
| `linear_test.cpp` | 构造可手算的输入，核对形状、每个 logit 和最高分下标。还验证两个输入的维数和隐藏宽度出错时会被拒绝 |
| `CMakeLists.txt` | 编译 `linear_test`，用 `add_test` 将它注册为 `linear_projection` |

`const Tensor&` 让函数直接读取调用方的两个 Tensor，权重仍由调用方持有。外层循环选输入行，第二层循环选权重行。行主序下，从 `weight.data() + column * input_width` 可以定位候选 `column` 对应的整行权重。最内层循环沿隐藏维度做乘加。

```cpp
sum += input_row[k] * weight_row[k];
```

拿上表的 `7` 来说，指针 `weight_row` 指向第 `2` 行，内层依次累加 `0`、`4`、`3`。完成后将 `7` 写入输出缓冲区的 `row * output_width + column`。这里的 `Wᵀ` 体现在行与行的配对方式，C++ 直接使用按 `[V,H]` 存放的权重。循环结束后，`std::move(output)` 把输出缓冲区交给结果 Tensor。

### 与 llama.cpp 的位置对上

继续使用固定提交 `171527522610996f5f0acf12334e185156ca8f44`。上节的 `llama_process` 会进入模型的前向图。在 Llama 的图里，最后一次 RMSNorm 产生归一化后的隐藏状态，随后 `build_lora_mm(model.output, cur, model.output_s)` 构造输出投影，结果写入 `res->t_logits`。标准投影的底层走 `ggml_mul_mat`，收缩的轴正是 `H`。示例只请求最后一个输入位置的 logits，所以当轮交给采样器的是 `[1,V]`。 [Llama 输出投影](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/llama.cpp#L213-L228) · [ggml 调用](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-graph.cpp#L1843-L1853) · [示例的输出位置标记](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/examples/simple/simple.cpp#L9-L17)

### 实测与复跑

```bash
cmake --build build/debug &&
./build/debug/linear_test &&
ctest --test-dir build/debug --output-on-failure --no-tests=error
```

Ubuntu WSL 2 实测输出 `linear ok`，完整 CTest `3/3` 通过。手算测试覆盖一行与两行隐藏状态、`H=1`、错误维数及内部宽度不匹配。用合成张量另做一次参考对照。PyTorch `2.11.0+cpu` 单线程、FP32、固定随机种子 `20261128`，同一组 `X` 和 `W` 分别送入 C++ 和 `torch.nn.functional.linear`。

| 输入与权重形状 | 输出形状 | 最大绝对误差 |
| --- | --- | ---: |
| `[1,3]`、`[4,3]` | `[1,4]` | `0` |
| `[3,7]`、`[5,7]` | `[3,5]` | `4.7684e-7` |
| `[1,64]`、`[512,64]` | `[1,512]` | `7.6294e-6` |
| `[2,576]`、`[13,576]` | `[2,13]` | `2.0623e-5` |

四组逐元素满足 `atol=rtol=1e-5`，每行最高分的下标也一致。误差容许量按每个元素的 `atol + rtol * abs(reference)` 计算。`[1,64]` 与 `[512,64]` 这组沿用了上节模型的投影尺寸，输入与权重由固定种子生成。

## 已完成示例 · 从提示词到首个新 token

### Runtime 在做什么

在这个项目里，**推理运行时（inference runtime）是把训练好的模型跑起来的软件**。以常见的自回归文本模型为例，模型用结构和权重把已有 token 变成下一 token 的分数。Runtime 负责加载权重、准备输入、执行模型计算、管理内存和上下文、按策略选 token，并把结果转成文本。

```text
首个 token   提示词 → 分词 → token ID → prefill → logits → 选出首个新 token
后续每轮     上轮生成的 token + KV cache → decode → logits → 选出下一个 token
输出         新 token ID → 文本片段，重复生成直到结束
```

- **Prefill（提示词处理）**把提示词送进模型，得到预测第一个新 token 所需的分数，并填充 KV cache。在启用缓存的解码器中，KV cache 保存每层 Attention 已算出的键和值，供后续继续使用。
- **Decode（逐 token 生成）**把刚选出的 token 送回模型，带着已有的 KV cache 计算下一次预测。每轮新位置的键和值会更新到缓存中。
- **采样**根据 logits 选择一个 token。最简单的贪心策略每次选分最高的 token。词表再把选出的 ID 转回文本片段。

### llama.cpp 怎样组织一次生成

本课对照已安装的 llama.cpp 构建 `b12774`，源码提交固定为 `171527522610996f5f0acf12334e185156ca8f44`。从 `examples/simple/simple.cpp` 的 `main` 开始，沿一个 decoder-only 模型的路径读。 [固定版本的官方示例](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/examples/simple/simple.cpp)

| 源码入口 | 它怎样处理数据 |
| --- | --- |
| `llama_model_load_from_file`、`llama_model_get_vocab`、`llama_tokenize` | 从 GGUF 载入模型和词表。第一次分词调用确定所需空间，第二次把 ID 写入 `prompt_tokens`。生成时用同一个词表把 ID 转成文本片段。 [模型加载与分词](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/examples/simple/simple.cpp#L94-L117) |
| `llama_init_from_model`、`batch_set_tokens` | `ctx` 保存这次推理的运行状态。辅助函数给序列 `0` 的输入 token 设置连续位置，首批从 `0` 开始，并只请求最后一个输入位置的 logits。 [上下文与首批输入](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/examples/simple/simple.cpp#L119-L161) · [构造批次](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/examples/simple/simple.cpp#L9-L17) |
| `llama_process(..., LLAMA_PROCESS_TYPE_DECODE, ...)` | 执行当前批次的模型前向。首批传入全部提示词，起到 prefill 的作用。下一轮传入刚生成的一个 token，沿用同一个 `ctx` 和已有的 KV cache。 `n_pos` 在前向成功后增加本批的 token 数，指向下一个待写入的位置。 [前向入口](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-context.cpp#L5160-L5163) · [生成循环](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/examples/simple/simple.cpp#L183-L214) |
| `llama_sampler_sample(smpl, ctx, -1)` | `-1` 选最近一次前向输出的最后一行。每行有 `V` 个分数，`V` 是词表大小。示例的 greedy（贪心）采样返回分数最大的 token ID。 [logits API](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/include/llama.h#L1144-L1157) · [采样读取逻辑](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-sampler.cpp#L939-L962) · [greedy 实现](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-sampler.cpp#L1054-L1061) |

### 实跑 · 两个批次怎样接起来

在 Ubuntu WSL 2 上用 CPU 执行官方示例，模型选用 `stories260K.gguf`，词表大小实测为 `512`。用 GGUF 的固定版本和 SHA-256 核对下载文件。两份临时示例都先显式加载该发布包的动态后端，其中一份额外记录输入位置、logits 和采样 ID。分别限制生成 `1` 和 `2` 个 token，逐字节对比两个程序的标准输出。 [固定版本的 GGUF](https://huggingface.co/ggml-org/models-moved/blob/96f460f9c1e2ca43d0adc1c682b832525a2c0ea3/tinyllamas/stories260K.gguf)

```bash
llama-simple -m stories260K.gguf -n 2 -ngl 0 'Once upon a time'
```

提示词分成 `[1, 403, 407, 261, 378]`，包含开头标记 `1`。下面是 `-n 2` 的实测数据。

| 轮次 | 送入模型的 ID 与位置 | 请求的 logits | greedy 选中的 ID 与文本 |
| --- | --- | --- | --- |
| 首批提示词（prefill） | `[1,403,407,261,378]`，位置 `0…4` | 位置 `4` 的一行 `[1,512]`，最高分 `17.798643` | `432`，`","` |
| 下一轮（decode） | `[432]`，位置 `5` | 位置 `5` 的一行 `[1,512]`，最高分 `18.604521` | `383`，`" there"`，含前导空格 |

`-n 1` 输出 `<s> Once upon a time,`。此时只执行了首批前向。`432` 已经被选中并输出。运行 `-n 2` 时，才在位置 `5` 对 `432` 执行下一次前向，输出 `<s> Once upon a time, there`。两次运行的追踪版和对应的无日志版本输出均逐字节一致。

验证采样时，在前向之后取出最后一行分数，再用 `std::max_element` 找最大值。

```cpp
const float* row = llama_get_logits_ith(ctx, -1);
if (row == nullptr) return 2;
const int width = llama_vocab_n_tokens(vocab);
const auto token_id = std::max_element(row, row + width) - row;
```

追踪程序先检查 `row` 有效，再读取它。`row` 指向第一个分数，`row + width` 指向最后一个分数之后。最大值指针减去 `row` 得到它在词表中的下标。两轮算出的下标 `432`、`383` 都与示例采样结果一致。

### 从生成循环回到输出投影

当时本地的 Tensor 基线回归为 `2/2`。观察到的一行 logits 可以用同样的 Tensor 表示。本页用输出投影把最后一个位置的隐藏状态映射为这类候选分数。

后续每课由导师提供完整的 C++ 实现与测试，完成验证后在本文件写明各文件的作用、关键代码怎样处理数据、实际验证得到什么。到端侧优化现象需要亲手观察时，再选择一个变量做短实验。

## 已完成示例 · Tensor 多维索引

`Tensor::at` 现在可以按坐标读取连续内存中的一个 FP32 元素。对于形状 `[2,3]`、数据 `[1,2,3,4,5,6]`，`at({1,2})` 读到 `6`。词嵌入权重将按 `[词表大小, 隐藏维度]` 存储，读取 `{token_id, feature}` 用的也是同一个坐标换算。

### 各文件的作用

| 文件 | 这一步做什么 |
| --- | --- |
| `tensor.hpp` | 实现 `Tensor::at`。检查坐标，计算一维偏移，再从 `values_` 读取数据 |
| `tensor_storage_test.cpp` | 用已知的小张量比较实际值与预期值，再构造非法坐标检查异常。需要通过这两类检查，测试程序才返回 `0` |
| `CMakeLists.txt` | 注册 `tensor_storage` 测试，CTest 由此找到并运行 `tensor_storage_test` 可执行文件 |

### 跟着代码读一次 `at({1,2})`

先看函数签名。

```cpp
float at(const std::vector<std::size_t>& indices) const
```

| 写法 | 含义 |
| --- | --- |
| `const std::vector<std::size_t>& indices` | 通过只读引用接收坐标 vector。调用者传来已有 vector 时，函数可以直接读它的元素 |
| `at(...) const` | 可以在 `const Tensor` 上调用，函数只读取 Tensor 的状态 |
| 返回 `float` | 把一个元素的值交给调用者。读出的普通 `float` 可在 Tensor 销毁后单独使用 |

对于 `at({1,2})`，`{1,2}` 会构造一个临时坐标 vector，在这次调用期间供函数读取。函数先确认坐标数与 Tensor 的轴数相同，再从左到右检查各轴并累计偏移。每次把已有偏移乘以当前轴的长度，表示跨过前面坐标占用的整组元素，再加上当前轴的坐标。

```cpp
offset = offset * shape_[axis] + indices[axis];
```

| 步骤 | 当前轴长 | 当前坐标 | 新的 `offset` |
| --- | ---: | ---: | ---: |
| 从第 0 轴开始，初值是 0 | 2 | 1 | `0 × 2 + 1 = 1` |
| 进入第 1 轴 | 3 | 2 | `1 × 3 + 2 = 5` |
| `values_.at(5)` | | | 取出值 `6` |

这相当于二维行主序公式 `row * 列数 + col`。多一轴时继续重复同一步。例如 `[2,3,4]` 里的坐标 `[1,1,2]` 对应 `(1 * 3 + 1) * 4 + 2 = 18` 个元素的偏移。测试数据从 `1` 排到 `24`，所以位置 `18` 的预期值是 `19`。构造时已验证形状乘积可以表示，逐轴合法的偏移始终小于张量的元素总数。

### 为什么逐轴检查

如果对 `[2,3]` 直接计算 `[0,3]` 的扁平偏移，会得到 `3`，恰好是下一行 `[1,0]` 的合法位置。`at` 先检查列坐标 `3` 是否小于列数 `3`，在读取前抛出 `std::out_of_range`。同样，有两个轴的张量若只收到一个坐标 `{1}`，会抛出 `std::invalid_argument`。

### 测试如何验收

- **合法值**。读取 `[2,3]` 的首元素、下一行的开头和尾元素，预期分别为 `1`、`4`、`6`。一维和三维用例分别预期 `0.5` 和 `19`。
- **异常**。`rejects_index<std::out_of_range>("column index", weights, {0, 3})` 中，尖括号指定应该捕获的异常类型。函数在 `try` 中读取坐标，`catch` 捕获预期异常时返回 `true`。如果坐标被接受或抛出其他标准异常，函数打印原因并返回 `false`，外层的 `!` 使 `main()` 进入 `return 1` 的失败分支。原来的所有权和非法形状用例也随同运行。
- **CTest**。`tensor_storage` 的名称来自 CMake 的 `add_test`。CTest 运行注册的程序，根据退出码标记结果。

在项目根目录运行。

```bash
cmake --build build/debug &&
ctest --test-dir build/debug --output-on-failure --no-tests=error
```

Ubuntu 实测 `runtime_smoke` 和 `tensor_storage` 共 `2/2` 项通过。在临时副本移除逐轴检查后，测试打印 `accepted invalid column index`，CTest 判为失败。这个结果说明 `[0,3]` 用例能检出只检查扁平偏移时的错误。
