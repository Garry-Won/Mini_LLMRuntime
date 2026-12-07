cmake_minimum_required(VERSION 3.20)
project(Mini_LLMRuntime LANGUAGES CXX)

add_library(model_loader STATIC model_loader.cpp)
set_target_properties(model_loader PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

find_library(PCRE2_8_LIBRARY NAMES pcre2-8 libpcre2-8.so.0 REQUIRED)
add_library(smol_tokenizer STATIC tokenizer.cpp)
target_link_libraries(smol_tokenizer PRIVATE "${PCRE2_8_LIBRARY}")
set_target_properties(smol_tokenizer PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

add_executable(tokenizer_probe tokenizer_probe.cpp)
target_link_libraries(tokenizer_probe PRIVATE smol_tokenizer)
set_target_properties(tokenizer_probe PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

add_executable(mini_llm_runtime main.cpp)
target_link_libraries(mini_llm_runtime PRIVATE model_loader smol_tokenizer)
set_target_properties(mini_llm_runtime PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

add_executable(cpu_benchmark cpu_benchmark.cpp)
target_link_libraries(cpu_benchmark PRIVATE model_loader smol_tokenizer)
set_target_properties(cpu_benchmark PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

enable_testing()
add_test(NAME runtime_smoke COMMAND mini_llm_runtime)

add_executable(tensor_storage_test tensor_storage_test.cpp)
set_target_properties(tensor_storage_test PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
add_test(NAME tensor_storage COMMAND tensor_storage_test)

add_executable(linear_test linear_test.cpp)
set_target_properties(linear_test PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
add_test(NAME linear_projection COMMAND linear_test)

add_executable(embedding_test embedding_test.cpp)
set_target_properties(embedding_test PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
add_test(NAME embedding_lookup COMMAND embedding_test)

add_executable(rms_norm_test rms_norm_test.cpp)
set_target_properties(rms_norm_test PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
add_test(NAME rms_normalization COMMAND rms_norm_test)

add_executable(qkv_test qkv_test.cpp)
set_target_properties(qkv_test PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
add_test(NAME qkv_projection COMMAND qkv_test)

add_executable(rope_test rope_test.cpp)
set_target_properties(rope_test PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
add_test(NAME rope_rotation COMMAND rope_test)

add_executable(attention_test attention_test.cpp)
set_target_properties(attention_test PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
add_test(NAME causal_gqa COMMAND attention_test)

add_executable(attention_output_test attention_output_test.cpp)
set_target_properties(attention_output_test PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
add_test(NAME attention_output_residual COMMAND attention_output_test)

add_executable(feed_forward_test feed_forward_test.cpp)
set_target_properties(feed_forward_test PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
add_test(NAME swiglu_feed_forward COMMAND feed_forward_test)

add_executable(transformer_block_test transformer_block_test.cpp)
set_target_properties(transformer_block_test PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
add_test(NAME transformer_block_forward COMMAND transformer_block_test)

add_executable(model_test model_test.cpp)
set_target_properties(model_test PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
add_test(NAME model_forward COMMAND model_test)

add_executable(model_loader_test model_loader_test.cpp)
target_link_libraries(model_loader_test PRIVATE model_loader)
set_target_properties(model_loader_test PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
add_test(NAME model_loading COMMAND model_loader_test)

add_executable(generation_test generation_test.cpp)
set_target_properties(generation_test PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
add_test(NAME greedy_generation COMMAND generation_test)

add_executable(kv_cache_test kv_cache_test.cpp)
target_link_libraries(kv_cache_test PRIVATE model_loader)
set_target_properties(kv_cache_test PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
add_test(NAME single_layer_kv_cache COMMAND kv_cache_test)

add_executable(cached_model_test cached_model_test.cpp)
target_link_libraries(cached_model_test PRIVATE model_loader)
set_target_properties(cached_model_test PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
add_test(NAME cached_model_generation COMMAND cached_model_test)
