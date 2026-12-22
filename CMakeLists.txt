cmake_minimum_required(VERSION 3.24)
project(tinyinfer LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Release or Debug" FORCE)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(TINYINFER_SANITIZE "Build with AddressSanitizer and UBSan" OFF)
if(TINYINFER_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=undefined)
  add_link_options(-fsanitize=address,undefined)
endif()

include(FetchContent)
FetchContent_Declare(json
  URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
  URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
  SYSTEM)
FetchContent_Declare(Catch2
  URL https://github.com/catchorg/Catch2/archive/refs/tags/v3.16.1.tar.gz
  URL_HASH SHA256=d16bd1b8b2364918bd472cb216394acb93bde6784890df0d91bccfb3f28d777d
  SYSTEM)
FetchContent_Declare(metal_cpp
  URL https://developer.apple.com/metal/cpp/files/metal-cpp_26.4.zip
  URL_HASH SHA256=4e7587c0f351d782f1f3e7c67c649b40d0ba780c051b2f6729f00ddc61ada28c)
FetchContent_MakeAvailable(json Catch2 metal_cpp)

set(KERNELS_HEADER ${CMAKE_BINARY_DIR}/generated/metal/kernels_source.h)
add_custom_command(OUTPUT ${KERNELS_HEADER}
  COMMAND ${CMAKE_COMMAND} -DINPUT=${CMAKE_SOURCE_DIR}/src/metal/kernels.metal
    -DOUTPUT=${KERNELS_HEADER} -DNAME=kKernelsSource -P ${CMAKE_SOURCE_DIR}/cmake/embed.cmake
  DEPENDS src/metal/kernels.metal cmake/embed.cmake)

add_library(tinyinfer_core
  src/cpu/fast.cpp
  src/cpu/kernels.cpp
  src/cpu/thread_pool.cpp
  src/metal/metal_backend.cpp
  ${KERNELS_HEADER}
  src/model/config.cpp
  src/model/model_file.cpp
  src/model/safetensors.cpp
  src/model/weights.cpp
  src/quant/quantize.cpp
  src/runtime/backend.cpp
  src/runtime/forward.cpp
  src/sampling/sampler.cpp
  src/tokenizer/tokenizer.cpp
  src/tokenizer/unicode.cpp)
target_include_directories(tinyinfer_core PUBLIC src)
target_include_directories(tinyinfer_core PRIVATE ${CMAKE_BINARY_DIR}/generated)
target_include_directories(tinyinfer_core SYSTEM PRIVATE ${metal_cpp_SOURCE_DIR})
target_link_libraries(tinyinfer_core
  PRIVATE nlohmann_json::nlohmann_json "-framework Metal" "-framework Foundation")
target_compile_options(tinyinfer_core PRIVATE -Wall -Wextra)

add_executable(tinyinfer src/main.cpp src/bench.cpp src/evaluate.cpp)
target_link_libraries(tinyinfer PRIVATE tinyinfer_core nlohmann_json::nlohmann_json)
target_compile_options(tinyinfer PRIVATE -Wall -Wextra)

enable_testing()
add_executable(tinyinfer_tests
  tests/test_config.cpp
  tests/test_fast.cpp
  tests/test_forward.cpp
  tests/test_kernels.cpp
  tests/test_metal.cpp
  tests/test_safetensors.cpp
  tests/test_sampler.cpp
  tests/test_tokenizer.cpp
  tests/test_model_files.cpp
  tests/test_quantize.cpp)
target_link_libraries(tinyinfer_tests PRIVATE
  tinyinfer_core nlohmann_json::nlohmann_json Catch2::Catch2WithMain)
target_compile_options(tinyinfer_tests PRIVATE -Wall -Wextra)
target_compile_definitions(tinyinfer_tests PRIVATE TINYINFER_ROOT="${CMAKE_SOURCE_DIR}")
include(Catch)
catch_discover_tests(tinyinfer_tests PROPERTIES SKIP_RETURN_CODE 4)

# Comparison with the HuggingFace dump, one test per stage of the forward pass.
add_executable(compare_reference tests/compare_reference.cpp)
target_link_libraries(compare_reference PRIVATE tinyinfer_core)
target_compile_options(compare_reference PRIVATE -Wall -Wextra)
set(REFERENCE_PROMPTS chat code multilingual short)
set(REFERENCE_DIRS ${CMAKE_SOURCE_DIR}/models/Qwen2.5-0.5B-Instruct
                   ${CMAKE_SOURCE_DIR}/tools/reference/out)
foreach(backend reference cpu metal)
  if(backend STREQUAL metal)
    set(stages logits greedy_replay generate)  # the module stages need the CPU model
  elseif(backend STREQUAL cpu)
    set(stages embed_norm attention mlp stack logits greedy_replay generate)
  else()
    set(stages embed_norm attention mlp stack logits greedy_replay)  # generate: see below
  endif()
  foreach(stage ${stages})
    add_test(NAME "${backend}: ${stage}"
      COMMAND compare_reference ${backend} ${stage} ${REFERENCE_DIRS} ${REFERENCE_PROMPTS})
    set_tests_properties("${backend}: ${stage}" PROPERTIES SKIP_RETURN_CODE 4)
  endforeach()
endforeach()

# Generation with the slow reference code, one test per prompt, so that `ctest -j` runs them side by
# side. The uncached version recomputes everything at every step, to check the KV cache against.
# Skip it with `ctest -LE slow`.
foreach(prompt ${REFERENCE_PROMPTS})
  add_test(NAME "reference: generate ${prompt}"
    COMMAND compare_reference reference generate ${REFERENCE_DIRS} ${prompt})
  set_tests_properties("reference: generate ${prompt}" PROPERTIES SKIP_RETURN_CODE 4)
  add_test(NAME "reference: generate_uncached ${prompt}"
    COMMAND compare_reference reference generate_uncached ${REFERENCE_DIRS} ${prompt})
  set_tests_properties("reference: generate_uncached ${prompt}" PROPERTIES
    SKIP_RETURN_CODE 4 LABELS slow)
endforeach()
