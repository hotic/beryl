cmake_minimum_required(VERSION 3.20)
project(beryl_llama LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(BERYL_LLAMA_ENABLE_CUDA "Link libberyl_cuda for zero-copy CUDA GPU execution" OFF)

add_library(beryl_ggml STATIC
    src/bga_cpu_ops.cpp
    src/beryl_ggml.cpp
)
target_include_directories(beryl_ggml PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/include
)
if(MSVC)
    target_compile_options(beryl_ggml PRIVATE /O2 /W4 /D_CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(beryl_ggml PRIVATE -O3 -Wall -Wextra)
endif()

if(UNIX AND NOT APPLE)
    target_link_libraries(beryl_ggml PUBLIC dl)
endif()

if(BERYL_LLAMA_ENABLE_CUDA)
    enable_language(CUDA)
    if(NOT TARGET beryl_cuda)
        add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../cuda ${CMAKE_CURRENT_BINARY_DIR}/beryl_cuda_build)
    endif()
    target_compile_definitions(beryl_ggml PRIVATE BERYL_LLAMA_ENABLE_CUDA=1)
    target_link_libraries(beryl_ggml PUBLIC beryl_cuda)
endif()

if(NOT WIN32)
    # Zero-fork LD_PRELOAD (Linux) / DYLD_INSERT_LIBRARIES (macOS) interposer for llama-server, llama-cli, and Ollama.
    add_library(beryl_llama_preload SHARED
        src/beryl_preload.cpp
    )
    target_link_libraries(beryl_llama_preload PRIVATE beryl_ggml)
    target_compile_options(beryl_llama_preload PRIVATE -O3 -Wall -Wextra)
    if(APPLE)
        set_target_properties(beryl_llama_preload PROPERTIES
            LINK_FLAGS "-undefined dynamic_lookup"
        )
    endif()
endif()

enable_testing()
add_executable(test_beryl_ggml tests/test_beryl_ggml.cpp)
target_link_libraries(test_beryl_ggml PRIVATE beryl_ggml)
set_target_properties(test_beryl_ggml PROPERTIES ENABLE_EXPORTS ON)
if(MSVC)
    target_compile_options(test_beryl_ggml PRIVATE /O2 /W4 /D_CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(test_beryl_ggml PRIVATE -O2 -Wall -Wextra)
endif()
add_test(NAME test_beryl_ggml COMMAND test_beryl_ggml)
