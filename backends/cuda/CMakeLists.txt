cmake_minimum_required(VERSION 3.24)
project(beryl_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

find_package(CUDAToolkit REQUIRED)

add_library(beryl_cuda STATIC
    src/gated_activation.cu
    src/lowrank_adapter.cu
    src/overthink_probe.cu
)

target_include_directories(beryl_cuda PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/include
)
set_target_properties(beryl_cuda PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(CMAKE_CUDA_RUNTIME_LIBRARY STREQUAL "Static")
    target_link_libraries(beryl_cuda PUBLIC CUDA::cudart_static)
else()
    target_link_libraries(beryl_cuda PUBLIC CUDA::cudart)
endif()

target_compile_options(beryl_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;--use_fast_math;-lineinfo>
    $<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra>
)

enable_testing()

foreach(test_name gated_activation_parity lowrank_adapter_parity overthink_probe_parity)
    add_executable(${test_name} tests/${test_name}.cpp)
    target_link_libraries(${test_name} PRIVATE beryl_cuda)
    target_compile_options(${test_name} PRIVATE -O2 -Wall -Wextra)
    add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()
