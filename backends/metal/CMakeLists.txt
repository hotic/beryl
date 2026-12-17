cmake_minimum_required(VERSION 3.20)
project(beryl_metal LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

add_library(beryl_metal_loader STATIC
    src/bga_loader.cpp
)
target_include_directories(beryl_metal_loader PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/include
)
target_compile_options(beryl_metal_loader PRIVATE -Wall -Wextra)

if(APPLE)
    enable_testing()
    add_executable(metal_bga3_parity tests/metal_bga3_parity.mm)
    target_link_libraries(metal_bga3_parity PRIVATE
        beryl_metal_loader
        "-framework Metal"
        "-framework Foundation"
    )
    target_compile_options(metal_bga3_parity PRIVATE -Wall -Wextra)
    add_test(
        NAME metal_bga3_parity
        COMMAND metal_bga3_parity
            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/beryl_bga.metal
            ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
endif()
