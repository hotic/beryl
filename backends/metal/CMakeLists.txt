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

    option(BERYL_METAL_BUILD_METALLIB "Compile offline beryl_bga.metallib via xcrun metal (requires MetalToolchain)" OFF)
    if(BERYL_METAL_BUILD_METALLIB)
        set(BERYL_METAL_AIR ${CMAKE_CURRENT_BINARY_DIR}/beryl_bga.air)
        set(BERYL_METAL_LIB ${CMAKE_CURRENT_BINARY_DIR}/beryl_bga.metallib)
        add_custom_command(
            OUTPUT ${BERYL_METAL_AIR}
            COMMAND xcrun -sdk macosx metal -std=metal3.1 -fno-fast-math
                -I${CMAKE_CURRENT_SOURCE_DIR}/include
                -c ${CMAKE_CURRENT_SOURCE_DIR}/shaders/beryl_bga.metal
                -o ${BERYL_METAL_AIR}
            DEPENDS
                ${CMAKE_CURRENT_SOURCE_DIR}/include/beryl_metal/bga_abi.h
                ${CMAKE_CURRENT_SOURCE_DIR}/shaders/beryl_bga.metal
            COMMENT "Compiling beryl_bga.metal (safe math, -fno-fast-math)"
        )
        add_custom_command(
            OUTPUT ${BERYL_METAL_LIB}
            COMMAND xcrun -sdk macosx metallib ${BERYL_METAL_AIR} -o ${BERYL_METAL_LIB}
            DEPENDS ${BERYL_METAL_AIR}
            COMMENT "Linking beryl_bga.metallib"
        )
        add_custom_target(beryl_metal_metallib ALL DEPENDS ${BERYL_METAL_LIB})
    endif()

    set(BERYL_EMBEDDED_SHADERS_HPP ${CMAKE_CURRENT_BINARY_DIR}/generated/embedded_shaders.hpp)
    add_custom_command(
        OUTPUT ${BERYL_EMBEDDED_SHADERS_HPP}
        COMMAND ${CMAKE_COMMAND}
            -DABI_HEADER=${CMAKE_CURRENT_SOURCE_DIR}/include/beryl_metal/bga_abi.h
            -DSHADER_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/shaders/beryl_bga.metal
            -DOUTPUT_HEADER=${BERYL_EMBEDDED_SHADERS_HPP}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_shaders.cmake
        DEPENDS
            ${CMAKE_CURRENT_SOURCE_DIR}/include/beryl_metal/bga_abi.h
            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/beryl_bga.metal
            ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_shaders.cmake
        COMMENT "Embedding Beryl Metal MSL 3.1 shaders"
    )

    add_library(beryl_metal_runtime STATIC
        src/metal_runtime.mm
        ${BERYL_EMBEDDED_SHADERS_HPP}
    )
    target_include_directories(beryl_metal_runtime PRIVATE
        ${CMAKE_CURRENT_BINARY_DIR}/generated
    )
    target_link_libraries(beryl_metal_runtime PUBLIC
        beryl_metal_loader
        "-framework Metal"
        "-framework Foundation"
    )
    target_compile_options(beryl_metal_runtime PRIVATE -Wall -Wextra -fobjc-arc)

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

    add_executable(metal_bop_brl_parity tests/metal_bop_brl_parity.mm)
    target_link_libraries(metal_bop_brl_parity PRIVATE
        beryl_metal_runtime
    )
    target_compile_options(metal_bop_brl_parity PRIVATE -Wall -Wextra)
    add_test(
        NAME metal_bop_brl_parity
        COMMAND metal_bop_brl_parity
    )
endif()
