cmake_minimum_required(VERSION 3.16)
project(act_codec VERSION 0.1.0 LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ACT_CODEC_FORCE_SCALAR "Disable SIMD intrinsics and force portable scalar loops" OFF)
option(ACT_CODEC_ENABLE_AVX2 "Enable x86_64 AVX2 SIMD kernels when targeting x86_64" ON)
option(ACT_CODEC_ENABLE_AVX512 "Enable x86_64 AVX-512 SIMD kernels when targeting x86_64" ON)
option(ACT_CODEC_ENABLE_SSSE3 "Enable x86_64 SSSE3 SIMD kernels when AVX2 is disabled" ON)

find_package(Threads REQUIRED)
find_package(ZLIB QUIET)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(LZ4 QUIET IMPORTED_TARGET liblz4)
    pkg_check_modules(ZSTD QUIET IMPORTED_TARGET libzstd)
endif()

set(_act_is_arm64 OFF)
set(_act_is_x86 OFF)
if(CMAKE_OSX_ARCHITECTURES)
    if(CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
        set(_act_is_arm64 ON)
    elseif(CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
        set(_act_is_x86 ON)
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
    set(_act_is_arm64 ON)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
    set(_act_is_x86 ON)
endif()

# Vendored MarcinZukowski/pivco-huffman core (Apache-2.0, PIVCO_FSE=OFF)
set(PIVCO_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/pivco_huffman)
set(PIVCO_CORE_SOURCES
    ${PIVCO_DIR}/src/huffman_table.c
    ${PIVCO_DIR}/src/joint_lengths.c
    ${PIVCO_DIR}/src/pivco_cpu.c
    ${PIVCO_DIR}/src/pivco_huffman.c
    ${PIVCO_DIR}/src/pivco_instrumentation.c
    ${PIVCO_DIR}/src/pivco_prof.c
    ${PIVCO_DIR}/src/shake_lengths.c
    ${PIVCO_DIR}/src/traditional_huffman.c
)

set(PIVCO_COMPILE_DEFS PIVCO_BLOCK_SIZE=65535)
set(PIVCO_TABLE_COMPILES "scalar|SCALAR|base|")
set(PIVCO_AVX2_FLAGS -mavx2 -mbmi2 -msse4.1 -mpopcnt)
set(PIVCO_AVX512_FLAGS -mavx512f -mavx512bw -mavx512vl -mavx512vbmi -mavx512vbmi2
                       -mavx512vpopcntdq -mgfni -mavx512bitalg ${PIVCO_AVX2_FLAGS})

if(NOT ACT_CODEC_FORCE_SCALAR)
    if(_act_is_arm64)
        list(APPEND PIVCO_CORE_SOURCES ${PIVCO_DIR}/src/prims/neon_tables.c)
        list(APPEND PIVCO_COMPILE_DEFS PIVCO_HAS_NEON=1)
        list(APPEND PIVCO_TABLE_COMPILES "neon|NEON|base|")
    elseif(_act_is_x86)
        list(APPEND PIVCO_CORE_SOURCES ${PIVCO_DIR}/src/prims/x86_tables.c)
        list(APPEND PIVCO_COMPILE_DEFS PIVCO_HAS_SSE4=1)
        list(APPEND PIVCO_TABLE_COMPILES "x86|X86|sse4|")
        if(ACT_CODEC_ENABLE_AVX2)
            list(APPEND PIVCO_COMPILE_DEFS PIVCO_BUILT_AVX2=1)
            list(APPEND PIVCO_TABLE_COMPILES "x86_avx2|X86|avx2|PIVCO_HAS_AVX2=1")
        endif()
        if(ACT_CODEC_ENABLE_AVX512)
            include(CheckCCompilerFlag)
            check_c_compiler_flag("-mavx512vbmi2" COMPILER_HAS_AVX512_VBMI2)
            if(COMPILER_HAS_AVX512_VBMI2)
                list(APPEND PIVCO_COMPILE_DEFS PIVCO_HAS_AVX512=1)
                list(APPEND PIVCO_TABLE_COMPILES "avx512|AVX512|avx512|PIVCO_HAS_AVX2=1")
            endif()
        endif()
    endif()
endif()

add_library(pivco_codec_prims OBJECT ${PIVCO_DIR}/src/pivco_huffman_codec.c)
target_include_directories(pivco_codec_prims PRIVATE ${PIVCO_DIR}/include ${PIVCO_DIR}/src)
target_compile_definitions(pivco_codec_prims PRIVATE ${PIVCO_COMPILE_DEFS})

set(PIVCO_CODEC_OBJECTS $<TARGET_OBJECTS:pivco_codec_prims>)
foreach(v ${PIVCO_TABLE_COMPILES})
    string(REPLACE "|" ";" vl "${v}")
    list(GET vl 0 vname)
    list(GET vl 1 vback)
    list(GET vl 2 vtier)
    list(GET vl 3 vdefs)
    string(REPLACE "," ";" vdefs "${vdefs}")
    set(vflags)
    if(vtier STREQUAL "sse4" AND NOT MSVC)
        set(vflags -msse4.1 -mpopcnt)
    elseif(vtier STREQUAL "avx2" AND NOT MSVC)
        set(vflags ${PIVCO_AVX2_FLAGS})
    elseif(vtier STREQUAL "avx512" AND NOT MSVC)
        set(vflags ${PIVCO_AVX512_FLAGS})
    endif()
    add_library(pivco_prims_${vname} OBJECT ${PIVCO_DIR}/src/prims/tables.c)
    target_compile_definitions(pivco_prims_${vname} PRIVATE
        ${PIVCO_COMPILE_DEFS} PIVCO_BACKEND_${vback}=1 ${vdefs})
    target_compile_options(pivco_prims_${vname} PRIVATE ${vflags})
    target_include_directories(pivco_prims_${vname} PRIVATE ${PIVCO_DIR}/include ${PIVCO_DIR}/src)
    list(APPEND PIVCO_CODEC_OBJECTS $<TARGET_OBJECTS:pivco_prims_${vname}>)
endforeach()

add_library(pivco_huffman STATIC
    ${PIVCO_CORE_SOURCES}
    ${PIVCO_CODEC_OBJECTS}
)
target_include_directories(pivco_huffman PUBLIC ${PIVCO_DIR}/include)
target_include_directories(pivco_huffman PRIVATE ${PIVCO_DIR}/src)
target_compile_definitions(pivco_huffman PRIVATE ${PIVCO_COMPILE_DEFS})
if(UNIX AND NOT APPLE)
    target_link_libraries(pivco_huffman PUBLIC m)
endif()
target_link_libraries(pivco_huffman PUBLIC Threads::Threads)

add_library(act_codec STATIC
    src/adacode.cpp
    src/adacode_fp8.cpp
    src/pivco_bf16.cpp
    src/pivco_fp8.cpp
)
target_include_directories(act_codec PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(act_codec PRIVATE
    -Wall -Wextra -Wpedantic
)
if(ACT_CODEC_FORCE_SCALAR)
    target_compile_definitions(act_codec PRIVATE ACT_CODEC_FORCE_SCALAR=1)
else()
    if(_act_is_x86)
        if(MSVC)
            if(ACT_CODEC_ENABLE_AVX2)
                target_compile_options(act_codec PRIVATE /arch:AVX2)
            endif()
        else()
            # Match AdaCode: compile act_codec BF16 split/merge with AVX2.
            # pivco_huffman primitives still runtime-dispatch AVX-512 when built.
            if(ACT_CODEC_ENABLE_AVX2)
                target_compile_options(act_codec PRIVATE -mavx2)
            elseif(ACT_CODEC_ENABLE_SSSE3)
                target_compile_options(act_codec PRIVATE -mssse3)
            endif()
        endif()
    endif()
endif()
target_link_libraries(act_codec PUBLIC Threads::Threads PRIVATE pivco_huffman)

add_executable(test_adacode tests/test_adacode.cpp)
target_link_libraries(test_adacode PRIVATE act_codec)
target_compile_options(test_adacode PRIVATE -Wall -Wextra -Wpedantic)

add_executable(test_pivco_bf16 tests/test_pivco_bf16.cpp)
target_link_libraries(test_pivco_bf16 PRIVATE act_codec)
target_compile_options(test_pivco_bf16 PRIVATE -Wall -Wextra -Wpedantic)

add_executable(adacode_cli bench/adacode_cli.cpp)
target_link_libraries(adacode_cli PRIVATE act_codec)
target_compile_options(adacode_cli PRIVATE -Wall -Wextra -Wpedantic)

add_executable(pivco_bf16_cli bench/pivco_bf16_cli.cpp)
target_link_libraries(pivco_bf16_cli PRIVATE act_codec)
target_compile_options(pivco_bf16_cli PRIVATE -Wall -Wextra -Wpedantic)

add_executable(eval_saved_tensors bench/eval_saved_tensors.cpp)
target_link_libraries(eval_saved_tensors PRIVATE act_codec)
target_compile_options(eval_saved_tensors PRIVATE -Wall -Wextra -Wpedantic)

add_executable(compare_saved_tensors bench/compare_saved_tensors.cpp)
target_link_libraries(compare_saved_tensors PRIVATE act_codec)
target_compile_options(compare_saved_tensors PRIVATE -Wall -Wextra -Wpedantic)

add_executable(bench_adacode bench/bench_adacode.cpp)
target_link_libraries(bench_adacode PRIVATE act_codec)
target_compile_options(bench_adacode PRIVATE -Wall -Wextra -Wpedantic)

add_executable(bench_compare bench/bench_compare.cpp)
target_link_libraries(bench_compare PRIVATE act_codec)
target_compile_options(bench_compare PRIVATE -Wall -Wextra -Wpedantic)
if(ZLIB_FOUND)
    target_link_libraries(bench_compare PRIVATE ZLIB::ZLIB)
    target_compile_definitions(bench_compare PRIVATE ACT_CODEC_HAS_ZLIB=1)
endif()
if(LZ4_FOUND)
    target_link_libraries(bench_compare PRIVATE PkgConfig::LZ4)
    target_compile_definitions(bench_compare PRIVATE ACT_CODEC_HAS_LZ4=1)
endif()
if(ZSTD_FOUND)
    target_link_libraries(bench_compare PRIVATE PkgConfig::ZSTD)
    target_compile_definitions(bench_compare PRIVATE ACT_CODEC_HAS_ZSTD=1)
endif()

enable_testing()
add_test(NAME test_adacode COMMAND test_adacode)
add_test(NAME test_pivco_bf16 COMMAND test_pivco_bf16)

add_executable(bench_pivco_mt_segments bench/bench_pivco_mt_segments.cpp)
target_link_libraries(bench_pivco_mt_segments PRIVATE act_codec)
target_compile_options(bench_pivco_mt_segments PRIVATE -Wall -Wextra -Wpedantic)

add_executable(dump_pivco_baseline bench/dump_pivco_baseline.cpp)
target_link_libraries(dump_pivco_baseline PRIVATE act_codec)
target_compile_options(dump_pivco_baseline PRIVATE -Wall -Wextra -Wpedantic)

add_executable(check_pivco_small bench/check_pivco_small.cpp)
target_link_libraries(check_pivco_small PRIVATE act_codec)
target_compile_options(check_pivco_small PRIVATE -Wall -Wextra -Wpedantic)

add_executable(test_fp8_codecs tests/test_fp8_codecs.cpp)
target_link_libraries(test_fp8_codecs PRIVATE act_codec)
target_compile_options(test_fp8_codecs PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME test_fp8_codecs COMMAND test_fp8_codecs)

add_executable(codec_bench_cli bench/codec_bench_cli.cpp)
target_link_libraries(codec_bench_cli PRIVATE act_codec)
target_compile_options(codec_bench_cli PRIVATE -Wall -Wextra -Wpedantic)

include(cmake/fse.cmake)
