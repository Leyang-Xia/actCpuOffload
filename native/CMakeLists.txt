cmake_minimum_required(VERSION 3.16)
project(act_codec VERSION 0.1.0 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ACT_CODEC_FORCE_SCALAR "Disable SIMD intrinsics and force portable scalar loops" OFF)

find_package(Threads REQUIRED)
find_package(ZLIB QUIET)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(LZ4 QUIET IMPORTED_TARGET liblz4)
    pkg_check_modules(ZSTD QUIET IMPORTED_TARGET libzstd)
endif()

add_library(act_codec STATIC
    src/adacode.cpp
)
target_include_directories(act_codec PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(act_codec PRIVATE
    -Wall -Wextra -Wpedantic
)
if(ACT_CODEC_FORCE_SCALAR)
    target_compile_definitions(act_codec PRIVATE ACT_CODEC_FORCE_SCALAR=1)
endif()
target_link_libraries(act_codec PUBLIC Threads::Threads)

add_executable(test_adacode tests/test_adacode.cpp)
target_link_libraries(test_adacode PRIVATE act_codec)
target_compile_options(test_adacode PRIVATE -Wall -Wextra -Wpedantic)

add_executable(adacode_cli bench/adacode_cli.cpp)
target_link_libraries(adacode_cli PRIVATE act_codec)
target_compile_options(adacode_cli PRIVATE -Wall -Wextra -Wpedantic)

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
