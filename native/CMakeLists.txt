cmake_minimum_required(VERSION 3.16)
project(act_codec VERSION 0.1.0 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ACT_CODEC_FORCE_SCALAR "Disable SIMD intrinsics and force portable scalar loops" OFF)
option(ACT_CODEC_ENABLE_AVX2 "Enable x86_64 AVX2 SIMD kernels when targeting x86_64" ON)
option(ACT_CODEC_ENABLE_SSSE3 "Enable x86_64 SSSE3 SIMD kernels when AVX2 is disabled" ON)
option(ACT_CODEC_ENABLE_MARCH_NATIVE "Enable -mcpu=native/-march=native tuning for local host builds" OFF)

find_package(Threads REQUIRED)
find_package(ZLIB QUIET)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(LZ4 QUIET IMPORTED_TARGET liblz4)
    pkg_check_modules(ZSTD QUIET IMPORTED_TARGET libzstd)
endif()

add_library(act_codec_objects OBJECT
    src/adacode.cpp
    src/adacode_capi.cpp
    src/runtime.cpp
)
set_target_properties(act_codec_objects PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(act_codec_objects PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(act_codec_objects PRIVATE
    -Wall -Wextra -Wpedantic
)
set(_act_is_x86 OFF)
set(_act_is_arm64 OFF)
if(CMAKE_OSX_ARCHITECTURES)
    if(CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
        set(_act_is_x86 ON)
    elseif(CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
        set(_act_is_arm64 ON)
    endif()
else()
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
        set(_act_is_x86 ON)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
        set(_act_is_arm64 ON)
    endif()
endif()

if(ACT_CODEC_FORCE_SCALAR)
    target_compile_definitions(act_codec_objects PRIVATE ACT_CODEC_FORCE_SCALAR=1)
else()
    if(_act_is_x86)
        if(MSVC)
            if(ACT_CODEC_ENABLE_AVX2)
                target_compile_options(act_codec_objects PRIVATE /arch:AVX2)
            endif()
        else()
            if(ACT_CODEC_ENABLE_AVX2)
                target_compile_options(act_codec_objects PRIVATE -mavx2)
            elseif(ACT_CODEC_ENABLE_SSSE3)
                target_compile_options(act_codec_objects PRIVATE -mssse3)
            endif()
        endif()
    endif()
endif()

if(ACT_CODEC_ENABLE_MARCH_NATIVE AND NOT MSVC)
    if(_act_is_arm64)
        target_compile_options(act_codec_objects PRIVATE -mcpu=native)
    elseif(_act_is_x86)
        target_compile_options(act_codec_objects PRIVATE -march=native)
    endif()
endif()

add_library(act_codec STATIC $<TARGET_OBJECTS:act_codec_objects>)
target_include_directories(act_codec PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(act_codec PUBLIC Threads::Threads)

add_library(act_codec_shared SHARED $<TARGET_OBJECTS:act_codec_objects>)
target_include_directories(act_codec_shared PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(act_codec_shared PUBLIC Threads::Threads)
set_target_properties(act_codec_shared PROPERTIES OUTPUT_NAME act_codec)

add_executable(test_adacode tests/test_adacode.cpp)
target_link_libraries(test_adacode PRIVATE act_codec)
target_compile_options(test_adacode PRIVATE -Wall -Wextra -Wpedantic)

add_executable(test_runtime tests/test_runtime.cpp)
target_link_libraries(test_runtime PRIVATE act_codec)
target_compile_options(test_runtime PRIVATE -Wall -Wextra -Wpedantic)

add_executable(adacode_cli bench/adacode_cli.cpp)
target_link_libraries(adacode_cli PRIVATE act_codec)
target_compile_options(adacode_cli PRIVATE -Wall -Wextra -Wpedantic)

add_executable(bench_adacode bench/bench_adacode.cpp)
target_link_libraries(bench_adacode PRIVATE act_codec)
target_compile_options(bench_adacode PRIVATE -Wall -Wextra -Wpedantic)

add_executable(bench_phase0 bench/bench_phase0.cpp)
target_link_libraries(bench_phase0 PRIVATE act_codec)
target_compile_options(bench_phase0 PRIVATE -Wall -Wextra -Wpedantic)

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
add_test(NAME test_runtime COMMAND test_runtime)
