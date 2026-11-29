cmake_minimum_required(VERSION 3.16)
project(act_codec VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

add_library(act_codec STATIC
    src/adacode.cpp
)
target_include_directories(act_codec PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(act_codec PRIVATE
    -Wall -Wextra -Wpedantic
)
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

enable_testing()
add_test(NAME test_adacode COMMAND test_adacode)
