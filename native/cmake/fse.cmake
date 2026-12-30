# Standalone standard FSE (tANS) selection baseline
# Vendored Cyan4973/FiniteStateEntropy v0.9.0 (BSD-2-Clause) with act_ symbol isolation.

set(ACT_FSE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/fse")
set(ACT_FSE_SYMBOLS_H "${ACT_FSE_DIR}/fse_symbols.h")

add_library(act_fse_vendor STATIC
    "${ACT_FSE_DIR}/fse_compress.c"
    "${ACT_FSE_DIR}/fse_decompress.c"
    "${ACT_FSE_DIR}/entropy_common.c"
    "${ACT_FSE_DIR}/hist.c"
)
set_target_properties(act_fse_vendor PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
)
target_include_directories(act_fse_vendor SYSTEM PRIVATE "${ACT_FSE_DIR}")
target_compile_options(act_fse_vendor PRIVATE -include "${ACT_FSE_SYMBOLS_H}")
set_source_files_properties(
    "${ACT_FSE_DIR}/entropy_common.c"
    "${ACT_FSE_DIR}/hist.c"
    PROPERTIES COMPILE_DEFINITIONS "ACT_FSE_RENAME_ERROR=1"
)

target_sources(act_codec PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/fse_codecs.cpp")
set_source_files_properties(
    "${CMAKE_CURRENT_SOURCE_DIR}/src/fse_codecs.cpp"
    PROPERTIES
        COMPILE_DEFINITIONS "ACT_FSE_RENAME_ERROR=1"
        COMPILE_OPTIONS "-isystem;${ACT_FSE_DIR};-include;${ACT_FSE_SYMBOLS_H}"
)
target_link_libraries(act_codec PRIVATE act_fse_vendor)

add_executable(test_fse_codecs tests/test_fse_codecs.cpp)
target_link_libraries(test_fse_codecs PRIVATE act_codec)
target_compile_options(test_fse_codecs PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME test_fse_codecs COMMAND test_fse_codecs)
