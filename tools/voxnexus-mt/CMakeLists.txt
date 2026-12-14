# voxnexus-mt: C library, CLI and example for encoder-decoder translation models

add_library(voxnexus-mt
            voxnexus-mt.cpp
            voxnexus-mt.h)

set_target_properties(voxnexus-mt PROPERTIES
    VERSION 0.1.3
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
    PUBLIC_HEADER ${CMAKE_CURRENT_SOURCE_DIR}/voxnexus-mt.h)

target_link_libraries     (voxnexus-mt PUBLIC llama PRIVATE ggml ${CMAKE_DL_LIBS})
target_include_directories(voxnexus-mt PUBLIC .)
target_compile_features   (voxnexus-mt PRIVATE cxx_std_17)

if (BUILD_SHARED_LIBS)
    set_target_properties     (voxnexus-mt PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(voxnexus-mt PRIVATE VOXNEXUS_MT_BUILD)
    target_compile_definitions(voxnexus-mt PUBLIC  VOXNEXUS_MT_SHARED)
endif()

install(TARGETS voxnexus-mt LIBRARY PUBLIC_HEADER)

add_executable(voxnexus-mt-cli voxnexus-mt-cli.cpp)
target_link_libraries(voxnexus-mt-cli PRIVATE voxnexus-mt)
target_compile_features(voxnexus-mt-cli PRIVATE cxx_std_17)

if (LLAMA_TOOLS_INSTALL)
    install(TARGETS voxnexus-mt-cli RUNTIME)
endif()

add_executable(voxnexus-mt-simple example/simple.c)
target_link_libraries(voxnexus-mt-simple PRIVATE voxnexus-mt)

add_executable(voxnexus-mt-bench voxnexus-mt-bench.cpp)
target_link_libraries(voxnexus-mt-bench PRIVATE voxnexus-mt)
target_compile_features(voxnexus-mt-bench PRIVATE cxx_std_17)

if (LLAMA_BUILD_TESTS)
    add_executable(test-voxnexus-mt tests/test-voxnexus-mt.cpp)
    target_link_libraries(test-voxnexus-mt PRIVATE voxnexus-mt)
    target_compile_features(test-voxnexus-mt PRIVATE cxx_std_17)

    # the model tests run when VOXNEXUS_MT_TEST_MODEL points to a compatible GGUF
    add_test(NAME test-voxnexus-mt COMMAND test-voxnexus-mt ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
    set_property(TEST test-voxnexus-mt PROPERTY LABELS main)

    add_executable(test-q4_0-repack tests/test-q4_0-repack.cpp)
    target_link_libraries(test-q4_0-repack PRIVATE ggml)
    target_compile_features(test-q4_0-repack PRIVATE cxx_std_17)

    add_test(NAME test-q4_0-repack COMMAND test-q4_0-repack)
    set_property(TEST test-q4_0-repack PROPERTY LABELS main)
endif()
