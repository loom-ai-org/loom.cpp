# ggml-xdna2: AMD's XDNA 2 NPU (Strix, Strix Halo, Krackan) as a ggml ACCEL backend used WITH the CPU. Built
# and loaded exactly as ggml-vc4 is (see its CMakeLists.txt): a MODULE beside the other backends under
# GGML_BACKEND_DL, linked into `ggml` otherwise, and src/core/backend.cpp loads or registers it.
#
# It needs the amdxdna kernel driver at run time and nothing at build time: no XRT, no AIE compiler. The NPU
# program is prebuilt (kernels/README.md) and embedded in the library.
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" OR MSVC)
    message(FATAL_ERROR "LOOM_GGML_XDNA2 needs x86-64 Linux and GCC or Clang")
endif()

if(NOT CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
endif()

# ggml_add_backend_library names a shared library after these, which are set in ggml's own directory only.
get_directory_property(GGML_VERSION DIRECTORY ${ggml_SOURCE_DIR} DEFINITION GGML_VERSION)
get_directory_property(GGML_VERSION_MAJOR DIRECTORY ${ggml_SOURCE_DIR} DEFINITION GGML_VERSION_MAJOR)
ggml_add_backend_library(ggml-xdna2 ggml-xdna2.cpp)
target_include_directories(ggml-xdna2 PRIVATE ${ggml_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(ggml-xdna2 PRIVATE XDNA2_KERNEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/kernels")
target_link_libraries(ggml-xdna2 PRIVATE ${CMAKE_DL_LIBS})
set_source_files_properties(ggml-xdna2.cpp PROPERTIES OBJECT_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gemm_bfp16_m512.pdi;${CMAKE_CURRENT_SOURCE_DIR}/kernels/gemm_bfp16_m512.insts.bin")
