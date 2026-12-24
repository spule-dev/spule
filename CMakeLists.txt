cmake_minimum_required(VERSION 3.24)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" SPULE_VERSION_RAW)
string(STRIP "${SPULE_VERSION_RAW}" SPULE_VERSION)
project(spule VERSION ${SPULE_VERSION} LANGUAGES C CXX)

option(SPULE_CPU_ONLY "Build only ROCm-free CPU unit tests (for CI without ROCm)" OFF)
option(SPULE_BUILD_BENCH "Build standalone spule_core_bench binary" ON)
option(SPULE_BUILD_TESTS "Build unit tests" ON)
set(SPULE_ENABLE_RDMA "AUTO" CACHE STRING "Enable libibverbs RDMA support (AUTO, ON, OFF)")
set_property(CACHE SPULE_ENABLE_RDMA PROPERTY STRINGS AUTO ON OFF)
set(SPULE_RDMA_ROOT "" CACHE PATH "Optional prefix path containing include/infiniband/verbs.h and lib/libibverbs")

# Set target GPU arch before enabling HIP so configuration never probes host GPU.
if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
  set(CMAKE_HIP_ARCHITECTURES gfx1151 CACHE STRING "HIP target architectures")
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(SPULE_CPU_ONLY)
  message(STATUS "spule ${PROJECT_VERSION}: CPU-only test build (HIP disabled)")
  if(SPULE_BUILD_TESTS)
    enable_testing()
    find_package(Threads REQUIRED)

    add_executable(spule_test_fp8_scale tests/cpu/test_fp8_scale.cpp)
    target_include_directories(spule_test_fp8_scale PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
    target_compile_options(spule_test_fp8_scale PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME fp8_scale COMMAND spule_test_fp8_scale)
    set_tests_properties(fp8_scale PROPERTIES LABELS cpu)

    add_executable(spule_test_fused_both_policy tests/cpu/test_fused_both_policy.cpp)
    target_include_directories(spule_test_fused_both_policy PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core/kernels/trellis/src")
    target_compile_options(spule_test_fused_both_policy PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME fused_both_policy COMMAND spule_test_fused_both_policy)
    set_tests_properties(fused_both_policy PROPERTIES LABELS cpu)

    add_executable(spule_test_trellis_rates tests/cpu/test_trellis_rates.cpp)
    target_include_directories(spule_test_trellis_rates PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core/kernels/trellis/src")
    target_compile_options(spule_test_trellis_rates PRIVATE -Wall -Wextra -Wpedantic -Wno-unused-function)
    add_test(NAME trellis_rates COMMAND spule_test_trellis_rates)
    set_tests_properties(trellis_rates PROPERTIES LABELS cpu)

    add_executable(spule_test_snapshot_store
      tests/cpu/test_snapshot_store.cpp
      core/engine/snapshot_store.cpp
    )
    target_include_directories(spule_test_snapshot_store
      PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/core"
        "${CMAKE_CURRENT_SOURCE_DIR}/core/include"
    )
    target_link_libraries(spule_test_snapshot_store PRIVATE Threads::Threads)
    target_compile_options(spule_test_snapshot_store PRIVATE -O2 -Wall -Wextra -Wpedantic)
    add_test(NAME snapshot_store COMMAND spule_test_snapshot_store)
    set_tests_properties(snapshot_store PROPERTIES LABELS cpu)

    add_executable(spule_test_tcp_bootstrap tests/cpu/test_tcp_bootstrap.cpp)
    target_include_directories(spule_test_tcp_bootstrap PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
    target_link_libraries(spule_test_tcp_bootstrap PRIVATE Threads::Threads)
    target_compile_options(spule_test_tcp_bootstrap PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME tcp_bootstrap COMMAND spule_test_tcp_bootstrap)
    set_tests_properties(tcp_bootstrap PROPERTIES LABELS cpu)
  endif()
  return()
endif()

enable_language(HIP)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

find_package(hip CONFIG REQUIRED)

# Resolve ROCm lib directory for RPATH and Rust FFI link metadata.
set(SPULE_ROCM_ROOT "")
if(DEFINED CMAKE_HIP_COMPILER_ROCM_ROOT AND EXISTS "${CMAKE_HIP_COMPILER_ROCM_ROOT}")
  set(SPULE_ROCM_ROOT "${CMAKE_HIP_COMPILER_ROCM_ROOT}")
elseif(DEFINED ENV{ROCM_PATH} AND EXISTS "$ENV{ROCM_PATH}")
  set(SPULE_ROCM_ROOT "$ENV{ROCM_PATH}")
elseif(TARGET hip::host)
  get_target_property(_spule_hip_inc hip::host INTERFACE_INCLUDE_DIRECTORIES)
  if(_spule_hip_inc)
    list(GET _spule_hip_inc 0 _spule_hip_inc0)
    get_filename_component(SPULE_ROCM_ROOT "${_spule_hip_inc0}/.." ABSOLUTE)
  endif()
endif()
if(NOT SPULE_ROCM_ROOT)
  message(FATAL_ERROR "Could not resolve SPULE_ROCM_ROOT from CMAKE_HIP_COMPILER_ROCM_ROOT, ROCM_PATH, or hip::host")
endif()
set(SPULE_ROCM_LIB_DIR "${SPULE_ROCM_ROOT}/lib")

# Optional RDMA / libibverbs detection.
set(SPULE_HAVE_RDMA 0)
set(SPULE_IBVERBS_LIB_DIR "")

if(NOT SPULE_ENABLE_RDMA MATCHES "^(AUTO|ON|OFF)$")
  message(FATAL_ERROR "Invalid SPULE_ENABLE_RDMA='${SPULE_ENABLE_RDMA}' (expected AUTO, ON, or OFF)")
endif()

if(NOT SPULE_ENABLE_RDMA STREQUAL "OFF")
  set(_spule_rdma_hints "")
  if(SPULE_RDMA_ROOT)
    list(APPEND _spule_rdma_hints "${SPULE_RDMA_ROOT}")
  endif()
  find_path(_spule_ibverbs_include_dir
    NAMES infiniband/verbs.h
    HINTS ${_spule_rdma_hints}
    PATH_SUFFIXES include)
  find_library(_spule_ibverbs_library
    NAMES ibverbs
    HINTS ${_spule_rdma_hints}
    PATH_SUFFIXES lib lib/x86_64-linux-gnu)

  if(_spule_ibverbs_include_dir AND _spule_ibverbs_library)
    set(SPULE_HAVE_RDMA 1)
    get_filename_component(SPULE_IBVERBS_LIB_DIR "${_spule_ibverbs_library}" DIRECTORY)
  elseif(SPULE_ENABLE_RDMA STREQUAL "ON")
    message(FATAL_ERROR "SPULE_ENABLE_RDMA=ON but infiniband/verbs.h or libibverbs was not found")
  endif()
endif()

set(_spule_rpath "${SPULE_ROCM_LIB_DIR}")
if(SPULE_HAVE_RDMA AND SPULE_IBVERBS_LIB_DIR AND
   NOT SPULE_IBVERBS_LIB_DIR STREQUAL "/usr/lib/x86_64-linux-gnu" AND
   NOT SPULE_IBVERBS_LIB_DIR STREQUAL "/usr/lib")
  list(APPEND _spule_rpath "${SPULE_IBVERBS_LIB_DIR}")
endif()

message(STATUS "spule HIP arch: ${CMAKE_HIP_ARCHITECTURES}")
message(STATUS "spule ROCm lib dir: ${SPULE_ROCM_LIB_DIR}")
if(SPULE_HAVE_RDMA)
  message(STATUS "spule RDMA (libibverbs): 1 (${_spule_ibverbs_library})")
else()
  message(STATUS "spule RDMA (libibverbs): 0 (disabled)")
endif()

# Cherry-picked Apache-2.0 strix-trellis core runtime (compiled with -ffp-contract=off).
add_library(spule_trellis_obj OBJECT
  core/kernels/trellis/src/api.hip
  core/kernels/trellis/src/backend.hip
  core/kernels/trellis/src/gemm.hip
  core/kernels/trellis/src/wmma_tiled.hip
  core/kernels/trellis/src/gemv.hip
  core/kernels/trellis/src/gemv_lds.hip
  core/kernels/trellis/src/gemv_k2.hip
  core/kernels/trellis/src/gemv_fused.hip
  core/kernels/trellis/src/gemv_output_direct.hip
  core/kernels/trellis/src/gemv_grouped_direct.hip
  core/kernels/trellis/src/gemv_k2_multirow.hip
  core/kernels/trellis/src/wmma_packed.hip
  core/kernels/trellis/src/gemv_fused_both.hip
)
target_include_directories(spule_trellis_obj
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/core/kernels/trellis/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/core/kernels/trellis/src"
)
target_compile_definitions(spule_trellis_obj
  PRIVATE
    STRIX_TRELLIS_DIRECT_DUAL_ISSUE=1
    STRIX_TRELLIS_GROUP_K5_PIPELINE=1
    STRIX_TRELLIS_GROUP_K5_OWNER=1
    STRIX_TRELLIS_DIRECT_PREFETCH=1
    STRIX_TRELLIS_PLAN_FUSED_COMPLETION=1
)
target_compile_options(spule_trellis_obj
  PRIVATE
    -O3 -ffp-contract=off -Wno-unused-command-line-argument
)
target_link_libraries(spule_trellis_obj
  PRIVATE
    hip::host
)

add_library(spule_core STATIC
  $<TARGET_OBJECTS:spule_trellis_obj>
  core/dist/local_comm.cpp
  core/dist/noop_comm.cpp
  core/dist/rdma_comm.cpp
  core/dist/tp_control.cpp
  core/engine/hip_probe.hip
  core/engine/snapshot_store.cpp
  core/engine/spule_api.cpp
  core/kernels/comm_ops.hip
  core/kernels/common_ops.hip
  core/kernels/exl3_embed.hip
  core/kernels/exl3_moe.hip
  core/kernels/exl3_q1s_head.hip
  core/kernels/gdp.hip
  core/kernels/mqa_indexer.hip
  core/kernels/vision_ops.hip
  core/loader/json_lite.cpp
  core/loader/safetensors_mmap.cpp
  core/loader/hf_config.cpp
  core/loader/hf_config_mistral_large5.cpp
  core/loader/model_archive.cpp
  core/loader/model_manifest.cpp
  core/loader/tensor_name_map.cpp
  core/loader/exl3_loader.cpp
  core/loader/expert_bank_packer.cpp
  core/loader/staged_upload.cpp
  core/models/nemochonk_decode.cpp
  core/models/nemochonk_load.cpp
  core/models/nemochonk_mtp.cpp
  core/models/nemochonk_prefill.cpp
  core/models/nemochonk_state.cpp
  core/models/nemochonk_vision.cpp
)
add_library(spule::core ALIAS spule_core)

set_target_properties(spule_core PROPERTIES
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

target_include_directories(spule_core
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/core/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/core"
    "${CMAKE_CURRENT_SOURCE_DIR}/core/kernels/trellis/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/core/kernels/trellis/src"
)

target_compile_definitions(spule_core
  PRIVATE
    SPULE_HAVE_RDMA=${SPULE_HAVE_RDMA}
)

target_compile_options(spule_core
  PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
    $<$<COMPILE_LANGUAGE:HIP>:-O3 -ffp-contract=off -Wno-unused-command-line-argument>
)

target_link_libraries(spule_core
  PUBLIC
    hip::host
)

if(SPULE_HAVE_RDMA)
  target_include_directories(spule_core PRIVATE "${_spule_ibverbs_include_dir}")
  target_link_libraries(spule_core PUBLIC "${_spule_ibverbs_library}")
endif()

if(SPULE_BUILD_BENCH)
  add_executable(spule_core_bench core/bench/main.cpp)
  target_include_directories(spule_core_bench
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/core"
      "${CMAKE_CURRENT_SOURCE_DIR}/core/kernels/trellis/include"
  )
  target_link_libraries(spule_core_bench PRIVATE spule_core)
  target_compile_options(spule_core_bench PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(spule_core_bench PROPERTIES
    BUILD_RPATH "${_spule_rpath}"
  )
endif()

if(SPULE_BUILD_TESTS)
  enable_testing()
  add_executable(spule_test_abi_contract tests/cpu/test_abi_contract.cpp)
  target_link_libraries(spule_test_abi_contract PRIVATE spule_core)
  target_compile_options(spule_test_abi_contract PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(spule_test_abi_contract PROPERTIES
    BUILD_RPATH "${_spule_rpath}"
  )
  add_test(NAME abi_contract COMMAND spule_test_abi_contract)
  set_tests_properties(abi_contract PROPERTIES LABELS cpu)

  find_package(Threads REQUIRED)
  add_executable(spule_test_loader_synthetic tests/cpu/test_loader_synthetic.cpp)
  target_include_directories(spule_test_loader_synthetic
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/core"
      "${CMAKE_CURRENT_SOURCE_DIR}/core/kernels/trellis/include"
  )
  target_link_libraries(spule_test_loader_synthetic PRIVATE spule_core Threads::Threads)
  target_compile_options(spule_test_loader_synthetic PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(spule_test_loader_synthetic PROPERTIES
    BUILD_RPATH "${_spule_rpath}"
  )
  add_test(NAME loader_synthetic COMMAND spule_test_loader_synthetic)
  set_tests_properties(loader_synthetic PROPERTIES LABELS cpu)

  add_executable(spule_test_flash_dialect tests/cpu/test_flash_dialect.cpp)
  target_include_directories(spule_test_flash_dialect
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/core"
      "${CMAKE_CURRENT_SOURCE_DIR}/core/kernels/trellis/include"
  )
  target_link_libraries(spule_test_flash_dialect PRIVATE spule_core)
  target_compile_options(spule_test_flash_dialect PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(spule_test_flash_dialect PROPERTIES
    BUILD_RPATH "${_spule_rpath}"
  )
  add_test(NAME flash_dialect COMMAND spule_test_flash_dialect)
  set_tests_properties(flash_dialect PROPERTIES LABELS cpu)

  add_executable(spule_test_fp8_scale tests/cpu/test_fp8_scale.cpp)
  target_include_directories(spule_test_fp8_scale
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/core"
  )
  target_compile_options(spule_test_fp8_scale PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME fp8_scale COMMAND spule_test_fp8_scale)
  set_tests_properties(fp8_scale PROPERTIES LABELS cpu)

  add_executable(spule_test_fused_both_policy tests/cpu/test_fused_both_policy.cpp)
  target_include_directories(spule_test_fused_both_policy
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/core/kernels/trellis/src"
  )
  target_compile_options(spule_test_fused_both_policy PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME fused_both_policy COMMAND spule_test_fused_both_policy)
  set_tests_properties(fused_both_policy PROPERTIES LABELS cpu)

  # Stage-A parity reference (CPU only; spule_core provides the loader, no HIP call is made).
  find_package(Threads REQUIRED)
  add_executable(spule_flash_reference tests/cpu/flash_reference.cpp)
  target_include_directories(spule_flash_reference
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/core"
      "${CMAKE_CURRENT_SOURCE_DIR}/core/kernels/trellis/src"
  )
  target_link_libraries(spule_flash_reference PRIVATE spule_core Threads::Threads)
  target_compile_options(spule_flash_reference PRIVATE -Wall -Wextra -Wpedantic -march=x86-64-v3 -ffp-contract=off)
  set_target_properties(spule_flash_reference PROPERTIES
    BUILD_RPATH "${_spule_rpath}"
  )
  add_test(NAME flash_reference_selftest COMMAND spule_flash_reference self-test)
  set_tests_properties(flash_reference_selftest PROPERTIES LABELS cpu)

  # EXL3 requantization of the Flash MTP layer (M7.5): CPU reference + bit-exact GPU encoder; a tool, not core.
  add_executable(spule_exl3_quant
    tools/exl3_quant/main.cpp
    tools/exl3_quant/exl3_codec.cpp
    tools/exl3_quant/viterbi_gpu.hip
  )
  target_include_directories(spule_exl3_quant
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/core"
      "${CMAKE_CURRENT_SOURCE_DIR}/core/kernels/trellis/src"
  )
  target_link_libraries(spule_exl3_quant PRIVATE spule_core Threads::Threads)
  target_compile_options(spule_exl3_quant PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -march=x86-64-v3 -ffp-contract=off>
    $<$<COMPILE_LANGUAGE:HIP>:-O3 -ffp-contract=off -Wall -Wextra -Wno-unused-command-line-argument>
  )
  set_target_properties(spule_exl3_quant PROPERTIES
    BUILD_RPATH "${_spule_rpath}"
  )
  add_test(NAME exl3_quant_selftest COMMAND spule_exl3_quant self-test)
  set_tests_properties(exl3_quant_selftest PROPERTIES LABELS cpu)

  add_executable(spule_test_sampling_speculative tests/cpu/test_sampling_speculative.cpp)
  target_include_directories(spule_test_sampling_speculative
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/core"
  )
  target_link_libraries(spule_test_sampling_speculative PRIVATE spule_core)
  target_compile_options(spule_test_sampling_speculative PRIVATE -O3 -Wall -Wextra -Wpedantic)
  set_target_properties(spule_test_sampling_speculative PROPERTIES
    BUILD_RPATH "${_spule_rpath}"
  )
  add_test(NAME sampling_speculative COMMAND spule_test_sampling_speculative)
  set_tests_properties(sampling_speculative PROPERTIES LABELS cpu)

  add_executable(spule_test_trellis_rates tests/cpu/test_trellis_rates.cpp)
  target_include_directories(spule_test_trellis_rates PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core/kernels/trellis/src")
  target_compile_options(spule_test_trellis_rates PRIVATE -Wall -Wextra -Wpedantic -Wno-unused-function)
  add_test(NAME trellis_rates COMMAND spule_test_trellis_rates)
  set_tests_properties(trellis_rates PROPERTIES LABELS cpu)

  add_executable(spule_test_snapshot_store tests/cpu/test_snapshot_store.cpp)
  target_include_directories(spule_test_snapshot_store
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/core"
  )
  target_link_libraries(spule_test_snapshot_store PRIVATE spule_core)
  target_compile_options(spule_test_snapshot_store PRIVATE -O2 -Wall -Wextra -Wpedantic)
  set_target_properties(spule_test_snapshot_store PROPERTIES
    BUILD_RPATH "${_spule_rpath}"
  )
  add_test(NAME snapshot_store COMMAND spule_test_snapshot_store)
  set_tests_properties(snapshot_store PROPERTIES LABELS cpu)

  add_executable(spule_test_tcp_bootstrap tests/cpu/test_tcp_bootstrap.cpp)
  target_include_directories(spule_test_tcp_bootstrap PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core")
  target_link_libraries(spule_test_tcp_bootstrap PRIVATE Threads::Threads)
  target_compile_options(spule_test_tcp_bootstrap PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME tcp_bootstrap COMMAND spule_test_tcp_bootstrap)
  set_tests_properties(tcp_bootstrap PROPERTIES LABELS cpu)

  add_executable(spule_test_vision_scratch tests/cpu/test_vision_scratch.cpp)
  target_include_directories(spule_test_vision_scratch
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/core"
      "${CMAKE_CURRENT_SOURCE_DIR}/core/kernels/trellis/include"
  )
  target_link_libraries(spule_test_vision_scratch PRIVATE spule_core)
  target_compile_options(spule_test_vision_scratch PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(spule_test_vision_scratch PROPERTIES
    BUILD_RPATH "${_spule_rpath}"
  )
  add_test(NAME vision_scratch COMMAND spule_test_vision_scratch)
  set_tests_properties(vision_scratch PROPERTIES LABELS cpu)

  add_executable(spule_test_trellis_parity tests/gpu/test_trellis_parity.hip)
  target_include_directories(spule_test_trellis_parity
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/core"
      "${CMAKE_CURRENT_SOURCE_DIR}/core/kernels/trellis/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/core/kernels/trellis/src"
  )
  target_link_libraries(spule_test_trellis_parity PRIVATE spule_core)
  target_compile_options(spule_test_trellis_parity PRIVATE -O3 -ffp-contract=off -Wno-unused-command-line-argument)
  set_target_properties(spule_test_trellis_parity PROPERTIES
    BUILD_RPATH "${_spule_rpath}"
  )
  add_test(NAME trellis_parity COMMAND spule_test_trellis_parity)
  set_tests_properties(trellis_parity PROPERTIES LABELS gpu TIMEOUT 600)

  add_executable(spule_test_embed_moe_parity tests/gpu/test_embed_moe_parity.hip)
  target_include_directories(spule_test_embed_moe_parity
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/core"
      "${CMAKE_CURRENT_SOURCE_DIR}/core/kernels/trellis/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/core/kernels/trellis/src"
  )
  target_link_libraries(spule_test_embed_moe_parity PRIVATE spule_core)
  target_compile_options(spule_test_embed_moe_parity PRIVATE -O3 -ffp-contract=off -Wno-unused-command-line-argument)
  set_target_properties(spule_test_embed_moe_parity PROPERTIES
    BUILD_RPATH "${_spule_rpath}"
  )
  add_test(NAME embed_moe_parity COMMAND spule_test_embed_moe_parity)
  set_tests_properties(embed_moe_parity PROPERTIES LABELS gpu TIMEOUT 600)

  add_executable(spule_test_nemochonk_ops tests/gpu/test_nemochonk_ops.hip)
  target_include_directories(spule_test_nemochonk_ops
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/core"
      "${CMAKE_CURRENT_SOURCE_DIR}/core/kernels/trellis/include"
  )
  target_link_libraries(spule_test_nemochonk_ops PRIVATE spule_core)
  target_compile_options(spule_test_nemochonk_ops PRIVATE -O3 -ffp-contract=off -Wno-unused-command-line-argument)
  set_target_properties(spule_test_nemochonk_ops PROPERTIES
    BUILD_RPATH "${_spule_rpath}"
  )
  add_test(NAME nemochonk_ops COMMAND spule_test_nemochonk_ops)
  set_tests_properties(nemochonk_ops PROPERTIES LABELS gpu TIMEOUT 600)

  add_executable(spule_test_tp2_parity tests/gpu/test_tp2_parity.hip)
  target_include_directories(spule_test_tp2_parity
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/core"
      "${CMAKE_CURRENT_SOURCE_DIR}/core/kernels/trellis/include"
  )
  target_link_libraries(spule_test_tp2_parity PRIVATE spule_core)
  target_compile_options(spule_test_tp2_parity PRIVATE -O3 -ffp-contract=off -Wno-unused-command-line-argument)
  set_target_properties(spule_test_tp2_parity PROPERTIES
    BUILD_RPATH "${_spule_rpath}"
  )
  add_test(NAME tp2_parity COMMAND spule_test_tp2_parity)
  set_tests_properties(tp2_parity PROPERTIES LABELS gpu TIMEOUT 600)

  add_executable(spule_test_vision_ops tests/gpu/test_vision_ops.hip)
  target_include_directories(spule_test_vision_ops
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/core"
  )
  target_link_libraries(spule_test_vision_ops PRIVATE spule_core)
  target_compile_options(spule_test_vision_ops PRIVATE -O3 -ffp-contract=off -Wno-unused-command-line-argument)
  set_target_properties(spule_test_vision_ops PROPERTIES
    BUILD_RPATH "${_spule_rpath}"
  )
  add_test(NAME vision_ops COMMAND spule_test_vision_ops)
  set_tests_properties(vision_ops PROPERTIES LABELS gpu TIMEOUT 300)

  if(SPULE_HAVE_RDMA)
    add_executable(spule_test_rdma tests/rdma/test_rdma_comm.hip)
    target_include_directories(spule_test_rdma
      PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/core"
    )
    target_link_libraries(spule_test_rdma PRIVATE spule_core)
    target_compile_options(spule_test_rdma PRIVATE -O3 -ffp-contract=off -Wno-unused-command-line-argument)
    set_target_properties(spule_test_rdma PROPERTIES
      BUILD_RPATH "${_spule_rpath}"
    )
  endif()
endif()

# Emit link metadata consumed by app/crates/spule-ffi/build.rs.
file(WRITE "${CMAKE_BINARY_DIR}/spule_link_info.txt"
  "LIB_DIR=${CMAKE_BINARY_DIR}\n"
  "ROCM_LIB_DIR=${SPULE_ROCM_LIB_DIR}\n"
  "HAVE_HIP=1\n"
  "HAVE_RDMA=${SPULE_HAVE_RDMA}\n"
  "IBVERBS_LIB_DIR=${SPULE_IBVERBS_LIB_DIR}\n"
)
