find_package(Python3 REQUIRED COMPONENTS Interpreter)

# This target deliberately receives no src/, CUDA, artifact, kernel, or target
# include root. It proves that the installed product headers stand alone.
add_executable(ninfer_public_api_test test_public_api.cpp)
target_include_directories(ninfer_public_api_test PRIVATE ${PROJECT_SOURCE_DIR}/include)
add_test(NAME ninfer_public_api_test COMMAND ninfer_public_api_test)

function(ninfer_add_test name)
  cmake_parse_arguments(arg "NEEDS_SOURCE_DIR" "" "SOURCES;LIBRARIES" ${ARGN})
  add_executable(${name} ${arg_SOURCES})
  target_include_directories(${name} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
    ${PROJECT_SOURCE_DIR}/third_party/utf8proc
    ${CUDAToolkit_INCLUDE_DIRS})
  if(arg_LIBRARIES)
    target_link_libraries(${name} PRIVATE ${arg_LIBRARIES})
  else()
    target_link_libraries(${name} PRIVATE ninfer_core)
  endif()
  if(arg_NEEDS_SOURCE_DIR)
    target_compile_definitions(${name} PRIVATE
      NINFER_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
      NINFER_PYTHON_EXECUTABLE="${Python3_EXECUTABLE}")
  endif()
  add_test(NAME ${name} COMMAND ${name})
endfunction()

function(ninfer_add_op_test name)
  ninfer_add_test(${name} ${ARGN})
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${name} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math>
      $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
  endif()
endfunction()

function(ninfer_add_linear_test name source)
  ninfer_add_op_test(${name}
    SOURCES ${source}
            ops/linear/linear_test_common.cpp
    LIBRARIES ninfer_ops)
endfunction()

ninfer_add_op_test(ninfer_ggml_k_test
  SOURCES ops/test_ggml_k.cpp
  LIBRARIES ninfer_ops)

function(ninfer_add_fused_linear_test name source common)
  ninfer_add_op_test(${name}
    SOURCES ${source} ${common}
    LIBRARIES ninfer_ops)
endfunction()

# Artifact framing and model-independent runtime contracts.
ninfer_add_test(ninfer_artifact_reader_test
  SOURCES test_ninfer_artifact_reader.cpp
  LIBRARIES ninfer_artifact)
ninfer_add_test(ninfer_artifact_materialization_test
  SOURCES test_artifact_materialization.cpp
  LIBRARIES ninfer_artifact)
ninfer_add_test(ninfer_v3_artifact_reader_test
  SOURCES test_v3_artifact_reader.cpp
  LIBRARIES ninfer_artifact)
set_tests_properties(ninfer_v3_artifact_reader_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_flash_next_reader_real_test
  SOURCES targets/test_flash_next_reader_real.cpp
  LIBRARIES ninfer_artifact)
set_tests_properties(ninfer_flash_next_reader_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_flash_next_roles_test
  SOURCES targets/qwen3_8_flash_next/test_roles.cpp
  LIBRARIES ninfer_flash_next_package)
add_test(NAME ninfer_flash_next_roles_artifact_test
  COMMAND ninfer_flash_next_roles_test artifact)
set_tests_properties(ninfer_flash_next_roles_artifact_test PROPERTIES SKIP_RETURN_CODE 77)
# Host-only: no artifact, no device. The TP2 shard map of the text roles.
ninfer_add_test(ninfer_flash_next_dflash2_options_test
  SOURCES targets/qwen3_8_flash_next/test_dflash2_options.cpp
  LIBRARIES ninfer_engine)
ninfer_add_test(ninfer_flash_next_dflash2_request_sampling_test
  SOURCES targets/qwen3_8_flash_next/test_dflash2_request_sampling.cpp
  LIBRARIES ninfer_core)
# Minimal-GPU: a synthetic-artifact Program exercises the real request-sampling hand-off from
# ResolvedExecutionOptions through both plan impls into the LaneState used by decode_dflash2.
ninfer_add_test(ninfer_flash_next_dflash2_request_sampling_plan_test
  SOURCES targets/qwen3_8_flash_next/test_dflash2_request_sampling_plan.cpp
  LIBRARIES ninfer_flash_next_package ninfer_engine)
target_link_libraries(ninfer_flash_next_dflash2_request_sampling_plan_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_flash_next_dflash2_request_sampling_plan_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_flash_next_dflash2_load_test
  SOURCES targets/qwen3_8_flash_next/test_dflash2_load.cpp
  LIBRARIES ninfer_flash_next_package)
set_tests_properties(ninfer_flash_next_dflash2_load_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME ninfer_flash_next_dflash2_load_artifact_test
  COMMAND ninfer_flash_next_dflash2_load_test)
set_tests_properties(ninfer_flash_next_dflash2_load_artifact_test PROPERTIES
  SKIP_RETURN_CODE 77
  ENVIRONMENT "NINFER_DFLASH2_ARTIFACT=/home/cmj/models/Qwen3.8-Flash-Next-DFlash2-Infernix/Qwen3.8-Flash-Next-DFlash2-Infernix.infernix")
ninfer_add_test(ninfer_flash_next_dflash2_draft_test
  SOURCES targets/qwen3_8_flash_next/test_dflash2_draft.cpp
  LIBRARIES ninfer_flash_next_package)
target_link_libraries(ninfer_flash_next_dflash2_draft_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_flash_next_dflash2_draft_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME ninfer_flash_next_dflash2_draft_artifact_test
  COMMAND ninfer_flash_next_dflash2_draft_test)
set_tests_properties(ninfer_flash_next_dflash2_draft_artifact_test PROPERTIES
  SKIP_RETURN_CODE 77
  ENVIRONMENT "NINFER_DFLASH2_ARTIFACT=/home/cmj/models/Qwen3.8-Flash-Next-DFlash2-Infernix/Qwen3.8-Flash-Next-DFlash2-Infernix.infernix")
ninfer_add_test(ninfer_flash_next_sharding_test
  SOURCES targets/qwen3_8_flash_next/test_sharding.cpp
  LIBRARIES ninfer_flash_next_package)
ninfer_add_test(ninfer_flash_next_mtp_bindings_test
  SOURCES targets/qwen3_8_flash_next/test_mtp_bindings.cpp
  LIBRARIES ninfer_flash_next_package)
set_tests_properties(ninfer_flash_next_mtp_bindings_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME ninfer_flash_next_mtp_bindings_artifact_test
  COMMAND ninfer_flash_next_mtp_bindings_test)
set_tests_properties(ninfer_flash_next_mtp_bindings_artifact_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_flash_next_mtp_draft_test
  SOURCES targets/qwen3_8_flash_next/test_mtp_draft.cpp
  LIBRARIES ninfer_flash_next_package)
set_tests_properties(ninfer_flash_next_mtp_draft_test PROPERTIES SKIP_RETURN_CODE 77)
target_link_libraries(ninfer_flash_next_mtp_draft_test PRIVATE CUDA::cudart)
add_test(NAME ninfer_flash_next_mtp_draft_artifact_test
  COMMAND ninfer_flash_next_mtp_draft_test)
set_tests_properties(ninfer_flash_next_mtp_draft_artifact_test PROPERTIES
  SKIP_RETURN_CODE 77
  ENVIRONMENT "NINFER_FLASH_NEXT_ARTIFACT=/home/cmj/models/Qwen3.8-Flash-Next-NInfer/qwen3_8_flash_next.ninfer;NINFER_MTP_HIDDEN=${CMAKE_SOURCE_DIR}/.superpowers/sdd/2026-11-16-flash-next-m3-mtp/assets/mtp_hidden_8tok.f16")
ninfer_add_test(ninfer_flash_next_mtp_expert_oracle_test
  SOURCES targets/qwen3_8_flash_next/test_mtp_expert_oracle.cpp
  LIBRARIES ninfer_flash_next_package)
set_tests_properties(ninfer_flash_next_mtp_expert_oracle_test PROPERTIES SKIP_RETURN_CODE 77)
target_link_libraries(ninfer_flash_next_mtp_expert_oracle_test PRIVATE CUDA::cudart)

ninfer_add_test(ninfer_flash_next_mtp_draft_confidence_test
  SOURCES targets/qwen3_8_flash_next/test_mtp_draft_confidence.cpp
  LIBRARIES ninfer_flash_next_package)
target_link_libraries(ninfer_flash_next_mtp_draft_confidence_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_flash_next_mtp_draft_confidence_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME ninfer_flash_next_mtp_draft_confidence_artifact_test
  COMMAND ninfer_flash_next_mtp_draft_confidence_test)
set_tests_properties(ninfer_flash_next_mtp_draft_confidence_artifact_test PROPERTIES
  SKIP_RETURN_CODE 77
  ENVIRONMENT "NINFER_FLASH_NEXT_ARTIFACT=/home/cmj/models/Qwen3.8-Flash-Next-NInfer/qwen3_8_flash_next.ninfer;NINFER_MTP_HIDDEN=${CMAKE_SOURCE_DIR}/.superpowers/sdd/2026-11-16-flash-next-m3-mtp/assets/mtp_hidden_8tok.f16")
ninfer_add_test(ninfer_flash_next_mtp_chain_test
  SOURCES targets/qwen3_8_flash_next/test_mtp_chain.cpp
  LIBRARIES ninfer_flash_next_package)
set_tests_properties(ninfer_flash_next_mtp_chain_test PROPERTIES SKIP_RETURN_CODE 77)
target_link_libraries(ninfer_flash_next_mtp_chain_test PRIVATE CUDA::cudart)
add_test(NAME ninfer_flash_next_mtp_chain_artifact_test
  COMMAND ninfer_flash_next_mtp_chain_test)
set_tests_properties(ninfer_flash_next_mtp_chain_artifact_test PROPERTIES
  SKIP_RETURN_CODE 77
  ENVIRONMENT "NINFER_FLASH_NEXT_ARTIFACT=/home/cmj/models/Qwen3.8-Flash-Next-NInfer/qwen3_8_flash_next.ninfer;NINFER_MTP_HIDDEN=${CMAKE_SOURCE_DIR}/.superpowers/sdd/2026-11-16-flash-next-m3-mtp/assets/mtp_hidden_8tok.f16")
ninfer_add_test(ninfer_flash_next_mtp_greedy_equivalence_test
  SOURCES targets/qwen3_8_flash_next/test_mtp_greedy_equivalence.cpp
  LIBRARIES ninfer_engine ninfer_flash_next_package)
set_tests_properties(ninfer_flash_next_mtp_greedy_equivalence_test PROPERTIES SKIP_RETURN_CODE 77)
target_link_libraries(ninfer_flash_next_mtp_greedy_equivalence_test PRIVATE CUDA::cudart)
add_test(NAME ninfer_flash_next_mtp_greedy_equivalence_artifact_test
  COMMAND ninfer_flash_next_mtp_greedy_equivalence_test)
set_tests_properties(ninfer_flash_next_mtp_greedy_equivalence_artifact_test PROPERTIES
  SKIP_RETURN_CODE 77
  ENVIRONMENT "NINFER_FLASH_NEXT_ARTIFACT=/home/cmj/models/Qwen3.8-Flash-Next-NInfer/qwen3_8_flash_next.ninfer;NINFER_MTP_HIDDEN=${CMAKE_SOURCE_DIR}/.superpowers/sdd/2026-11-16-flash-next-m3-mtp/assets/mtp_hidden_8tok.f16")
ninfer_add_test(ninfer_flash_next_load_plan_test
  SOURCES targets/qwen3_8_flash_next/test_load_plan.cpp
  LIBRARIES ninfer_flash_next_package)
add_test(NAME ninfer_flash_next_load_plan_artifact_test
  COMMAND ninfer_flash_next_load_plan_test artifact)
set_tests_properties(ninfer_flash_next_load_plan_artifact_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_flash_next_sharded_bindings_test
  SOURCES targets/qwen3_8_flash_next/test_sharded_bindings.cpp
  LIBRARIES ninfer_flash_next_package)
target_link_libraries(ninfer_flash_next_sharded_bindings_test PRIVATE CUDA::cudart)
add_test(NAME ninfer_flash_next_sharded_bindings_artifact_test
  COMMAND ninfer_flash_next_sharded_bindings_test artifact)
set_tests_properties(ninfer_flash_next_sharded_bindings_artifact_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME ninfer_flash_next_sharded_bindings_views_test
  COMMAND ninfer_flash_next_sharded_bindings_test views)
set_tests_properties(ninfer_flash_next_sharded_bindings_views_test PROPERTIES SKIP_RETURN_CODE 77)
# Host-only framework oracle for the upstream ExpertDelivery port: spin-pool dispatch/barrier,
# ExpertSplit's fitted share and ExpertDelivery's blob/alias admission checks. No device, artifact
# or family integration is needed.
ninfer_add_test(ninfer_expert_delivery_framework_test
  SOURCES test_expert_delivery_framework.cpp
  LIBRARIES ninfer_core)
target_link_libraries(ninfer_expert_delivery_framework_test PRIVATE CUDA::cuda_driver)
# Verbatim port of upstream tests/test_expert_delivery.cu with a fork-local cpu.balance case.
# Needs a device; SKIP_RETURN_CODE 77 matches the upstream main()'s no-device exit.
ninfer_add_test(ninfer_expert_delivery_test
  SOURCES test_expert_delivery.cu
  LIBRARIES ninfer_core)
target_link_libraries(ninfer_expert_delivery_test PRIVATE CUDA::cudart CUDA::cuda_driver)
set_tests_properties(ninfer_expert_delivery_test PROPERTIES SKIP_RETURN_CODE 77)
# F2: the family adapter computes the same NVFP4 products as the committed CPU Op and merges them
# in route-slot FP32 order. Host-only; no artifact or device.
ninfer_add_test(ninfer_nvfp4_expert_cpu_products_test
  SOURCES targets/qwen3_8_flash_next/test_nvfp4_expert_cpu_products.cpp
  LIBRARIES ninfer_flash_next_package ninfer_core)
target_link_libraries(ninfer_nvfp4_expert_cpu_products_test PRIVATE CUDA::cuda_driver)
# F2 integration: GPU slot bank + copy engine + CPU products through the real ExpertDelivery, with
# a route-slot FP32 merge oracle and a narrow-call A/B. Needs a device.
ninfer_add_test(ninfer_nvfp4_expert_delivery_three_way_test
  SOURCES targets/qwen3_8_flash_next/test_nvfp4_expert_delivery_three_way.cpp
  LIBRARIES ninfer_flash_next_package ninfer_ops ninfer_core)
target_link_libraries(ninfer_nvfp4_expert_delivery_three_way_test PRIVATE CUDA::cudart CUDA::cuda_driver)
set_tests_properties(ninfer_nvfp4_expert_delivery_three_way_test PROPERTIES SKIP_RETURN_CODE 77)

# Upstream ExpertTier policy oracle plus this fork's artifact byte oracle.
ninfer_add_test(ninfer_expert_tier_test
  SOURCES test_expert_tier.cpp
  LIBRARIES ninfer_flash_next_package)
target_link_libraries(ninfer_expert_tier_test PRIVATE CUDA::cudart)
add_test(NAME ninfer_expert_tier_artifact_test COMMAND ninfer_expert_tier_test artifact)
set_tests_properties(ninfer_expert_tier_artifact_test PROPERTIES SKIP_RETURN_CODE 77)

# Host-only budget math and hot-to-cold order for the background page-cache prewarmer.
ninfer_add_test(ninfer_flash_next_page_cache_prewarm_test
  SOURCES targets/qwen3_8_flash_next/test_page_cache_prewarm.cpp
  LIBRARIES ninfer_flash_next_package)
target_link_libraries(ninfer_flash_next_page_cache_prewarm_test PRIVATE CUDA::cudart)
# Host-only planning layer of the per-rank expert residency cache; the device layer is gated.
ninfer_add_test(ninfer_flash_next_expert_cache_test
  SOURCES targets/qwen3_8_flash_next/test_expert_cache.cpp
  LIBRARIES ninfer_flash_next_package)
target_link_libraries(ninfer_flash_next_expert_cache_test PRIVATE CUDA::cudart)
add_test(NAME ninfer_flash_next_expert_cache_artifact_test
  COMMAND ninfer_flash_next_expert_cache_test artifact)
set_tests_properties(ninfer_flash_next_expert_cache_artifact_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME ninfer_flash_next_expert_cache_device_test
  COMMAND ninfer_flash_next_expert_cache_test device)
set_tests_properties(ninfer_flash_next_expert_cache_device_test PROPERTIES SKIP_RETURN_CODE 77)
# Stage B: independent storage-layout byte oracle for device/disk/host expert pair sources.
ninfer_add_test(ninfer_flash_next_expert_residency_test
  SOURCES targets/qwen3_8_flash_next/test_expert_residency.cpp
  LIBRARIES ninfer_flash_next_package)
target_link_libraries(ninfer_flash_next_expert_residency_test PRIVATE CUDA::cudart)
add_test(NAME ninfer_flash_next_expert_residency_artifact_test
  COMMAND ninfer_flash_next_expert_residency_test artifact)
set_tests_properties(ninfer_flash_next_expert_residency_artifact_test PROPERTIES SKIP_RETURN_CODE 77
  ENVIRONMENT "NINFER_FLASH_NEXT_ARTIFACT=/home/cmj/models/Qwen3.8-Flash-Next-NInfer/qwen3_8_flash_next.ninfer")
ninfer_add_test(ninfer_flash_next_text_forward_test
  SOURCES targets/qwen3_8_flash_next/test_text_forward.cpp
  LIBRARIES ninfer_flash_next_package)
target_link_libraries(ninfer_flash_next_text_forward_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_flash_next_text_forward_test PROPERTIES SKIP_RETURN_CODE 77)
# Minimal-GPU: active KV host-tier TextState construction (logical/device split, per-layer caches,
# distinct token/index tables, reset clears state/pins). No full model or long-context forward.
ninfer_add_test(ninfer_flash_next_text_state_host_tier_test
  SOURCES targets/qwen3_8_flash_next/test_text_state_host_tier.cpp
  LIBRARIES ninfer_flash_next_package)
target_link_libraries(ninfer_flash_next_text_state_host_tier_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_flash_next_text_state_host_tier_test PROPERTIES SKIP_RETURN_CODE 77)
# Minimal-GPU: INT8-G64 QSA TextState full-device layout, reset, byte accounting, the INT8 capacity
# curve split, and the construction rejection of speculative/prefix paths.
ninfer_add_test(ninfer_flash_next_text_state_int8_test
  SOURCES targets/qwen3_8_flash_next/test_text_state_int8.cpp
  LIBRARIES ninfer_flash_next_package)
target_link_libraries(ninfer_flash_next_text_state_int8_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_flash_next_text_state_int8_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME ninfer_flash_next_plan_load_forward_test
  COMMAND ninfer_flash_next_text_forward_test)
set_tests_properties(ninfer_flash_next_plan_load_forward_test PROPERTIES
  SKIP_RETURN_CODE 77
  ENVIRONMENT "NINFER_FLASH_NEXT_PLAN_LOAD=1")



ninfer_add_test(ninfer_flash_next_mtp_state_test
  SOURCES targets/qwen3_8_flash_next/test_mtp_state.cpp
  LIBRARIES ninfer_flash_next_package)
target_link_libraries(ninfer_flash_next_mtp_state_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_flash_next_mtp_state_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME ninfer_flash_next_mtp_state_artifact_test
  COMMAND ninfer_flash_next_mtp_state_test)
set_tests_properties(ninfer_flash_next_mtp_state_artifact_test PROPERTIES
  SKIP_RETURN_CODE 77
  ENVIRONMENT "NINFER_FLASH_NEXT_ARTIFACT=/home/cmj/models/Qwen3.8-Flash-Next-NInfer/qwen3_8_flash_next.ninfer")

ninfer_add_test(ninfer_flash_next_gdn_replay_storage_test
  SOURCES targets/qwen3_8_flash_next/test_gdn_replay_storage.cpp
  LIBRARIES ninfer_flash_next_package)
target_link_libraries(ninfer_flash_next_gdn_replay_storage_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_flash_next_gdn_replay_storage_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME ninfer_flash_next_gdn_replay_storage_artifact_test
  COMMAND ninfer_flash_next_gdn_replay_storage_test)
set_tests_properties(ninfer_flash_next_gdn_replay_storage_artifact_test PROPERTIES
  SKIP_RETURN_CODE 77
  ENVIRONMENT "NINFER_FLASH_NEXT_ARTIFACT=/home/cmj/models/Qwen3.8-Flash-Next-NInfer/qwen3_8_flash_next.ninfer")

ninfer_add_test(ninfer_flash_next_mtp_fold_commit_test
  SOURCES targets/qwen3_8_flash_next/test_mtp_fold_commit.cpp
  LIBRARIES ninfer_engine ninfer_flash_next_package)
target_link_libraries(ninfer_flash_next_mtp_fold_commit_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_flash_next_mtp_fold_commit_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME ninfer_flash_next_mtp_fold_commit_artifact_test
  COMMAND ninfer_flash_next_mtp_fold_commit_test)
set_tests_properties(ninfer_flash_next_mtp_fold_commit_artifact_test PROPERTIES
  SKIP_RETURN_CODE 77
  ENVIRONMENT "NINFER_FLASH_NEXT_ARTIFACT=/home/cmj/models/Qwen3.8-Flash-Next-NInfer/qwen3_8_flash_next.ninfer")

ninfer_add_test(ninfer_flash_next_acceptance_sink_diag_test
  SOURCES targets/qwen3_8_flash_next/test_mtp_acceptance_sink_diag.cpp
  LIBRARIES ninfer_flash_next_package)
target_link_libraries(ninfer_flash_next_acceptance_sink_diag_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_flash_next_acceptance_sink_diag_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME ninfer_flash_next_acceptance_sink_diag_artifact_test
  COMMAND ninfer_flash_next_acceptance_sink_diag_test)
set_tests_properties(ninfer_flash_next_acceptance_sink_diag_artifact_test PROPERTIES
  SKIP_RETURN_CODE 77
  ENVIRONMENT "NINFER_FLASH_NEXT_ARTIFACT=/home/cmj/models/Qwen3.8-Flash-Next-NInfer/qwen3_8_flash_next.ninfer")

ninfer_add_test(ninfer_flash_next_mtp_verify_test
  SOURCES targets/qwen3_8_flash_next/test_mtp_verify.cpp
  LIBRARIES ninfer_flash_next_package)
target_link_libraries(ninfer_flash_next_mtp_verify_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_flash_next_mtp_verify_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME ninfer_flash_next_mtp_verify_artifact_test
  COMMAND ninfer_flash_next_mtp_verify_test)
set_tests_properties(ninfer_flash_next_mtp_verify_artifact_test PROPERTIES
  SKIP_RETURN_CODE 77
  ENVIRONMENT "NINFER_FLASH_NEXT_ARTIFACT=/home/cmj/models/Qwen3.8-Flash-Next-NInfer/qwen3_8_flash_next.ninfer")

ninfer_add_test(ninfer_flash_next_full_model_test
  SOURCES targets/qwen3_8_flash_next/test_full_model.cpp
  LIBRARIES ninfer_flash_next_package)
target_link_libraries(ninfer_flash_next_full_model_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_flash_next_full_model_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_flash_next_ple_prefetch_test
  SOURCES targets/qwen3_8_flash_next/test_ple_prefetch.cpp
  LIBRARIES ninfer_flash_next_package)
target_link_libraries(ninfer_flash_next_ple_prefetch_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_flash_next_ple_prefetch_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_flash_next_program_lifecycle_test
  SOURCES targets/qwen3_8_flash_next/test_program_lifecycle.cpp
  LIBRARIES ninfer_flash_next_package)
target_link_libraries(ninfer_flash_next_program_lifecycle_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_flash_next_program_lifecycle_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_flash_next_tp2_equivalence_test
  SOURCES targets/qwen3_8_flash_next/test_tp2_equivalence.cpp
  LIBRARIES ninfer_flash_next_package)
target_link_libraries(ninfer_flash_next_tp2_equivalence_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_flash_next_tp2_equivalence_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_flash_next_engine_route_test
  SOURCES targets/qwen3_8_flash_next/test_engine_route.cpp
          ${PROJECT_SOURCE_DIR}/apps/cli/options.cpp
  LIBRARIES ninfer_engine)
target_include_directories(ninfer_flash_next_engine_route_test PRIVATE
  ${PROJECT_SOURCE_DIR}/apps/cli)
target_link_libraries(ninfer_flash_next_engine_route_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_flash_next_engine_route_test PROPERTIES SKIP_RETURN_CODE 77)

# Public-Engine probe and speed driver for the full-model measurements. It is a re-runnable host
# tool rather than a ctest case: the quality probe is launched by the reference parity script and
# the speed cases by tools/bench/run_flash_next_bench.py.
add_executable(ninfer_flash_next_engine_bench
  ${PROJECT_SOURCE_DIR}/tools/bench/flash_next_engine_bench.cpp)
target_include_directories(ninfer_flash_next_engine_bench PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party
  ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(ninfer_flash_next_engine_bench PRIVATE ninfer_engine CUDA::cudart)

# Startup prewarm evidence tool: runs the production planner/worker over the real artifact and
# samples mincore residency. Re-runnable host tool, not a ctest case.
add_executable(ninfer_flash_next_prewarm_probe
  ${PROJECT_SOURCE_DIR}/tools/bench/flash_next_prewarm_probe.cpp)
target_include_directories(ninfer_flash_next_prewarm_probe PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party
  ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(ninfer_flash_next_prewarm_probe PRIVATE ninfer_flash_next_package CUDA::cudart)

add_executable(ninfer_flash_next_text_nll
  ${PROJECT_SOURCE_DIR}/tools/bench/flash_next_text_nll.cpp)
target_include_directories(ninfer_flash_next_text_nll PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party
  ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(ninfer_flash_next_text_nll PRIVATE ninfer_flash_next_package CUDA::cudart)

add_executable(ninfer_flash_next_graph_profile
  ${PROJECT_SOURCE_DIR}/tools/bench/flash_next_graph_profile.cpp)
target_include_directories(ninfer_flash_next_graph_profile PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party
  ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(ninfer_flash_next_graph_profile PRIVATE ninfer_flash_next_package CUDA::cudart)

add_executable(ninfer_flash_next_phase_profile
  ${PROJECT_SOURCE_DIR}/tools/bench/flash_next_phase_profile.cpp)
target_include_directories(ninfer_flash_next_phase_profile PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party
  ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(ninfer_flash_next_phase_profile PRIVATE ninfer_flash_next_package CUDA::cudart)

add_executable(ninfer_flash_next_op_profile
  ${PROJECT_SOURCE_DIR}/tools/bench/flash_next_op_profile.cpp)
target_include_directories(ninfer_flash_next_op_profile PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party
  ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(ninfer_flash_next_op_profile PRIVATE ninfer_flash_next_package CUDA::cudart)

add_executable(ninfer_flash_next_draft_step_profile
  ${PROJECT_SOURCE_DIR}/tools/bench/draft_step_profile.cpp)
target_include_directories(ninfer_flash_next_draft_step_profile PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party
  ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(ninfer_flash_next_draft_step_profile PRIVATE ninfer_flash_next_package CUDA::cudart)

# FP64-oracle test for the fused Flash-Next GDN qkvz W8 decode launcher.
ninfer_add_test(ninfer_flash_next_gdn_qkvz_decode_test
  SOURCES ops/test_flash_next_gdn_qkvz_decode.cpp
  LIBRARIES ninfer_ops)
set_tests_properties(ninfer_flash_next_gdn_qkvz_decode_test PROPERTIES SKIP_RETURN_CODE 77)
# Host-only: no artifact, no device. Byte-level TP2 shard slice geometry per storage layout.
ninfer_add_test(ninfer_tensor_slice_test
  SOURCES test_tensor_slice.cpp
  LIBRARIES ninfer_artifact)
ninfer_add_test(ninfer_media_decode_test
  SOURCES test_media_decode.cpp
  LIBRARIES ninfer_media_decode)
ninfer_add_test(ninfer_device_test       SOURCES test_device.cpp)
ninfer_add_test(ninfer_decode_graph_test SOURCES test_decode_graph.cpp)
ninfer_add_test(ninfer_tensor_test       SOURCES test_tensor.cpp)
ninfer_add_test(ninfer_arena_test        SOURCES test_arena.cpp)
ninfer_add_test(ninfer_request_memory_test SOURCES test_request_memory.cpp)
ninfer_add_test(ninfer_admission_policy_test SOURCES test_admission_policy.cpp)
ninfer_add_test(ninfer_engine_router_test SOURCES test_engine_router.cpp)
# Host-only: no artifact, no device, no Engine construction. The global admission queue, the
# lane+KV permit, the queue-full path and the permit timeout, driven through scripted instance views.
ninfer_add_test(ninfer_engine_pool_test
  SOURCES test_engine_pool.cpp
  LIBRARIES ninfer_engine)
ninfer_add_test(ninfer_kv_capacity_test SOURCES test_kv_capacity.cpp)
ninfer_add_test(ninfer_prefix_cache_index_test SOURCES test_prefix_cache_index.cpp)
ninfer_add_test(ninfer_prefix_cache_host_test SOURCES test_prefix_cache_host.cpp)
ninfer_add_test(ninfer_shared_host_tier_test SOURCES test_shared_host_tier.cpp)
# Host-only: no artifact, no device, no Engine construction. tp2 per-device KV pool sizing (4.1).
ninfer_add_test(ninfer_kv_capacity_tp2_test SOURCES test_kv_capacity_tp2.cpp)
# Host-only: pure KV device-extent guard (M2 Task 3 acceptance error).
ninfer_add_test(ninfer_kv_device_extent_test
  SOURCES targets/qwen3_8_flash_next/test_kv_device_extent.cpp)
ninfer_add_test(ninfer_sampling_defaults_test
  SOURCES test_sampling_defaults.cpp
  LIBRARIES ninfer_engine)
target_include_directories(ninfer_sampling_defaults_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_35b_a3b/export)
ninfer_add_test(ninfer_kv_cache_test
  SOURCES test_kv_cache.cpp
  LIBRARIES ninfer_core)
ninfer_add_test(ninfer_paged_kv_host_tier_test
  SOURCES test_paged_kv_host_tier.cpp
  LIBRARIES ninfer_core)
ninfer_add_test(ninfer_state_store_test
  SOURCES test_state_store.cpp
  LIBRARIES ninfer_core)
ninfer_add_test(ninfer_gdn_replay_records_test
  SOURCES test_gdn_replay_records.cpp
  LIBRARIES ninfer_core)
set_tests_properties(
  ninfer_artifact_materialization_test
  ninfer_device_test
  ninfer_decode_graph_test
  ninfer_arena_test
  ninfer_request_memory_test
  ninfer_kv_cache_test
  ninfer_paged_kv_host_tier_test
  ninfer_state_store_test
  PROPERTIES SKIP_RETURN_CODE 77)
# Family frontend and one opt-in real-artifact prefix/MTP integration test.
ninfer_add_test(ninfer_qwen3_6_frontend_test
  SOURCES targets/qwen3_6/test_frontend.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_core)
target_include_directories(ninfer_qwen3_6_frontend_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl)
set_tests_properties(ninfer_qwen3_6_frontend_test PROPERTIES SKIP_RETURN_CODE 77)
# Flash-Next chat-template input, checked against an independent Jinja2 + HF tokenizers fixture.
ninfer_add_test(ninfer_qwen4_exp_frontend_test
  SOURCES targets/qwen4_exp/test_frontend.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_flash_next_package ninfer_engine ninfer_core)
target_include_directories(ninfer_qwen4_exp_frontend_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen4_exp/export)
set_tests_properties(ninfer_qwen4_exp_frontend_test PROPERTIES SKIP_RETURN_CODE 77)
# Minimal-GPU: the ordinary-route device sampling record and its penalty counters. The sampler
# itself is covered by tests/ops/test_sampling.cpp; this protects the target's publish/reset
# hand-off and the greedy bit-identity claim.
ninfer_add_test(ninfer_qwen4_exp_sampling_state_test
  SOURCES targets/qwen4_exp/test_sampling_state.cpp
  LIBRARIES ninfer_ops)
target_link_libraries(ninfer_qwen4_exp_sampling_state_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen4_exp_sampling_state_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen4_exp_prefix_publish_test
  SOURCES targets/qwen4_exp/test_prefix_publish.cpp)
# Real-artifact Engine-level gate for F1: warm a 128-token prefill through the public Engine, then
# read the published host manifest and probe it. Opt-in like the other flash-next Engine tests.
ninfer_add_test(ninfer_qwen4_exp_prefix_publish_real_test
  SOURCES targets/qwen4_exp/test_prefix_publish_integration.cpp
  LIBRARIES ninfer_engine)
target_link_libraries(ninfer_qwen4_exp_prefix_publish_real_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen4_exp_prefix_publish_real_test PROPERTIES SKIP_RETURN_CODE 77)
# F2 consumer-side gate: same-prefix reuse must reproduce cold greedy tokens exactly, including the
# 64-token boundary, a multi-chunk prefix, an unmatched prompt and the DFlash2 proposal path.
ninfer_add_test(ninfer_qwen4_exp_prefix_consume_real_test
  SOURCES targets/qwen4_exp/test_prefix_consume_integration.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine)
target_link_libraries(ninfer_qwen4_exp_prefix_consume_real_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen4_exp_prefix_consume_real_test PROPERTIES SKIP_RETURN_CODE 77)
# Minimal-GPU: the QSA host-tier page cache moves only verbatim K/V bytes, keeps token-table
# slots unique, protects pinned pages, and restores an evicted page byte-identically.
ninfer_add_test(ninfer_qwen4_exp_kv_page_cache_test
  SOURCES targets/qwen4_exp/test_kv_page_cache.cpp
  LIBRARIES ninfer_core)
target_link_libraries(ninfer_qwen4_exp_kv_page_cache_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen4_exp_kv_page_cache_test PROPERTIES SKIP_RETURN_CODE 77)
# Minimal-GPU: forced spill/restore through the QSA host tier, grouped attention launches compared
# byte-for-byte with the all-resident identity-page-table oracle.
ninfer_add_test(ninfer_qwen4_exp_qsa_host_tier_test
  SOURCES targets/qwen4_exp/test_qsa_host_tier.cpp
  LIBRARIES ninfer_ops ninfer_core)
target_link_libraries(ninfer_qwen4_exp_qsa_host_tier_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen4_exp_qsa_host_tier_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_6_runtime_mechanisms_test
  SOURCES targets/qwen3_6/test_runtime_mechanisms.cpp
  LIBRARIES ninfer_engine ninfer_core)
target_include_directories(ninfer_qwen3_6_runtime_mechanisms_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
# Host-only: no artifact, no device. YaRN host-side frequency/attention-factor math, family-owned
# because src/core owns device primitives only and the rope semantics belong to
# src/targets/qwen3_6; checked against a committed vLLM-reference dump
# (tests/core/data/yarn_ref_4x.json).
ninfer_add_test(ninfer_qwen3_6_yarn_rope_test
  SOURCES targets/qwen3_6/test_yarn_rope.cpp
  LIBRARIES ninfer_engine ninfer_core)
# Drift guard for the committed vLLM reference dump above
# (tests/core/data/yarn_ref_4x.json). Host-only; re-runs tools/tp2/dump_yarn_ref.py -- the same
# single script that produced the dump -- in the serve env's python and diffs every recorded
# field against the committed JSON, so vLLM-side yarn formula/version drift is caught instead
# of silently accepted. Skips (77) when that python or vLLM is unavailable.
ninfer_add_test(ninfer_qwen3_6_yarn_rope_drift_test
  SOURCES targets/qwen3_6/test_yarn_rope_drift.cpp
  NEEDS_SOURCE_DIR)
set_tests_properties(ninfer_qwen3_6_yarn_rope_drift_test PROPERTIES SKIP_RETURN_CODE 77)
# Engine worker-loop exception boundary, driven through the real ConcurrentExecutor with a
# scripted in-process Program: no artifact and no model, but the worker binds itself to a CUDA
# device, so this skips (77) where none is visible.
ninfer_add_test(ninfer_concurrent_executor_test
  SOURCES test_concurrent_executor.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_core)
target_include_directories(ninfer_concurrent_executor_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/impl)
set_tests_properties(ninfer_concurrent_executor_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_6_27b_prefix_real_test
  SOURCES targets/qwen3_6_27b/test_engine_prefix_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_6_27b_prefix_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_8_27b_tp2_real_test
  SOURCES targets/qwen3_6_27b/test_engine_tp2_real.cpp
  LIBRARIES ninfer_engine)
target_link_libraries(ninfer_qwen3_8_27b_tp2_real_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen3_8_27b_tp2_real_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
# MTP3 speculative decoding under TP2. Opt-in on the same env/device gate as its siblings; the
# timeout is larger because every leg runs four engines (tp1/tp2 x MTP/off).
ninfer_add_test(ninfer_qwen3_8_27b_mtp_tp2_real_test
  SOURCES targets/qwen3_6_27b/test_engine_mtp_tp2_real.cpp
  LIBRARIES ninfer_engine ninfer_product_prompt_input)
target_link_libraries(ninfer_qwen3_8_27b_mtp_tp2_real_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen3_8_27b_mtp_tp2_real_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
# Q4_K_M/NVFP4 MTP3/DFlash7 graph/eager and teacher-forcing state gate. Every engine uses TP2,
# so it can run on two 16 GiB V100s without loading the whole artifact on one card.
ninfer_add_test(ninfer_qwen3_8_27b_v100x2_real_test
  SOURCES targets/qwen3_6_27b/test_engine_v100x2_real.cpp
  LIBRARIES ninfer_engine)
target_link_libraries(ninfer_qwen3_8_27b_v100x2_real_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen3_8_27b_v100x2_real_test
  PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
# TP2 INT8 KV + MTP3/DFlash7 cache continuation and response-checkpoint replay.
ninfer_add_test(ninfer_qwen3_8_27b_v100x2_prefix_real_test
  SOURCES targets/qwen3_6_27b/test_engine_v100x2_prefix_real.cpp
  LIBRARIES ninfer_engine)
target_link_libraries(ninfer_qwen3_8_27b_v100x2_prefix_real_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen3_8_27b_v100x2_prefix_real_test
  PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
# TP2 hybrid content-addressed prefix cache (M1): block/snapshot capture and BlockSnapshot reuse.
ninfer_add_test(ninfer_qwen3_8_27b_v100x2_hybrid_real_test
  SOURCES targets/qwen3_6_27b/test_engine_v100x2_hybrid_real.cpp
  LIBRARIES ninfer_engine)
target_link_libraries(ninfer_qwen3_8_27b_v100x2_hybrid_real_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen3_8_27b_v100x2_hybrid_real_test
  PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
# M4: two tp1 Engines share one artifact reader and one pinned-host cache tier; a full tap
# publishes a manifest and local reuse survives manifest ownership.
ninfer_add_test(ninfer_qwen3_8_27b_multi_instance_real_test
  SOURCES targets/qwen3_6_27b/test_engine_multi_instance_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_8_27b_multi_instance_real_test
  PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
# Concurrent shared-prefix reuse: several lanes borrow the same retained prefix in one batched round,
# the shape that turned a served request into malformed tail output.
ninfer_add_test(ninfer_qwen3_8_27b_v100x2_concurrent_prefix_real_test
  SOURCES targets/qwen3_6_27b/test_engine_v100x2_concurrent_prefix_real.cpp
  LIBRARIES ninfer_engine)
target_link_libraries(ninfer_qwen3_8_27b_v100x2_concurrent_prefix_real_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen3_8_27b_v100x2_concurrent_prefix_real_test
  PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
# L2 mixed prefill+decode unit: a decode-ready request and a prefilling owner share one flat forward;
# each request's greedy continuation must equal its isolated run.
ninfer_add_test(ninfer_qwen3_8_27b_v100x2_mixed_real_test
  SOURCES targets/qwen3_6_27b/test_engine_v100x2_mixed_real.cpp
  LIBRARIES ninfer_engine)
target_link_libraries(ninfer_qwen3_8_27b_v100x2_mixed_real_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen3_8_27b_v100x2_mixed_real_test
  PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
# M2: a reused-prefix prefill owner folded into a mixed round must reproduce its single-lane
# reused control. Artifact-gated; TP2.
ninfer_add_test(ninfer_qwen3_8_27b_v100x2_mixed_reuse_real_test
  SOURCES targets/qwen3_6_27b/test_engine_v100x2_mixed_reuse_real.cpp
  LIBRARIES ninfer_engine)
target_link_libraries(ninfer_qwen3_8_27b_v100x2_mixed_reuse_real_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen3_8_27b_v100x2_mixed_reuse_real_test
  PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
# M3 mixed MTP unit: a speculative decode request and a prefilling owner share one flat forward
# (the verify slab plus the owner's non-tail chunk); each request's greedy continuation must equal
# its isolated MTP run. Artifact-gated (NVFP4); TP2.
ninfer_add_test(ninfer_qwen3_8_27b_v100x2_mtp_mixed_real_test
  SOURCES targets/qwen3_6_27b/test_engine_v100x2_mtp_mixed_real.cpp
  LIBRARIES ninfer_engine)
target_link_libraries(ninfer_qwen3_8_27b_v100x2_mtp_mixed_real_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen3_8_27b_v100x2_mtp_mixed_real_test
  PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
# `--rope yarn` past the native 262144-position window, on real weights, at both tp widths.
# Artifact-gated; the tp2 leg additionally needs two devices.
ninfer_add_test(ninfer_qwen3_8_27b_yarn_real_test
  SOURCES targets/qwen3_6_27b/test_engine_yarn_real.cpp
  LIBRARIES ninfer_engine)
target_link_libraries(ninfer_qwen3_8_27b_yarn_real_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen3_8_27b_yarn_real_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 5400)
ninfer_add_test(ninfer_qwen3_8_27b_graph_tp2_test
  SOURCES targets/qwen3_6_27b/test_graph_tp2.cpp
  LIBRARIES ninfer_engine)
target_link_libraries(ninfer_qwen3_8_27b_graph_tp2_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen3_8_27b_graph_tp2_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
# Greedy tp1-vs-tp2 numerical parity harness. Source lives under tools/tp2/ because it is a
# re-runnable host tool, not only a test; wired here as an opt-in ctest as well, on the same
# env/device gate as its siblings above.
ninfer_add_test(ninfer_qwen3_8_27b_tp2_parity_test
  SOURCES ${PROJECT_SOURCE_DIR}/tools/tp2/parity.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_product_prompt_input)
target_link_libraries(ninfer_qwen3_8_27b_tp2_parity_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen3_8_27b_tp2_parity_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 5400)
ninfer_add_test(ninfer_qwen3_6_27b_load_plan_test
  SOURCES targets/qwen3_6_27b/test_load_plan.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_nccl)
target_include_directories(ninfer_qwen3_6_27b_load_plan_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export)
target_link_libraries(ninfer_qwen3_6_27b_load_plan_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen3_6_27b_load_plan_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_8_27b_dflash2_v3_load_plan_test
  SOURCES targets/qwen3_6_27b/test_dflash2_v3_load_plan.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine)
target_include_directories(ninfer_qwen3_8_27b_dflash2_v3_load_plan_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export)
set_tests_properties(ninfer_qwen3_8_27b_dflash2_v3_load_plan_test
  PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_6_27b_sharded_materialization_test
  SOURCES targets/qwen3_6_27b/test_sharded_materialization.cpp
  LIBRARIES ninfer_engine)
target_include_directories(ninfer_qwen3_6_27b_sharded_materialization_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
target_link_libraries(ninfer_qwen3_6_27b_sharded_materialization_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen3_6_27b_sharded_materialization_test PROPERTIES SKIP_RETURN_CODE 77)
# Host-only: no artifact, no device. Pure TP2 ShardPlan table test.
ninfer_add_test(ninfer_qwen3_6_27b_shard_map_test
  SOURCES targets/test_shard_map.cpp
  LIBRARIES ninfer_engine)
target_include_directories(ninfer_qwen3_6_27b_shard_map_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
ninfer_add_test(ninfer_qwen3_6_35b_a3b_real_test
  SOURCES targets/qwen3_6_35b_a3b/test_engine_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_6_35b_a3b_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_6_35b_a3b_dflash_real_test
  SOURCES targets/qwen3_6_35b_a3b/test_engine_dflash_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_6_35b_a3b_dflash_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_6_35b_a3b_dflash_load_plan_test
  SOURCES targets/qwen3_6_35b_a3b/test_dflash_load_plan.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine)
target_include_directories(ninfer_qwen3_6_35b_a3b_dflash_load_plan_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_35b_a3b/export)
target_link_libraries(ninfer_qwen3_6_35b_a3b_dflash_load_plan_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen3_6_35b_a3b_dflash_load_plan_test
  PROPERTIES SKIP_RETURN_CODE 77)

# Product protocol contracts.
ninfer_add_test(ninfer_openai_schema_test
  SOURCES test_openai_schema.cpp
  LIBRARIES ninfer_serve)
ninfer_add_test(ninfer_responses_schema_test
  SOURCES test_responses_schema.cpp
  LIBRARIES ninfer_serve)
ninfer_add_test(ninfer_response_store_test
  SOURCES test_response_store.cpp
  LIBRARIES ninfer_serve)
ninfer_add_test(ninfer_anthropic_schema_test
  SOURCES test_anthropic_schema.cpp
  LIBRARIES ninfer_serve)
ninfer_add_test(ninfer_tool_call_parser_test
  SOURCES test_tool_call_parser.cpp
  LIBRARIES ninfer_serve)
ninfer_add_test(ninfer_qwen_tool_call_grammar_test
  SOURCES test_qwen_tool_call_grammar.cpp
  LIBRARIES ninfer_qwen_frontend)
ninfer_add_test(ninfer_serve_options_test
  SOURCES test_serve_options.cpp
  LIBRARIES ninfer_serve)
ninfer_add_test(ninfer_metrics_format_test
  SOURCES test_metrics_format.cpp
  LIBRARIES ninfer_serve)
# Host-only: no artifact, no device. `--rope native|yarn` parsing on BOTH product front ends plus
# the effective-context-ceiling resolution and its accept/reject matrix. The CLI parser is
# compiled in directly because apps/ninfer is an executable, not a library.
ninfer_add_test(ninfer_rope_cli_test
  SOURCES test_rope_cli.cpp ${PROJECT_SOURCE_DIR}/apps/cli/options.cpp
  LIBRARIES ninfer_serve ninfer_engine)
target_include_directories(ninfer_rope_cli_test PRIVATE ${PROJECT_SOURCE_DIR}/apps/cli)
# Host-only: no artifact, no device. The CLI stop-policy and diagnostic option surface that the rope
# test does not cover -- principally `--ignore-eos`, whose default decides whether a request honors
# the checkpoint's own stop tokens. Same compile-in as above: apps/ninfer is an executable, not a
# library.
ninfer_add_test(ninfer_cli_options_test
  SOURCES test_cli_options.cpp ${PROJECT_SOURCE_DIR}/apps/cli/options.cpp
  LIBRARIES ninfer_engine)
target_include_directories(ninfer_cli_options_test PRIVATE ${PROJECT_SOURCE_DIR}/apps/cli)
ninfer_add_test(ninfer_request_log_test
  SOURCES test_request_log.cpp
  LIBRARIES ninfer_serve)
ninfer_add_test(ninfer_http_error_handler_test
  SOURCES test_http_error_handler.cpp
  LIBRARIES ninfer_serve)
target_include_directories(ninfer_http_error_handler_test PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
ninfer_add_test(ninfer_bench_support_test
  SOURCES test_ninfer_bench_support.cpp
          ${PROJECT_SOURCE_DIR}/bench/targets/qwen3_6_27b/ninfer_bench_support.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine)
target_include_directories(ninfer_bench_support_test PRIVATE ${PROJECT_SOURCE_DIR}/bench/targets/qwen3_6_27b)

# Shared Op numerical tests. Target-composed schedule tests are registered separately below.
set(ninfer_op_tests
  add_bias
  gelu
  silu_mul
  residual_add
  sigmoid_mul
  rmsnorm
  gated_rmsnorm
  sigmoid_gated_rmsnorm
  gated_residual
  l2norm
  gated_delta_net
  causal_conv1d_silu
  layer_norm
  embedding
  argmax
  gdn_gating
  gdn_gating_proj
  rope
  vision_pos_embed
  vision_attention
  sampling
  scalar
  moe_expert_cpu
  cast
  scatter
  position)
foreach(op IN LISTS ninfer_op_tests)
  ninfer_add_op_test(ninfer_${op}_test
    SOURCES ops/test_${op}.cpp
    LIBRARIES ninfer_ops)
endforeach()

# RoPE's YaRN frequency-override mode. Listed separately from the loop above because it also
# consumes the family-owned host YaRN math (yarn_scale/yarn_rope_mscale, built into
# ninfer_engine) as the source of both the native and the corrected frequency table, instead of
# transcribing either into the test.
ninfer_add_op_test(ninfer_rope_yarn_test
  SOURCES ops/test_rope_yarn.cpp
  LIBRARIES ninfer_ops ninfer_engine)

# Cross-device collectives. The suite needs two CUDA devices in one process and reports the
# shared skip code when fewer are visible.
ninfer_add_op_test(ninfer_allreduce_test
  SOURCES ops/test_allreduce.cpp
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_tp_peer_access_test
  SOURCES ops/test_tp_peer_access.cpp
  LIBRARIES ninfer_ops)

# Multi-device CUDA-graph capture/replay parity: one graph forked across every peer stream. Same
# multi-device requirement and skip code as the collectives above.
ninfer_add_op_test(ninfer_decode_graph_peer_test
  SOURCES test_decode_graph_peer.cpp
  LIBRARIES ninfer_ops)

# Tensor-parallel split forms. Same two-device requirement and skip code as the collectives above.
ninfer_add_op_test(ninfer_linear_tp2_split_test
  SOURCES ops/test_linear_split.cpp
  LIBRARIES ninfer_ops)

# Packed-parent row-axis split and the QSA indexed attention ops.
ninfer_add_op_test(ninfer_qsa_test
  SOURCES ops/qsa_test.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_qsa_reduction_order_test
  SOURCES ops/qsa_reduction_order_test.cu
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_linear_split_test
  SOURCES ops/linear_split_test.cpp
  LIBRARIES ninfer_ops)
ninfer_add_linear_test(ninfer_small_t_split_cross_profile_test
  ops/linear/small_t_split_cross_profile_test.cpp)
ninfer_add_linear_test(ninfer_small_t_decode_replay_test
  ops/linear/small_t_decode_replay_test.cpp)
ninfer_add_op_test(ninfer_linear_add_split_test
  SOURCES ops/test_linear_add_split.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_linear_swiglu_split_test
  SOURCES ops/test_linear_swiglu_split.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_attn_input_proj_split_test
  SOURCES ops/test_attn_input_proj_split.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gdn_projections_split_test
  SOURCES ops/test_gdn_projections_split.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_output_head_split_test
  SOURCES ops/test_output_head_split.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_attention_headlocal_test
  SOURCES ops/test_attention_headlocal.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gdn_headsplit_test
  SOURCES ops/test_gdn_headsplit.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_mtp_split_test
  SOURCES ops/test_mtp_split.cpp
  LIBRARIES ninfer_ops)

# Stateful, fused, and exact-shape Ops remain central even when the current implementation domain
# is one checkpoint/device.
ninfer_add_op_test(ninfer_gqa_attention_test
  SOURCES ops/test_gqa_attention.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gqa_attention_f16_dense_test
  SOURCES ops/test_gqa_attention_f16_dense.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gqa_attention_f16_paged_test
  SOURCES ops/test_gqa_attention_f16_paged.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gqa_attention_f16_cache_test
  SOURCES ops/test_gqa_attention_f16_cache.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gqa_attention_f16_i8_test
  SOURCES ops/test_gqa_attention_f16_i8.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gdn_f16_test
  SOURCES ops/test_gdn_f16.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_rope_f16_test
  SOURCES ops/test_rope_f16.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gqa_kv_append_f16_test
  SOURCES ops/test_gqa_kv_append_f16.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gdn_gating_proj_f16_test
  SOURCES ops/test_gdn_gating_proj_f16.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_causal_conv1d_f16_test
  SOURCES ops/test_causal_conv1d_f16.cpp
  LIBRARIES ninfer_ops)
# The visible-key domain past the pre-YaRN 262144 bound: its own target because it needs multi-GiB
# KV pools and a long FP64 oracle, and skips per case when the device cannot hold one.
ninfer_add_op_test(ninfer_gqa_attention_long_context_test
  SOURCES ops/test_gqa_attention_long_context.cpp
  LIBRARIES ninfer_ops)
set_tests_properties(ninfer_gqa_attention_long_context_test PROPERTIES TIMEOUT 1800)
ninfer_add_op_test(ninfer_bidirectional_gqa_attention_test
  SOURCES ops/test_bidirectional_gqa_attention.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_swa_test
  SOURCES ops/test_swa.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_dflash_conv_test
  SOURCES ops/test_dflash_conv.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_dflash_selector_test
  SOURCES ops/test_dflash_selector.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_candidate_selector_test
  SOURCES ops/test_candidate_selector.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_dynamic_grouped_conv_test
  SOURCES ops/test_dynamic_grouped_conv.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_context_kv_materialize_test
  SOURCES ops/test_context_kv_materialize.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_dflash2_fused_test
  SOURCES ops/test_dflash2_fused.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_hyper_connection_stream_mean_test
  SOURCES ops/test_hyper_connection_stream_mean.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_kv_cache_append_prefix_test
  SOURCES ops/test_kv_cache_append_prefix.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_prepare_masked_block_test
  SOURCES ops/test_prepare_masked_block.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_sparse_moe_test
  SOURCES ops/test_sparse_moe.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_moe_nvfp4_test
  SOURCES ops/moe_nvfp4_test.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_fp16_volta_schedule_test
  SOURCES ops/test_fp16_volta_schedule.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_nvfp4_codec_test
  SOURCES ops/test_nvfp4_codec.cu
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_ple_test
  SOURCES ops/ple_test.cpp
  LIBRARIES ninfer_ops ninfer_artifact)
ninfer_add_op_test(ninfer_mtp_pack_test
  SOURCES ops/test_mtp_pack.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_mtp_round_test
  SOURCES ops/test_mtp_round.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_speculative_round_test
  SOURCES ops/test_speculative_round.cpp
  LIBRARIES ninfer_ops)
ninfer_add_linear_test(ninfer_linear_q4_a16_test ops/linear/test_q4_a16.cpp)
ninfer_add_linear_test(ninfer_linear_q4_f16_test ops/linear/test_q4_f16.cpp)
ninfer_add_linear_test(ninfer_linear_q5_a16_test ops/linear/test_q5_a16.cpp)
ninfer_add_linear_test(ninfer_linear_q6_a16_test ops/linear/test_q6_a16.cpp)
ninfer_add_linear_test(ninfer_linear_w8_a16_test ops/linear/test_w8_a16.cpp)
ninfer_add_linear_test(ninfer_linear_w8_f16_test ops/linear/test_w8_f16.cpp)
ninfer_add_linear_test(ninfer_linear_nvfp4_a16_test ops/linear/test_nvfp4_a16.cpp)
ninfer_add_linear_test(ninfer_linear_nvfp4_f16_test ops/linear/test_nvfp4_f16.cpp)
ninfer_add_linear_test(ninfer_linear_nvfp4_a4_test ops/linear/test_nvfp4_a4.cpp)
ninfer_add_linear_test(ninfer_linear_fp8_a16_test ops/linear/test_fp8_a16.cpp)
ninfer_add_linear_test(ninfer_linear_fp8_f16_test ops/linear/test_fp8_f16.cpp)
ninfer_add_linear_test(ninfer_linear_fp8_a8_test ops/linear/test_fp8_a8.cpp)
ninfer_add_op_test(ninfer_linear_bf16_a16_test
  SOURCES ops/linear/test_bf16_a16.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_linear_fp16_a16_test
  SOURCES ops/linear/test_fp16_a16.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_attn_input_proj_test
  SOURCES ops/test_attn_input_proj.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gdn_input_proj_test
  SOURCES ops/test_gdn_input_proj.cpp
  LIBRARIES ninfer_ops)
ninfer_add_linear_test(ninfer_gdn_input_proj_f16_test ops/test_gdn_input_proj_f16.cpp)
ninfer_add_linear_test(ninfer_gdn_input_proj_conv_f16_test ops/test_gdn_input_proj_conv_f16.cpp)
ninfer_add_op_test(ninfer_gdn_input_proj_conv_snapshot_test
  SOURCES ops/test_gdn_input_proj_conv_snapshot.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gdn_input_proj_conv_record_test
  SOURCES ops/test_gdn_input_proj_conv_record.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gated_delta_net_replay_record_test
  SOURCES ops/test_gated_delta_net_replay_record.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gdn_replay_fold_test
  SOURCES ops/test_gdn_replay_fold.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gdn_decode_record_equivalence_test
  SOURCES ops/test_gdn_decode_record_equivalence.cpp
  LIBRARIES ninfer_ops)
ninfer_add_fused_linear_test(
  ninfer_linear_add_q5_a16_test
  ops/linear_add/test_q5_a16.cpp
  ops/linear_add/linear_add_test_common.cpp)
ninfer_add_fused_linear_test(
  ninfer_linear_add_bf16_a16_test
  ops/linear_add/test_bf16_a16.cpp
  ops/linear_add/linear_add_test_common.cpp)
ninfer_add_fused_linear_test(
  ninfer_linear_add_w8_a16_test
  ops/linear_add/test_w8_a16.cpp
  ops/linear_add/linear_add_test_common.cpp)
ninfer_add_op_test(ninfer_linear_add_nvfp4_test
  SOURCES ops/linear_add/test_nvfp4.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_linear_add_fp8_test
  SOURCES ops/linear_add/test_fp8.cpp
  LIBRARIES ninfer_ops)
ninfer_add_fused_linear_test(
  ninfer_linear_pair_w8_a16_test
  ops/linear_pair/test_w8_a16.cpp
  ops/linear_pair/linear_pair_test_common.cpp)
ninfer_add_fused_linear_test(
  ninfer_linear_swiglu_q4_a16_test
  ops/linear_swiglu/test_q4_a16.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)
ninfer_add_fused_linear_test(
  ninfer_linear_swiglu_w8_a16_test
  ops/linear_swiglu/test_w8_a16.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)
ninfer_add_fused_linear_test(
  ninfer_linear_swiglu_nvfp4_test
  ops/linear_swiglu/test_nvfp4.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)
ninfer_add_fused_linear_test(
  ninfer_linear_swiglu_fp8_test
  ops/linear_swiglu/test_fp8.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)

ninfer_add_test(ninfer_qwen3_6_27b_visual_scatter_test
  SOURCES targets/qwen3_6_27b/test_visual_scatter.cpp
  LIBRARIES ninfer_engine ninfer_core)
set_tests_properties(ninfer_qwen3_6_27b_visual_scatter_test PROPERTIES SKIP_RETURN_CODE 77)

# These tests deliberately compile against the exact target's internal contracts; the target does
# not export impl/ to ordinary consumers.
set(ninfer_qwen3_6_27b_internal_tests
  ninfer_qwen3_6_27b_visual_scatter_test)
foreach(test_target IN LISTS ninfer_qwen3_6_27b_internal_tests)
  target_include_directories(${test_target} PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/impl
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_27b/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6/export)
endforeach()
