cmake_minimum_required(VERSION 3.22)
project(oidn3_dx12 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(AGILITY_DIR "${CMAKE_SOURCE_DIR}/third_party/agility_sdk/build/native")
set(DXC_EXE     "${CMAKE_SOURCE_DIR}/third_party/dxc/build/native/bin/x64/dxc.exe")
set(WARP_DLL    "${CMAKE_SOURCE_DIR}/third_party/warp/build/native/bin/x64/d3d10warp.dll")
set(TINYEXR_DIR "${CMAKE_SOURCE_DIR}/third_party/oidn/external/tinyexr")

# ---------------------------------------------------------------------------
# Shader compilation (DXC 1.10 -> SM 6.10 LinAlg & SM 6.6)
# ---------------------------------------------------------------------------
set(SHADER_OUT_DIR "${CMAKE_BINARY_DIR}/shaders")
set(SHADER_PDB_DIR "${CMAKE_BINARY_DIR}/shader_pdbs")
file(MAKE_DIRECTORY "${SHADER_OUT_DIR}")
file(MAKE_DIRECTORY "${SHADER_PDB_DIR}")

function(add_hlsl_shader OUT_NAME SRC_FILE ENTRY PROFILE EXTRA_FLAGS)
  set(OUT_PATH "${SHADER_OUT_DIR}/${OUT_NAME}")
  set(SRC_PATH "${CMAKE_SOURCE_DIR}/${SRC_FILE}")
  separate_arguments(EXTRA_LIST UNIX_COMMAND "${EXTRA_FLAGS}")
  add_custom_command(
    OUTPUT "${OUT_PATH}"
    COMMAND "${DXC_EXE}" -T ${PROFILE} -E ${ENTRY} -I "${CMAKE_SOURCE_DIR}/shaders" -O3 -Zi -Qstrip_debug -Fd "${SHADER_PDB_DIR}/" ${EXTRA_LIST} -Fo "${OUT_PATH}" "${SRC_PATH}"
    DEPENDS "${SRC_PATH}" "${CMAKE_SOURCE_DIR}/shaders/common.hlsli"
    COMMENT "Compiling ${OUT_NAME} (${PROFILE})"
    VERBATIM
  )
  list(APPEND ALL_SHADER_OUTPUTS "${OUT_PATH}")
  set(ALL_SHADER_OUTPUTS "${ALL_SHADER_OUTPUTS}" PARENT_SCOPE)
endfunction()

set(ALL_SHADER_OUTPUTS "")
add_hlsl_shader(autoexposure_downsample.dxil   shaders/autoexposure.hlsl     cs_downsample   cs_6_6  "")
add_hlsl_shader(autoexposure_reduce.dxil       shaders/autoexposure.hlsl     cs_reduce       cs_6_6  "")
add_hlsl_shader(autoexposure_reduce_final.dxil shaders/autoexposure.hlsl     cs_reduce_final cs_6_6  "")
add_hlsl_shader(disocclusion.dxil              shaders/disocclusion.hlsl     main            cs_6_6  "")
add_hlsl_shader(embed_linalg_spatial_wave.dxil      shaders/embed_linalg.hlsl     main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_WAVE_SCOPE -DEMBED_TEMPORAL=0")
add_hlsl_shader(embed_linalg_temporal_wave.dxil     shaders/embed_linalg.hlsl     main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_WAVE_SCOPE -DEMBED_TEMPORAL=1")
add_hlsl_shader(embed_linalg_spatial_thread.dxil    shaders/embed_linalg.hlsl     main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_THREAD_MULOPT -DEMBED_TEMPORAL=0")
add_hlsl_shader(embed_linalg_temporal_thread.dxil        shaders/embed_linalg.hlsl     main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_THREAD_MULOPT -DEMBED_TEMPORAL=1")
add_hlsl_shader(embed_linalg_temporal_oc16_wave.dxil     shaders/embed_linalg.hlsl     main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_WAVE_SCOPE -DEMBED_TEMPORAL=1 -DEMBED_OUT_C=16")
add_hlsl_shader(embed_linalg_temporal_oc16_thread.dxil   shaders/embed_linalg.hlsl     main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_THREAD_MULOPT -DEMBED_TEMPORAL=1 -DEMBED_OUT_C=16")
add_hlsl_shader(embed_linalg_temporal_mc32_oc16_wave.dxil   shaders/embed_linalg.hlsl  main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_WAVE_SCOPE -DEMBED_TEMPORAL=1 -DEMBED_MID_C=32 -DEMBED_OUT_C=16")
add_hlsl_shader(embed_linalg_temporal_mc32_oc16_thread.dxil shaders/embed_linalg.hlsl  main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_THREAD_MULOPT -DEMBED_TEMPORAL=1 -DEMBED_MID_C=32 -DEMBED_OUT_C=16")
add_hlsl_shader(embed_linalg_tg.dxil                     shaders/embed_linalg.hlsl     main            cs_6_10 "-HV 202x -enable-16bit-types")
add_hlsl_shader(embed_fallback_spatial.dxil              shaders/embed_fallback.hlsl   main            cs_6_6  "-DEMBED_TEMPORAL=0")
add_hlsl_shader(embed_fallback_temporal.dxil             shaders/embed_fallback.hlsl   main            cs_6_6  "-DEMBED_TEMPORAL=1")
add_hlsl_shader(embed_fallback_temporal_oc16.dxil        shaders/embed_fallback.hlsl   main            cs_6_6  "-DEMBED_TEMPORAL=1 -DEMBED_OUT_C=16")
add_hlsl_shader(embed_fallback_temporal_mc32_oc16.dxil   shaders/embed_fallback.hlsl   main            cs_6_6  "-DEMBED_TEMPORAL=1 -DEMBED_MID_C=32 -DEMBED_OUT_C=16")
add_hlsl_shader(conv3x3_linalg_wave.dxil                 shaders/conv3x3_linalg.hlsl   main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_WAVE_SCOPE -DCONV3X3_UPSRC=0 -DCONV3X3_OC_TILE=128")
add_hlsl_shader(conv3x3_linalg_ic32_oc128_wave.dxil      shaders/conv3x3_linalg.hlsl   main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_WAVE_SCOPE -DCONV3X3_UPSRC=0 -DCONV3X3_OC_TILE=128 -DCONV3X3_STATIC_IC=32 -DCONV3X3_STATIC_OC=128")
add_hlsl_shader(conv3x3_linalg_ic128_oc128_wave.dxil     shaders/conv3x3_linalg.hlsl   main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_WAVE_SCOPE -DCONV3X3_UPSRC=0 -DCONV3X3_OC_TILE=128 -DCONV3X3_STATIC_IC=128 -DCONV3X3_STATIC_OC=128")
add_hlsl_shader(conv3x3_linalg_oc96_wave.dxil            shaders/conv3x3_linalg.hlsl   main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_WAVE_SCOPE -DCONV3X3_UPSRC=0 -DCONV3X3_OC_TILE=96")
add_hlsl_shader(conv3x3_linalg_oc64_wave.dxil            shaders/conv3x3_linalg.hlsl   main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_WAVE_SCOPE -DCONV3X3_UPSRC=0 -DCONV3X3_OC_TILE=64")
add_hlsl_shader(conv3x3_linalg_oc48_wave.dxil            shaders/conv3x3_linalg.hlsl   main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_WAVE_SCOPE -DCONV3X3_UPSRC=0 -DCONV3X3_OC_TILE=48")
add_hlsl_shader(conv3x3_linalg_upsrc_wave.dxil           shaders/conv3x3_linalg.hlsl   main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_WAVE_SCOPE -DCONV3X3_UPSRC=1 -DCONV3X3_OC_TILE=128")
add_hlsl_shader(conv3x3_linalg_upsrc_ic128_oc128_wave.dxil shaders/conv3x3_linalg.hlsl main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_WAVE_SCOPE -DCONV3X3_UPSRC=1 -DCONV3X3_OC_TILE=128 -DCONV3X3_STATIC_IC=128 -DCONV3X3_STATIC_OC=128")
add_hlsl_shader(conv3x3_linalg_upsrc_oc96_wave.dxil      shaders/conv3x3_linalg.hlsl   main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_WAVE_SCOPE -DCONV3X3_UPSRC=1 -DCONV3X3_OC_TILE=96")
add_hlsl_shader(conv3x3_linalg_upsrc_oc64_wave.dxil      shaders/conv3x3_linalg.hlsl   main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_WAVE_SCOPE -DCONV3X3_UPSRC=1 -DCONV3X3_OC_TILE=64")
add_hlsl_shader(conv3x3_linalg_upsrc_oc48_wave.dxil      shaders/conv3x3_linalg.hlsl   main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_WAVE_SCOPE -DCONV3X3_UPSRC=1 -DCONV3X3_OC_TILE=48")
add_hlsl_shader(conv3x3_linalg_tg.dxil              shaders/conv3x3_linalg.hlsl   main            cs_6_10 "-HV 202x -enable-16bit-types")
add_hlsl_shader(conv3x3_fallback.dxil               shaders/conv3x3_fallback.hlsl main            cs_6_6  "")
add_hlsl_shader(conv1x1_linalg_m0_oc128_wave.dxil     shaders/conv1x1_linalg.hlsl main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_WAVE_SCOPE -DCONV1X1_MODE=0")
add_hlsl_shader(conv1x1_linalg_m0_oc256_wave.dxil     shaders/conv1x1_linalg.hlsl main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_WAVE_SCOPE -DCONV1X1_MODE=0 -DTILE_OC_256")
add_hlsl_shader(conv1x1_linalg_m1_oc128_wave.dxil     shaders/conv1x1_linalg.hlsl main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_WAVE_SCOPE -DCONV1X1_MODE=1")
add_hlsl_shader(conv1x1_linalg_m2_oc128_wave.dxil     shaders/conv1x1_linalg.hlsl main            cs_6_10 "-HV 202x -enable-16bit-types -DUSE_WAVE_SCOPE -DCONV1X1_MODE=2")
add_hlsl_shader(conv1x1_linalg_tg.dxil                shaders/conv1x1_linalg.hlsl main            cs_6_10 "-HV 202x -enable-16bit-types")
add_hlsl_shader(conv1x1_fused_enc_mc96_wave.dxil      shaders/conv1x1_fused_linalg.hlsl main      cs_6_10 "-HV 202x -enable-16bit-types -DFUSE_TYPE=0 -DFUSE_MC=96")
add_hlsl_shader(conv1x1_fused_enc_mc128_wave.dxil     shaders/conv1x1_fused_linalg.hlsl main      cs_6_10 "-HV 202x -enable-16bit-types -DFUSE_TYPE=0 -DFUSE_MC=128")
add_hlsl_shader(conv1x1_fused_enc_mc192_wave.dxil     shaders/conv1x1_fused_linalg.hlsl main      cs_6_10 "-HV 202x -enable-16bit-types -DFUSE_TYPE=0 -DFUSE_MC=192")
add_hlsl_shader(conv1x1_fused_enc_mc256_wave.dxil     shaders/conv1x1_fused_linalg.hlsl main      cs_6_10 "-HV 202x -enable-16bit-types -DFUSE_TYPE=0 -DFUSE_MC=256")
add_hlsl_shader(conv1x1_fused_dec0_mc128_wave.dxil    shaders/conv1x1_fused_linalg.hlsl main      cs_6_10 "-HV 202x -enable-16bit-types -DFUSE_TYPE=1 -DFUSE_MC=128")
add_hlsl_shader(conv1x1_fused_dec0_mc256_wave.dxil    shaders/conv1x1_fused_linalg.hlsl main      cs_6_10 "-HV 202x -enable-16bit-types -DFUSE_TYPE=1 -DFUSE_MC=256")
add_hlsl_shader(conv1x1_fused_dec0_thread.dxil        shaders/conv1x1_fused_dec0_thread.hlsl main cs_6_10 "-HV 202x -enable-16bit-types")
add_hlsl_shader(conv1x1_fused_dec_mc128_wave.dxil     shaders/conv1x1_fused_linalg.hlsl main      cs_6_10 "-HV 202x -enable-16bit-types -DFUSE_TYPE=2 -DFUSE_MC=128")
add_hlsl_shader(conv1x1_fused_dec_mc192_wave.dxil     shaders/conv1x1_fused_linalg.hlsl main      cs_6_10 "-HV 202x -enable-16bit-types -DFUSE_TYPE=2 -DFUSE_MC=192")
add_hlsl_shader(conv1x1_fused_dec_mc256_wave.dxil     shaders/conv1x1_fused_linalg.hlsl main      cs_6_10 "-HV 202x -enable-16bit-types -DFUSE_TYPE=2 -DFUSE_MC=256")
add_hlsl_shader(maxpool2x2.dxil                shaders/conv1x1_fallback.hlsl cs_maxpool2x2   cs_6_6  "")
add_hlsl_shader(conv1x1_fallback.dxil          shaders/conv1x1_fallback.hlsl main            cs_6_6  "")
add_hlsl_shader(conv1x1_fused_enc_mc128_fallback.dxil  shaders/conv1x1_fused_fallback.hlsl main cs_6_6 "-DFUSE_TYPE=0 -DFUSE_MC=128")
add_hlsl_shader(conv1x1_fused_enc_mc192_fallback.dxil  shaders/conv1x1_fused_fallback.hlsl main cs_6_6 "-DFUSE_TYPE=0 -DFUSE_MC=192")
add_hlsl_shader(conv1x1_fused_enc_mc256_fallback.dxil  shaders/conv1x1_fused_fallback.hlsl main cs_6_6 "-DFUSE_TYPE=0 -DFUSE_MC=256")
add_hlsl_shader(conv1x1_fused_dec0_mc128_fallback.dxil shaders/conv1x1_fused_fallback.hlsl main cs_6_6 "-DFUSE_TYPE=1 -DFUSE_MC=128")
add_hlsl_shader(conv1x1_fused_dec0_mc256_fallback.dxil shaders/conv1x1_fused_fallback.hlsl main cs_6_6 "-DFUSE_TYPE=1 -DFUSE_MC=256")
add_hlsl_shader(conv1x1_fused_dec_mc128_fallback.dxil  shaders/conv1x1_fused_fallback.hlsl main cs_6_6 "-DFUSE_TYPE=2 -DFUSE_MC=128")
add_hlsl_shader(conv1x1_fused_dec_mc192_fallback.dxil  shaders/conv1x1_fused_fallback.hlsl main cs_6_6 "-DFUSE_TYPE=2 -DFUSE_MC=192")
add_hlsl_shader(conv1x1_fused_dec_mc256_fallback.dxil  shaders/conv1x1_fused_fallback.hlsl main cs_6_6 "-DFUSE_TYPE=2 -DFUSE_MC=256")
add_hlsl_shader(pyramid_build_spatial.dxil     shaders/input_pyramid.hlsl    cs_build_all    cs_6_6  "-DPYRAMID_TEMPORAL=0")
add_hlsl_shader(pyramid_build_temporal.dxil    shaders/input_pyramid.hlsl    cs_build_all    cs_6_6  "-DPYRAMID_TEMPORAL=1")
add_hlsl_shader(output_filter_k5.dxil          shaders/output_filter.hlsl    main            cs_6_6  "-DOUTPUT_K=5")
add_hlsl_shader(output_filter_k3.dxil          shaders/output_filter.hlsl    main            cs_6_6  "-DOUTPUT_K=3")
add_hlsl_shader(sample_pathtrace_rayquery.dxil sample/shaders/pathtrace_rayquery.hlsl main   cs_6_6  "")
add_hlsl_shader(sample_present_tonemap.dxil    sample/shaders/present_tonemap.hlsl    main   cs_6_6  "")

add_custom_target(oidn3_dx12_shaders ALL DEPENDS ${ALL_SHADER_OUTPUTS})

# ---------------------------------------------------------------------------
# tinyexr + miniz (reused from OIDN 3 external/)
# ---------------------------------------------------------------------------
add_library(tinyexr_lib STATIC
  "${TINYEXR_DIR}/deps/miniz/miniz.c"
  "${TINYEXR_DIR}/tinyexr.cc"
)
target_include_directories(tinyexr_lib PUBLIC
  "${TINYEXR_DIR}"
  "${TINYEXR_DIR}/deps/miniz"
)
target_compile_definitions(tinyexr_lib PRIVATE TINYEXR_USE_MINIZ=1 _CRT_SECURE_NO_WARNINGS)
if(MSVC)
  target_compile_options(tinyexr_lib PRIVATE /W0)
endif()

# ---------------------------------------------------------------------------
# Standalone OIDN 3 DX12 Library
# ---------------------------------------------------------------------------
add_library(oidn3_dx12 STATIC
  src/tza_loader.cpp
  src/dx12_context.cpp
  src/kpunet_dx12.cpp
  src/cpu_reference.cpp
  src/image_io.cpp
)
add_dependencies(oidn3_dx12 oidn3_dx12_shaders)
target_include_directories(oidn3_dx12
  PUBLIC  "${CMAKE_SOURCE_DIR}/include"
  PRIVATE "${AGILITY_DIR}/include" "${CMAKE_SOURCE_DIR}/src"
)
target_compile_definitions(oidn3_dx12 PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
target_link_libraries(oidn3_dx12 PUBLIC tinyexr_lib d3d12 dxgi)

# ---------------------------------------------------------------------------
# CLI & Verification Tool
# ---------------------------------------------------------------------------
add_executable(oidn3_dx12_cli apps/oidn3_dx12_cli.cpp)
target_link_libraries(oidn3_dx12_cli PRIVATE oidn3_dx12 shell32 ole32)

# Copy Agility SDK 1.621.0, WARP 1.0.23, and compiled DXIL shaders next to executable
add_custom_command(TARGET oidn3_dx12_cli POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:oidn3_dx12_cli>/D3D12"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different "${AGILITY_DIR}/bin/x64/D3D12Core.dll" "$<TARGET_FILE_DIR:oidn3_dx12_cli>/D3D12/"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different "${AGILITY_DIR}/bin/x64/d3d12SDKLayers.dll" "$<TARGET_FILE_DIR:oidn3_dx12_cli>/D3D12/"
  COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:oidn3_dx12_cli>/WARP"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different "${WARP_DLL}" "$<TARGET_FILE_DIR:oidn3_dx12_cli>/WARP/"
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${SHADER_OUT_DIR}" "$<TARGET_FILE_DIR:oidn3_dx12_cli>/shaders"
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${SHADER_PDB_DIR}" "$<TARGET_FILE_DIR:oidn3_dx12_cli>/shader_pdbs"
)

# ---------------------------------------------------------------------------
# Weight-to-Weight Lite-A Temporal Distillation / Structured Pruning Tool
# ---------------------------------------------------------------------------
add_executable(distill_lite_tza tools/distill_lite_tza.cpp)
target_include_directories(distill_lite_tza PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(distill_lite_tza PRIVATE oidn3_dx12)
if(MSVC)
  target_compile_options(distill_lite_tza PRIVATE /O2 /arch:AVX2)
endif()

# ---------------------------------------------------------------------------
# Real-Time RayQuery Path Tracing + OIDN 3 Denoiser Sample
# ---------------------------------------------------------------------------
add_executable(oidn3_dx12_sample
  sample/main.cpp
  sample/raytrace_scene.cpp
)
target_include_directories(oidn3_dx12_sample PRIVATE "${AGILITY_DIR}/include")
target_link_libraries(oidn3_dx12_sample PRIVATE oidn3_dx12 d3d12 dxgi user32)

add_custom_command(TARGET oidn3_dx12_sample POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:oidn3_dx12_sample>/D3D12"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different "${AGILITY_DIR}/bin/x64/D3D12Core.dll" "$<TARGET_FILE_DIR:oidn3_dx12_sample>/D3D12/"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different "${AGILITY_DIR}/bin/x64/d3d12SDKLayers.dll" "$<TARGET_FILE_DIR:oidn3_dx12_sample>/D3D12/"
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${SHADER_OUT_DIR}" "$<TARGET_FILE_DIR:oidn3_dx12_sample>/shaders"
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${SHADER_PDB_DIR}" "$<TARGET_FILE_DIR:oidn3_dx12_sample>/shader_pdbs"
)
