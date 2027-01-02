#include "oidn3_dx12.h"
#include "dx12_context.h"
#include "tza_loader.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace oidn3_dx12 {

namespace {

inline float halfBitsToFloat(uint16_t h) {
  uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t e = (h >> 10) & 0x1Fu;
  uint32_t m = h & 0x03FFu;
  uint32_t fBits = 0u;
  if (e == 0u) {
    if (m != 0u) {
      e = 127u - 14u;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      fBits = s | (e << 23) | (m << 13);
    } else {
      fBits = s;
    }
  } else if (e == 31u) {
    fBits = s | 0x7F800000u | (m << 13);
  } else {
    fBits = s | ((e + (127u - 15u)) << 23) | (m << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &fBits, sizeof(out));
  return out;
}

inline uint32_t roundUp(uint32_t v, uint32_t align) {
  return ((v + align - 1u) / align) * align;
}

inline uint32_t ceilDiv(uint32_t a, uint32_t b) {
  return (a + b - 1u) / b;
}

float computePuNormScale() {
  constexpr float y = 65504.0f;
  constexpr float e = 1.92653254e-01f;
  constexpr float f = 6.26026094e-03f;
  constexpr float g = 9.98620152e-01f;
  float xMax = e * std::log(y + f) + g;
  return 1.0f / xMax;
}

struct ConvWeightsGpu {
  GpuBuffer weight;
  GpuBuffer scale;
  GpuBuffer bias;
  uint32_t IC = 0;
  uint32_t OC = 0;
  uint32_t OCPadded = 0;
  float residualScale = 0.0f;
  bool valid = false;
};

struct BlockWeightsGpu {
  ConvWeightsGpu spat;
  ConvWeightsGpu expd;
  ConvWeightsGpu proj;
  ConvWeightsGpu fe;
  uint32_t featC = 0;
  uint32_t featCPadded = 0;
};

// Constant buffer structs matching HLSL cbuffers bit-for-bit
struct AutoexposureCB {
  uint32_t imgW, imgH, imgC, numBinsW, numBinsH, numBins, groupCount;
  float smoothingWeight;
};

struct DisocclusionCB {
  uint32_t srcW, srcH, hwDepth, _pad0;
  float jitterX, jitterY, prevJitterX, prevJitterY;
  float motionScaleX, motionScaleY, disoccThreshold, depthM22;
  float depthM32, _pad1, _pad2, _pad3;
};

struct EmbedCB {
  uint32_t imgW, imgH, srcW, srcH, tileW, tileH, imgC, inCPadded;
  uint32_t temporal, hasAlbedo, hasNormal, useAutoExp;
  float fixedExposure, normScale, jitterX, jitterY;
  float invScaleX, invScaleY, upscaleX, upscaleY;
  float motionScaleX, motionScaleY;
  uint32_t _pad0, _pad1;
};

struct Conv3x3CB {
  uint32_t H, W, IC, OC, hasUpSrc, upH, upW, _pad0;
};

struct Conv1x1CB {
  uint32_t H, W, IC, OC, OCPadded, mode, featCPadded;
  float resScale;
};

struct Conv1x1FusedCB {
  uint32_t H, W, IC, MC, OC, feOC, feOCPadded, featCPadded;
  float resScale;
  uint32_t _pad0, _pad1, _pad2;
};

struct PyramidCB {
  uint32_t imgW, imgH, srcW, srcH, tileW, tileH, imgC, temporal;
  uint32_t featCPadded, demodulate, hasSpecAlbedo;
  float accumScale, jitterX, jitterY, invScaleX, invScaleY;
  float upscaleX, upscaleY, demodEps;
  uint32_t _pad0;
};

struct OutputFilterCB {
  uint32_t fineW, fineH, coarseW, coarseH;
  uint32_t imgW, imgH, imgC, K;
  uint32_t featCPadded, hasCoarse, isFinest, storeHistory;
  uint32_t demodulate, _pad0, _pad1, _pad2;
};

} // namespace

struct Denoiser::Impl {
  Dx12Context ctx;
  FilterMode mode = FilterMode::Spatial;
  bool enableFusion = true;
  bool enableDemodulate = false;
  uint32_t filterK = 5;
  float accumScale = 1.0f;
  float disoccThreshold = 0.0125f;
  float puNormScale = computePuNormScale();

  // Pipelines & Root Signatures
  ComPtr<ID3D12RootSignature> rsAutoExp, rsDisocc, rsEmbed, rsConv3x3, rsConv1x1, rsConv1x1Fused, rsPyramid, rsOutput;
  ComPtr<ID3D12PipelineState> psoAutoExpDown, psoAutoExpRed, psoAutoExpFinal;
  ComPtr<ID3D12PipelineState> psoDisocc;
  ComPtr<ID3D12PipelineState> psoEmbed;
  ComPtr<ID3D12PipelineState> psoConv3x3;
  ComPtr<ID3D12PipelineState> psoConv3x3Ic32Oc128;
  ComPtr<ID3D12PipelineState> psoConv3x3Ic128Oc128;
  ComPtr<ID3D12PipelineState> psoConv3x3Oc96;
  ComPtr<ID3D12PipelineState> psoConv3x3Oc64;
  ComPtr<ID3D12PipelineState> psoConv3x3Oc48;
  ComPtr<ID3D12PipelineState> psoConv3x3UpSrc;
  ComPtr<ID3D12PipelineState> psoConv3x3UpSrcIc128Oc128;
  ComPtr<ID3D12PipelineState> psoConv3x3UpSrcOc96;
  ComPtr<ID3D12PipelineState> psoConv3x3UpSrcOc64;
  ComPtr<ID3D12PipelineState> psoConv3x3UpSrcOc48;
  ComPtr<ID3D12PipelineState> psoConv1x1;
  ComPtr<ID3D12PipelineState> psoConv1x1M0Oc256;
  ComPtr<ID3D12PipelineState> psoConv1x1M1Oc128;
  ComPtr<ID3D12PipelineState> psoConv1x1M2Oc128;
  ComPtr<ID3D12PipelineState> psoConv1x1FusedEnc96;
  ComPtr<ID3D12PipelineState> psoConv1x1FusedEnc128;
  ComPtr<ID3D12PipelineState> psoConv1x1FusedEnc192;
  ComPtr<ID3D12PipelineState> psoConv1x1FusedEnc256;
  ComPtr<ID3D12PipelineState> psoConv1x1FusedDec0_128;
  ComPtr<ID3D12PipelineState> psoConv1x1FusedDec0_256;
  ComPtr<ID3D12PipelineState> psoConv1x1FusedDec128;
  ComPtr<ID3D12PipelineState> psoConv1x1FusedDec192;
  ComPtr<ID3D12PipelineState> psoConv1x1FusedDec256;
  ComPtr<ID3D12PipelineState> psoMaxPool;
  ComPtr<ID3D12PipelineState> psoPyrBuildAll;
  ComPtr<ID3D12PipelineState> psoOutputFilter;

  // Weights
  uint32_t embedInC = 0;
  uint32_t embedInCPadded = 16;
  uint32_t embedMidC = 64;
  uint32_t embedOutC = 32;
  bool useThreadEmbed = false;
  GpuBuffer embedWeightA, embedBiasA, embedWeightB, embedBiasB;
  bool useThreadDec0 = false;
  uint32_t dec0ExpdTileBytes = 0, dec0FeTileBytes = 0;
  GpuBuffer dec0ExpdMulOpt, dec0FeMulOpt;
  ComPtr<ID3D12PipelineState> psoConv1x1FusedDec0Thread;
  BlockWeightsGpu enc0, enc1, enc2, enc3, enc4a, enc4b, dec3, dec2, dec1, dec0;

  // Resolution-dependent working buffers
  uint32_t allocImgW = 0, allocImgH = 0, allocSrcW = 0, allocSrcH = 0, allocImgC = 0;
  uint32_t tileW = 0, tileH = 0;

  GpuBuffer dummyBuf;
  // Input staging buffers
  GpuBuffer bufColor, bufAlbedo, bufSpecAlbedo, bufNormal, bufRoughness, bufDepth, bufMotion;
  GpuBuffer bufOutput;

  // Autoexposure buffers
  GpuBuffer bufAeBins, bufAeSums, bufAeCounts, bufAeResult;

  // Temporal recurrence & optional demodulation buffers
  GpuBuffer bufDilatedMDS, bufPrevDepthA, bufPrevDepthB;
  GpuBuffer bufHistOutput, bufHistHidden, bufWarpedPrev, bufWarpedHid;
  GpuBuffer bufDemodAlbedoA, bufDemodAlbedoB;
  int frameIndex = 0;
  float prevJitterX = 0.0f, prevJitterY = 0.0f;
  bool prevAutoExp = false;

  // U-Net activation & feature buffers
  GpuBuffer bufSkip0, bufSkip1, bufSkip2, bufSkip3;
  GpuBuffer bufEnc3Out, bufEnc4aOut, bufEnc4bOut;
  GpuBuffer bufDec3Out, bufDec2Out, bufDec1Out;
  GpuBuffer bufTmpSpat, bufTmpExpd, bufTmpProj;
  GpuBuffer bufFe[5];
  GpuBuffer bufPyr[5];
  GpuBuffer bufFilt[5];

  // Upload RowMajor weight tensor:
  // - When LinearAlgebra is active: convert to ColumnMajor on GPU via ConvertLinearAlgebraMatrix.
  // - When SM 6.6 Fallback is active (INT8 convs, elemBytes==1): pack to ColumnMajor [batch][OC][IC]
  //   and append int32_t offset[OC] = 128 * sum_{batch,ic} w for bit-exact DP4A (dot4add_i8packed).
  GpuBuffer uploadAndConvertWeight(const void* rowMajorData, uint32_t numRows, uint32_t numCols,
                                   uint32_t elemBytes, uint32_t batchCount, bool appendDp4aOffset = false) {
    const uint64_t totalBytes = static_cast<uint64_t>(batchCount) * numRows * numCols * elemBytes;
    if (!ctx.info().usingLinAlg) {
      if (appendDp4aOffset && elemBytes == 1u) {
        const int8_t* src = static_cast<const int8_t*>(rowMajorData);
        const uint64_t offsetBytes = static_cast<uint64_t>(numCols) * sizeof(int32_t);
        std::vector<uint8_t> packed(static_cast<size_t>(totalBytes + offsetBytes), 0);
        std::vector<int32_t> sums(numCols, 0);
        const size_t matElems = static_cast<size_t>(numRows) * numCols;
        for (uint32_t b = 0; b < batchCount; ++b) {
          const int8_t* sMat = src + b * matElems;
          int8_t* dMat = reinterpret_cast<int8_t*>(packed.data() + b * matElems);
          for (uint32_t r = 0; r < numRows; ++r) {
            for (uint32_t c = 0; c < numCols; ++c) {
              int8_t v = sMat[static_cast<size_t>(r) * numCols + c];
              dMat[static_cast<size_t>(c) * numRows + r] = v;
              sums[c] += static_cast<int32_t>(v);
            }
          }
        }
        int32_t* dstOff = reinterpret_cast<int32_t*>(packed.data() + totalBytes);
        for (uint32_t c = 0; c < numCols; ++c) dstOff[c] = sums[c] * 128;

        GpuBuffer buf = ctx.createDefaultBuffer(packed.size(), false);
        ctx.uploadBufferSync(buf, packed.data(), packed.size());
        return buf;
      }
      GpuBuffer buf = ctx.createDefaultBuffer(totalBytes, false);
      ctx.uploadBufferSync(buf, rowMajorData, totalBytes);
      return buf;
    }

    // For LinearAlgebra conv weights (INT8 elemBytes==1 or FP16 elemBytes==2, IC multiple of 16):
    // Pack into K-sliced ColumnMajor [IC/16][batch][OC][16] so each 16x16 WMMA B-tile
    // is contiguous (256B for INT8, 512B for FP16; stride = 16*elemBytes) instead of spanning 16 cachelines.
    if ((elemBytes == 1u || elemBytes == 2u) && (numRows % 16u) == 0u) {
      const uint8_t* srcBytes = static_cast<const uint8_t*>(rowMajorData);
      std::vector<uint8_t> packed(static_cast<size_t>(totalBytes));
      const size_t matElems = static_cast<size_t>(numRows) * numCols;
      const uint32_t kSlices = numRows >> 4;
      for (uint32_t ks = 0; ks < kSlices; ++ks) {
        for (uint32_t b = 0; b < batchCount; ++b) {
          const uint8_t* sMat = srcBytes + static_cast<size_t>(b) * matElems * elemBytes;
          uint8_t* dSlice = packed.data() + (static_cast<size_t>(ks) * batchCount + b) * numCols * 16u * elemBytes;
          for (uint32_t c = 0; c < numCols; ++c) {
            uint8_t* dCol = dSlice + static_cast<size_t>(c) * 16u * elemBytes;
            for (uint32_t kl = 0; kl < 16u; ++kl) {
              std::memcpy(dCol + kl * elemBytes,
                          sMat + (static_cast<size_t>(ks * 16u + kl) * numCols + c) * elemBytes,
                          elemBytes);
            }
          }
        }
      }
      GpuBuffer dst = ctx.createDefaultBuffer(totalBytes, false);
      ctx.uploadBufferSync(dst, packed.data(), totalBytes);
      return dst;
    }

    GpuBuffer srcRow = ctx.createDefaultBuffer(totalBytes, false);
    ctx.uploadBufferSync(srcRow, rowMajorData, totalBytes);
    GpuBuffer dstCol = ctx.createDefaultBuffer(totalBytes, true);
    if (ctx.convertMatrixRowToColMajor(srcRow, dstCol, numRows, numCols, elemBytes, batchCount)) {
      return dstCol;
    }

    // Graceful CPU transpose fallback if ConvertLinearAlgebraMatrix is unavailable
    const uint8_t* srcBytes = static_cast<const uint8_t*>(rowMajorData);
    std::vector<uint8_t> colData(static_cast<size_t>(totalBytes));
    const size_t matElems = static_cast<size_t>(numRows) * numCols;
    for (uint32_t b = 0; b < batchCount; ++b) {
      const uint8_t* sMat = srcBytes + b * matElems * elemBytes;
      uint8_t* dMat = colData.data() + b * matElems * elemBytes;
      for (uint32_t r = 0; r < numRows; ++r) {
        for (uint32_t c = 0; c < numCols; ++c) {
          std::memcpy(dMat + (static_cast<size_t>(c) * numRows + r) * elemBytes,
                      sMat + (static_cast<size_t>(r) * numCols + c) * elemBytes,
                      elemBytes);
        }
      }
    }
    ctx.uploadBufferSync(dstCol, colData.data(), totalBytes);
    return dstCol;
  }

  void uploadConv(ConvWeightsGpu& dst, const TzaArchive& tza, const std::string& prefix,
                  bool is3x3, bool hasResidual) {
    const auto& w = tza.get(prefix + ".weight");
    const auto& s = tza.get(prefix + ".scale");
    const auto& b = tza.get(prefix + ".bias");
    dst.OC = static_cast<uint32_t>(w.dims[0]);
    dst.IC = static_cast<uint32_t>(w.dims[1]);
    dst.OCPadded = roundUp(dst.OC, 16u);
    dst.valid = true;

    const uint32_t batchCount = is3x3 ? 9u : 1u;
    std::vector<int8_t> wPack = is3x3 ? repackWeight3x3I8(w, static_cast<int>(dst.OCPadded))
                                      : repackWeight1x1I8(w, static_cast<int>(dst.OCPadded));
    dst.weight = uploadAndConvertWeight(wPack.data(), dst.IC, dst.OCPadded, 1u, batchCount, true);
    auto sPad = padFloat1D(s, static_cast<int>(dst.OCPadded));
    auto bPad = padFloat1D(b, static_cast<int>(dst.OCPadded));

    dst.scale  = ctx.createDefaultBuffer(sPad.size() * sizeof(float), false);
    dst.bias   = ctx.createDefaultBuffer(bPad.size() * sizeof(float), false);
    ctx.uploadBufferSync(dst.scale,  sPad.data(),  sPad.size() * sizeof(float));
    ctx.uploadBufferSync(dst.bias,   bPad.data(),  bPad.size() * sizeof(float));

    if (hasResidual) {
      dst.residualScale = tza.getScalarFloat(prefix + ".residual_scale", 1.0f);
    }
  }

  void uploadBlock(BlockWeightsGpu& blk, const TzaArchive& tza, const std::string& name,
                   bool hasExpd, bool hasProj, bool hasFe) {
    uploadConv(blk.spat, tza, name + ".spat_conv", true, false);
    if (hasExpd) uploadConv(blk.expd, tza, name + ".expd_conv", false, false);
    if (hasProj) uploadConv(blk.proj, tza, name + ".proj_conv", false, true);
    if (hasFe) {
      uploadConv(blk.fe, tza, name + ".fe_conv", false, false);
      blk.featC = blk.fe.OC / 4u;
      blk.featCPadded = roundUp(blk.featC, 4u);
    }
  }

  void init(const DeviceConfig& config, FilterMode filterMode, const std::string& tzaPath) {
    mode = filterMode;
    enableFusion = config.enableFusion;
    enableDemodulate = config.enableDemodulate;
    filterK = (mode == FilterMode::Temporal) ? 3u : 5u;

    ctx.init(config);
    dummyBuf = ctx.createDefaultBuffer(256, true);
    ctx.zeroBuffer(dummyBuf);

    const std::string dir = config.shaderDir + "/";
    const bool useLinAlg = ctx.info().usingLinAlg;
    const std::string laSuffix = std::string("_linalg") + (ctx.info().usingWaveScope ? "_wave.dxil" : "_tg.dxil");

    // Root signatures (exact match with HLSL bindings)
    rsAutoExp = ctx.createComputeRootSignature(1, 4, sizeof(AutoexposureCB) / 4);
    rsDisocc  = ctx.createComputeRootSignature(3, 2, sizeof(DisocclusionCB) / 4);
    rsEmbed   = ctx.createComputeRootSignature(14, 3, sizeof(EmbedCB) / 4);
    rsConv3x3      = ctx.createComputeRootSignature(5, 1, sizeof(Conv3x3CB) / 4);
    rsConv1x1      = ctx.createComputeRootSignature(5, 1, sizeof(Conv1x1CB) / 4);
    rsConv1x1Fused = ctx.createComputeRootSignature(10, 2, sizeof(Conv1x1FusedCB) / 4);
    rsPyramid      = ctx.createComputeRootSignature(8, 7, sizeof(PyramidCB) / 4);
    rsOutput       = ctx.createComputeRootSignature(4, 3, sizeof(OutputFilterCB) / 4);

    psoAutoExpDown  = ctx.createComputePsoFromFile(rsAutoExp.Get(), dir + "autoexposure_downsample.dxil");
    psoAutoExpRed   = ctx.createComputePsoFromFile(rsAutoExp.Get(), dir + "autoexposure_reduce.dxil");
    psoAutoExpFinal = ctx.createComputePsoFromFile(rsAutoExp.Get(), dir + "autoexposure_reduce_final.dxil");
    psoDisocc       = ctx.createComputePsoFromFile(rsDisocc.Get(),  dir + "disocclusion.dxil");
    if (useLinAlg && ctx.info().usingWaveScope) {
      const std::string modeTag = (mode == FilterMode::Temporal) ? "_temporal" : "_spatial";
      psoEmbed = ctx.createComputePsoFromFile(
          rsEmbed.Get(), dir + "embed_linalg" + modeTag + "_wave.dxil");
      psoConv3x3 = ctx.createComputePsoFromFile(
          rsConv3x3.Get(), dir + "conv3x3_linalg_wave.dxil");
      psoConv3x3Ic32Oc128 = ctx.createComputePsoFromFile(
          rsConv3x3.Get(), dir + "conv3x3_linalg_ic32_oc128_wave.dxil");
      psoConv3x3Ic128Oc128 = ctx.createComputePsoFromFile(
          rsConv3x3.Get(), dir + "conv3x3_linalg_ic128_oc128_wave.dxil");
      psoConv3x3Oc96 = ctx.createComputePsoFromFile(
          rsConv3x3.Get(), dir + "conv3x3_linalg_oc96_wave.dxil");
      psoConv3x3Oc64 = ctx.createComputePsoFromFile(
          rsConv3x3.Get(), dir + "conv3x3_linalg_oc64_wave.dxil");
      psoConv3x3Oc48 = ctx.createComputePsoFromFile(
          rsConv3x3.Get(), dir + "conv3x3_linalg_oc48_wave.dxil");
      psoConv3x3UpSrc = ctx.createComputePsoFromFile(
          rsConv3x3.Get(), dir + "conv3x3_linalg_upsrc_wave.dxil");
      psoConv3x3UpSrcIc128Oc128 = ctx.createComputePsoFromFile(
          rsConv3x3.Get(), dir + "conv3x3_linalg_upsrc_ic128_oc128_wave.dxil");
      psoConv3x3UpSrcOc96 = ctx.createComputePsoFromFile(
          rsConv3x3.Get(), dir + "conv3x3_linalg_upsrc_oc96_wave.dxil");
      psoConv3x3UpSrcOc64 = ctx.createComputePsoFromFile(
          rsConv3x3.Get(), dir + "conv3x3_linalg_upsrc_oc64_wave.dxil");
      psoConv3x3UpSrcOc48 = ctx.createComputePsoFromFile(
          rsConv3x3.Get(), dir + "conv3x3_linalg_upsrc_oc48_wave.dxil");
      psoConv1x1 = ctx.createComputePsoFromFile(
          rsConv1x1.Get(), dir + "conv1x1_linalg_m0_oc128_wave.dxil");
      psoConv1x1M0Oc256 = ctx.createComputePsoFromFile(
          rsConv1x1.Get(), dir + "conv1x1_linalg_m0_oc256_wave.dxil");
      psoConv1x1M1Oc128 = ctx.createComputePsoFromFile(
          rsConv1x1.Get(), dir + "conv1x1_linalg_m1_oc128_wave.dxil");
      psoConv1x1M2Oc128 = ctx.createComputePsoFromFile(
          rsConv1x1.Get(), dir + "conv1x1_linalg_m2_oc128_wave.dxil");
      psoConv1x1FusedEnc96 = ctx.createComputePsoFromFile(
          rsConv1x1Fused.Get(), dir + "conv1x1_fused_enc_mc96_wave.dxil");
      psoConv1x1FusedEnc128 = ctx.createComputePsoFromFile(
          rsConv1x1Fused.Get(), dir + "conv1x1_fused_enc_mc128_wave.dxil");
      psoConv1x1FusedEnc192 = ctx.createComputePsoFromFile(
          rsConv1x1Fused.Get(), dir + "conv1x1_fused_enc_mc192_wave.dxil");
      psoConv1x1FusedEnc256 = ctx.createComputePsoFromFile(
          rsConv1x1Fused.Get(), dir + "conv1x1_fused_enc_mc256_wave.dxil");
      psoConv1x1FusedDec0_128 = ctx.createComputePsoFromFile(
          rsConv1x1Fused.Get(), dir + "conv1x1_fused_dec0_mc128_wave.dxil");
      psoConv1x1FusedDec0_256 = ctx.createComputePsoFromFile(
          rsConv1x1Fused.Get(), dir + "conv1x1_fused_dec0_mc256_wave.dxil");
      psoConv1x1FusedDec128 = ctx.createComputePsoFromFile(
          rsConv1x1Fused.Get(), dir + "conv1x1_fused_dec_mc128_wave.dxil");
      psoConv1x1FusedDec192 = ctx.createComputePsoFromFile(
          rsConv1x1Fused.Get(), dir + "conv1x1_fused_dec_mc192_wave.dxil");
      psoConv1x1FusedDec256 = ctx.createComputePsoFromFile(
          rsConv1x1Fused.Get(), dir + "conv1x1_fused_dec_mc256_wave.dxil");
    } else {
      const std::string modeTag = (mode == FilterMode::Temporal) ? "_temporal" : "_spatial";
      psoEmbed = ctx.createComputePsoFromFile(
          rsEmbed.Get(), dir + (useLinAlg ? ("embed" + laSuffix) : ("embed_fallback" + modeTag + ".dxil")));
      psoConv3x3 = ctx.createComputePsoFromFile(
          rsConv3x3.Get(), dir + (useLinAlg ? ("conv3x3" + laSuffix) : "conv3x3_fallback.dxil"));
      psoConv1x1 = ctx.createComputePsoFromFile(
          rsConv1x1.Get(), dir + (useLinAlg ? ("conv1x1" + laSuffix) : "conv1x1_fallback.dxil"));
      if (!useLinAlg) {
        psoConv1x1FusedEnc128 = ctx.createComputePsoFromFile(
            rsConv1x1Fused.Get(), dir + "conv1x1_fused_enc_mc128_fallback.dxil");
        psoConv1x1FusedEnc192 = ctx.createComputePsoFromFile(
            rsConv1x1Fused.Get(), dir + "conv1x1_fused_enc_mc192_fallback.dxil");
        psoConv1x1FusedEnc256 = ctx.createComputePsoFromFile(
            rsConv1x1Fused.Get(), dir + "conv1x1_fused_enc_mc256_fallback.dxil");
        psoConv1x1FusedDec0_128 = ctx.createComputePsoFromFile(
            rsConv1x1Fused.Get(), dir + "conv1x1_fused_dec0_mc128_fallback.dxil");
        psoConv1x1FusedDec0_256 = ctx.createComputePsoFromFile(
            rsConv1x1Fused.Get(), dir + "conv1x1_fused_dec0_mc256_fallback.dxil");
        psoConv1x1FusedDec128 = ctx.createComputePsoFromFile(
            rsConv1x1Fused.Get(), dir + "conv1x1_fused_dec_mc128_fallback.dxil");
        psoConv1x1FusedDec192 = ctx.createComputePsoFromFile(
            rsConv1x1Fused.Get(), dir + "conv1x1_fused_dec_mc192_fallback.dxil");
        psoConv1x1FusedDec256 = ctx.createComputePsoFromFile(
            rsConv1x1Fused.Get(), dir + "conv1x1_fused_dec_mc256_fallback.dxil");
      }
    }
    psoMaxPool      = ctx.createComputePsoFromFile(rsConv1x1.Get(), dir + "maxpool2x2.dxil");
    psoPyrBuildAll  = ctx.createComputePsoFromFile(
        rsPyramid.Get(), dir + ((mode == FilterMode::Temporal) ? "pyramid_build_temporal.dxil" : "pyramid_build_spatial.dxil"));
    psoOutputFilter = ctx.createComputePsoFromFile(
        rsOutput.Get(), dir + ((filterK == 3u) ? "output_filter_k3.dxil" : "output_filter_k5.dxil"));

    // Load TZA weights
    TzaArchive tza = loadTzaFile(tzaPath);
    if (mode == FilterMode::Temporal) {
      accumScale = tza.getScalarFloat("accum_scale", 1.0f);
      disoccThreshold = tza.getScalarFloat("disocclusion_threshold", 0.0125f);
    }

    const auto& wA = tza.get("embed.conv_a.weight");
    const auto& bA = tza.get("embed.conv_a.bias");
    const auto& wB = tza.get("embed.conv_b.weight");
    const auto& bB = tza.get("embed.conv_b.bias");

    embedInC = static_cast<uint32_t>(wA.dims[1]);
    embedInCPadded = roundUp(embedInC, 16u);
    embedMidC = static_cast<uint32_t>(wA.dims[0]);
    embedOutC = static_cast<uint32_t>(wB.dims[0]);
    const bool isLiteBEmbed = (embedMidC == 32u && embedOutC == 16u && mode == FilterMode::Temporal);
    const bool isLiteEmbed  = (embedOutC == 16u && mode == FilterMode::Temporal);
    const std::string embedVariantTag = (mode == FilterMode::Temporal)
        ? (isLiteBEmbed ? "_temporal_mc32_oc16" : (isLiteEmbed ? "_temporal_oc16" : "_temporal"))
        : "_spatial";
    if (isLiteEmbed) {
      if (useLinAlg && ctx.info().usingWaveScope) {
        psoEmbed = ctx.createComputePsoFromFile(
            rsEmbed.Get(), dir + "embed_linalg" + embedVariantTag + "_wave.dxil");
      } else if (!useLinAlg) {
        psoEmbed = ctx.createComputePsoFromFile(
            rsEmbed.Get(), dir + "embed_fallback" + embedVariantTag + ".dxil");
      }
    }
    auto wAPack = repackWeight1x1F16(wA, static_cast<int>(embedInCPadded), static_cast<int>(embedMidC));
    auto wBPack = repackWeight1x1F16(wB, static_cast<int>(embedMidC), static_cast<int>(embedOutC));

    useThreadEmbed = false;
    if (config.enableThreadMulOptF16 && useLinAlg && ctx.info().usingWaveScope &&
        ctx.info().supportsThreadMulOptF16) {
      GpuBuffer mulA, mulB;
      uint32_t szA = 0, szB = 0;
      // wAPack is [IC_padded][embedMidC] RowMajor == [embedMidC][IC_padded] ColumnMajor (stride = embedMidC * 2)
      bool okA = ctx.convertMatrixToMulOptimal(
          wAPack.data(), embedMidC, embedInCPadded, 2u, false,
          D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_COLUMN_MAJOR, embedMidC * 2u, mulA, szA);
      bool okB = okA && ctx.convertMatrixToMulOptimal(
          wBPack.data(), embedOutC, embedMidC, 2u, false,
          D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_COLUMN_MAJOR, embedOutC * 2u, mulB, szB);
      if (okA && okB) {
        try {
          psoEmbed = ctx.createComputePsoFromFile(
              rsEmbed.Get(), dir + "embed_linalg" + embedVariantTag + "_thread.dxil");
          embedWeightA = std::move(mulA);
          embedWeightB = std::move(mulB);
          useThreadEmbed = true;
          ctx.mutableInfo().usingThreadMulOptF16 = true;
        } catch (...) {
          useThreadEmbed = false;
        }
      }
    }
    if (!useThreadEmbed) {
      if (!useLinAlg) {
        // Pre-unpack F16 embed weights to F32 for SM 6.6 fallback so wave-uniform
        // ByteAddressBuffer.Load4 hits scalar L0/constant cache directly into SGPRs.
        std::vector<float> wAF32(wAPack.size());
        for (size_t i = 0; i < wAPack.size(); ++i) wAF32[i] = halfBitsToFloat(wAPack[i]);
        std::vector<float> wBF32(wBPack.size());
        for (size_t i = 0; i < wBPack.size(); ++i) wBF32[i] = halfBitsToFloat(wBPack[i]);
        embedWeightA = ctx.createDefaultBuffer(wAF32.size() * sizeof(float), false);
        embedWeightB = ctx.createDefaultBuffer(wBF32.size() * sizeof(float), false);
        ctx.uploadBufferSync(embedWeightA, wAF32.data(), wAF32.size() * sizeof(float));
        ctx.uploadBufferSync(embedWeightB, wBF32.data(), wBF32.size() * sizeof(float));
      } else {
        embedWeightA = uploadAndConvertWeight(wAPack.data(), embedInCPadded, embedMidC, 2u, 1u);
        embedWeightB = uploadAndConvertWeight(wBPack.data(), embedMidC, embedOutC, 2u, 1u);
      }
    }
    embedBiasA   = ctx.createDefaultBuffer(bA.bytes.size(), false);
    embedBiasB   = ctx.createDefaultBuffer(bB.bytes.size(), false);
    ctx.uploadBufferSync(embedBiasA, bA.bytes.data(), bA.bytes.size());
    ctx.uploadBufferSync(embedBiasB, bB.bytes.data(), bB.bytes.size());

    uploadBlock(enc0,  tza, "enc0",  true,  true,  false);
    uploadBlock(enc1,  tza, "enc1",  true,  true,  false);
    uploadBlock(enc2,  tza, "enc2",  true,  true,  false);
    uploadBlock(enc3,  tza, "enc3",  true,  true,  false);
    uploadBlock(enc4a, tza, "enc4a", false, false, false);
    uploadBlock(enc4b, tza, "enc4b", false, false, true);
    uploadBlock(dec3,  tza, "dec3",  true,  true,  true);
    uploadBlock(dec2,  tza, "dec2",  true,  true,  true);
    uploadBlock(dec1,  tza, "dec1",  true,  true,  true);
    uploadBlock(dec0,  tza, "dec0",  true,  false, true);

    // Opt-in MatrixScope::Thread + MulOptimal (U8 x I8 -> I32) path for dec0.fused_expd_fe
    // Enabled via DeviceConfig::enableThreadMulOptI8 / CLI --thread-mulopt-i8.
    useThreadDec0 = false;
    if (config.enableThreadMulOptI8 && enableFusion && useLinAlg &&
        ctx.info().supportsThreadMulOptI8 &&
        dec0.expd.IC == 128u && dec0.expd.OC == 256u && (dec0.fe.OCPadded % 32u) == 0u) {
      const auto& wExpd = tza.get("dec0.expd_conv.weight"); // [256, 128, 1, 1] I8 RowMajor
      const auto& wFe   = tza.get("dec0.fe_conv.weight");   // [feOC, 256, 1, 1] I8 RowMajor
      const int8_t* expdSrc = reinterpret_cast<const int8_t*>(wExpd.bytes.data());
      const uint32_t feBlocks = dec0.fe.OCPadded / 32u;
      std::vector<int8_t> feTiles(static_cast<size_t>(feBlocks) * 2u * 32u * 128u, 0);
      const int8_t* feSrc = reinterpret_cast<const int8_t*>(wFe.bytes.data());
      for (uint32_t ob = 0; ob < feBlocks; ++ob) {
        for (uint32_t kh = 0; kh < 2u; ++kh) {
          int8_t* dst = feTiles.data() + static_cast<size_t>(ob * 2u + kh) * 32u * 128u;
          for (uint32_t r = 0; r < 32u; ++r) {
            uint32_t oc = ob * 32u + r;
            if (oc < dec0.fe.OC) {
              std::memcpy(dst + r * 128u, feSrc + static_cast<size_t>(oc) * 256u + kh * 128u, 128u);
            }
          }
        }
      }
      GpuBuffer mulE, mulF;
      uint32_t szE = 0, szF = 0;
      bool okE = ctx.convertMatrixToMulOptimal(
          expdSrc, 32u, 128u, 1u, true,
          D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR, 128u, mulE, szE, 8u);
      bool okF = okE && ctx.convertMatrixToMulOptimal(
          feTiles.data(), 32u, 128u, 1u, true,
          D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR, 128u, mulF, szF, feBlocks * 2u);
      if (okE && okF) {
        try {
          psoConv1x1FusedDec0Thread = ctx.createComputePsoFromFile(
              rsConv1x1Fused.Get(), dir + "conv1x1_fused_dec0_thread.dxil");
          dec0ExpdMulOpt = std::move(mulE);
          dec0FeMulOpt   = std::move(mulF);
          dec0ExpdTileBytes = szE;
          dec0FeTileBytes   = szF;
          useThreadDec0 = true;
          ctx.mutableInfo().usingThreadMulOptI8 = true;
        } catch (...) {
          useThreadDec0 = false;
        }
      }
    }

    bufAeResult = ctx.createDefaultBuffer(sizeof(float), true);
    float initExp = 1.0f;
    ctx.uploadBufferSync(bufAeResult, &initExp, sizeof(float));
  }

  void ensureBuffers(uint32_t imgW, uint32_t imgH, uint32_t srcW, uint32_t srcH, uint32_t imgC,
                     bool allocHostIO = true) {
    if (imgW == allocImgW && imgH == allocImgH && srcW == allocSrcW && srcH == allocSrcH &&
        imgC == allocImgC && (!allocHostIO || bufColor.resource))
      return;

    allocImgW = imgW; allocImgH = imgH;
    allocSrcW = srcW; allocSrcH = srcH;
    allocImgC = imgC;

    tileH = roundUp(imgH, 32u);
    tileW = std::max(roundUp(imgW, 32u), 64u);

    const uint64_t srcPix = static_cast<uint64_t>(srcW) * srcH;
    const uint64_t dstPix = static_cast<uint64_t>(imgW) * imgH;

    if (allocHostIO) {
      bufColor  = ctx.createDefaultBuffer(srcPix * imgC * sizeof(float), false);
      bufAlbedo = ctx.createDefaultBuffer(srcPix * 3 * sizeof(float), false);
      bufNormal = ctx.createDefaultBuffer(srcPix * 3 * sizeof(float), false);
      bufOutput = ctx.createDefaultBuffer(dstPix * imgC * sizeof(float), true);
    }

    // Autoexposure scratch
    uint32_t binsW = ceilDiv(srcW, 16u);
    uint32_t binsH = ceilDiv(srcH, 16u);
    uint32_t numBins = binsW * binsH;
    uint32_t aeGroups = std::min(ceilDiv(numBins, 256u), 256u);
    bufAeBins   = ctx.createDefaultBuffer(numBins * sizeof(float), true);
    bufAeSums   = ctx.createDefaultBuffer(aeGroups * sizeof(float), true);
    bufAeCounts = ctx.createDefaultBuffer(aeGroups * sizeof(int32_t), true);

    if (mode == FilterMode::Temporal) {
      if (allocHostIO) {
        bufSpecAlbedo = ctx.createDefaultBuffer(srcPix * 3 * sizeof(float), false);
        bufRoughness  = ctx.createDefaultBuffer(srcPix * 1 * sizeof(float), false);
        bufDepth      = ctx.createDefaultBuffer(srcPix * 1 * sizeof(float), false);
        bufMotion     = ctx.createDefaultBuffer(srcPix * 3 * sizeof(float), false);
      }

      bufDilatedMDS = ctx.createDefaultBuffer(srcPix * 4 * sizeof(float), true);
      bufPrevDepthA = ctx.createDefaultBuffer(srcPix * sizeof(float), true);
      bufPrevDepthB = ctx.createDefaultBuffer(srcPix * sizeof(float), true);
      // Packed FP16x4 (uint2 = 8 B/px) for temporal history & warped buffers (-50% bandwidth, bit-exact)
      bufHistOutput = ctx.createDefaultBuffer(dstPix * 4 * sizeof(uint16_t), true);
      bufHistHidden = ctx.createDefaultBuffer(dstPix * 4 * sizeof(uint16_t), true);
      bufWarpedPrev = ctx.createDefaultBuffer(dstPix * 4 * sizeof(uint16_t), true);
      bufWarpedHid  = ctx.createDefaultBuffer(dstPix * 4 * sizeof(uint16_t), true);
    }
    bufDemodAlbedoA = ctx.createDefaultBuffer(dstPix * 4 * sizeof(uint16_t), true);
    bufDemodAlbedoB = ctx.createDefaultBuffer(dstPix * 4 * sizeof(uint16_t), true);

    // U-Net level sizes (add 64 extra padding pixels to every U8 activation buffer so tiled loads never read OOB)
    auto makeActBuf = [&](uint32_t h, uint32_t w, uint32_t c) {
      uint64_t bytes = (static_cast<uint64_t>(h) * w + 64ull) * c;
      auto b = ctx.createDefaultBuffer(bytes, true);
      ctx.zeroBuffer(b);
      return b;
    };

    uint32_t h0 = tileH >> 1, w0 = tileW >> 1;
    uint32_t h1 = h0 >> 1,    w1 = w0 >> 1;
    uint32_t h2 = h1 >> 1,    w2 = w1 >> 1;
    uint32_t h3 = h2 >> 1,    w3 = w2 >> 1;
    uint32_t h4 = h3 >> 1,    w4 = w3 >> 1;

    bufSkip0    = makeActBuf(h0, w0, embedOutC * 4u);
    bufSkip1    = makeActBuf(h1, w1, enc0.proj.OC);
    bufSkip2    = makeActBuf(h2, w2, enc1.proj.OC);
    bufSkip3    = makeActBuf(h3, w3, enc2.proj.OC);
    bufEnc3Out  = makeActBuf(h4, w4, enc3.proj.OC);
    bufEnc4aOut = makeActBuf(h4, w4, enc4a.spat.OC);
    bufEnc4bOut = makeActBuf(h4, w4, enc4b.spat.OC);
    bufDec3Out  = makeActBuf(h3, w3, dec3.proj.OC);
    bufDec2Out  = makeActBuf(h2, w2, dec2.proj.OC);
    bufDec1Out  = makeActBuf(h1, w1, dec1.proj.OC);

    // Scratch buffers sized for largest level (L0: h0 x w0)
    bufTmpSpat = makeActBuf(h0, w0, 192);
    bufTmpExpd = makeActBuf(h0, w0, 256);
    bufTmpProj = makeActBuf(h0, w0, 128);

    // E3M4 feature buffers & FP16 pyramid/filter buffers at all 5 levels
    const uint32_t fePads[5] = { dec0.featCPadded, dec1.featCPadded, dec2.featCPadded, dec3.featCPadded, enc4b.featCPadded };
    for (int lvl = 0; lvl < 5; ++lvl) {
      uint32_t lh = tileH >> lvl;
      uint32_t lw = tileW >> lvl;
      bufFe[lvl]   = ctx.createDefaultBuffer(static_cast<uint64_t>(lh) * lw * fePads[lvl], true);
      bufPyr[lvl]  = ctx.createDefaultBuffer(static_cast<uint64_t>(lh) * lw * 4 * sizeof(uint16_t), true);
      bufFilt[lvl] = ctx.createDefaultBuffer(static_cast<uint64_t>(lh) * lw * 4 * sizeof(uint16_t), true);
    }

    resetHistory();
  }

  void resetHistory() {
    frameIndex = 0;
    prevJitterX = 0.0f;
    prevJitterY = 0.0f;
    prevAutoExp = false;
    if (mode == FilterMode::Temporal && bufHistOutput.resource) {
      ctx.zeroBuffer(bufHistOutput);
      ctx.zeroBuffer(bufHistHidden);
      ctx.zeroBuffer(bufPrevDepthA);
      ctx.zeroBuffer(bufPrevDepthB);
    }
    if (bufDemodAlbedoA.resource) {
      ctx.zeroBuffer(bufDemodAlbedoA);
      ctx.zeroBuffer(bufDemodAlbedoB);
    }
  }

  void dispatchConv3x3(const char* passName, GpuBuffer& src, GpuBuffer* upSrc, const ConvWeightsGpu& w,
                       GpuBuffer& dst, uint32_t H, uint32_t W, uint32_t upH, uint32_t upW) {
    ctx.beginPass(passName);
    auto* cmd = ctx.cmdList();
    ctx.queueTransition(src, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (upSrc) ctx.queueTransition(*upSrc, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ctx.queueTransition(dst, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    ctx.flushBarriers();

    Conv3x3CB cb{ H, W, w.IC, w.OC, upSrc ? 1u : 0u, upH, upW, 0u };
    const bool useOc96 = ctx.info().usingLinAlg && ctx.info().usingWaveScope && (w.OC % 96u == 0u);
    const bool useOc64 = ctx.info().usingLinAlg && ctx.info().usingWaveScope && !useOc96 && (w.OC == 64u);
    const bool useOc48 = ctx.info().usingLinAlg && ctx.info().usingWaveScope && !useOc96 && (w.OC == 48u);
    cmd->SetComputeRootSignature(rsConv3x3.Get());
    ID3D12PipelineState* conv3x3Pso = psoConv3x3.Get();
    if (ctx.info().usingLinAlg && ctx.info().usingWaveScope) {
      if (upSrc) {
        if (useOc96)                              conv3x3Pso = psoConv3x3UpSrcOc96.Get();
        else if (useOc64)                         conv3x3Pso = psoConv3x3UpSrcOc64.Get();
        else if (useOc48)                         conv3x3Pso = psoConv3x3UpSrcOc48.Get();
        else if (w.IC == 128u && w.OC == 128u)    conv3x3Pso = psoConv3x3UpSrcIc128Oc128.Get();
        else                                      conv3x3Pso = psoConv3x3UpSrc.Get();
      } else {
        if (useOc96)                              conv3x3Pso = psoConv3x3Oc96.Get();
        else if (useOc64)                         conv3x3Pso = psoConv3x3Oc64.Get();
        else if (useOc48)                         conv3x3Pso = psoConv3x3Oc48.Get();
        else if (w.IC == 32u && w.OC == 128u)     conv3x3Pso = psoConv3x3Ic32Oc128.Get();
        else if (w.IC == 128u && w.OC == 128u)    conv3x3Pso = psoConv3x3Ic128Oc128.Get();
        else                                      conv3x3Pso = psoConv3x3.Get();
      }
    }
    cmd->SetPipelineState(conv3x3Pso);
    cmd->SetComputeRoot32BitConstants(0, sizeof(cb) / 4, &cb, 0);
    cmd->SetComputeRootShaderResourceView(1, src.gpuAddress());
    cmd->SetComputeRootShaderResourceView(2, upSrc ? upSrc->gpuAddress() : dummyBuf.gpuAddress());
    cmd->SetComputeRootShaderResourceView(3, w.weight.gpuAddress());
    cmd->SetComputeRootShaderResourceView(4, w.scale.gpuAddress());
    cmd->SetComputeRootShaderResourceView(5, w.bias.gpuAddress());
    cmd->SetComputeRootUnorderedAccessView(6, dst.gpuAddress());

    if (ctx.info().usingLinAlg) {
      if (ctx.info().usingWaveScope) {
        const uint32_t ocTile = useOc96 ? 96u : (useOc64 ? 64u : (useOc48 ? 48u : 128u));
        cmd->Dispatch(ceilDiv(W, 16u), ceilDiv(H, 8u), ceilDiv(w.OC, ocTile));
      } else {
        cmd->Dispatch(ceilDiv(H * W, 16u), ceilDiv(w.OC, 16u), 1);
      }
    } else {
      cmd->Dispatch(ceilDiv(W, 16u), ceilDiv(H, 8u), ceilDiv(w.OC, 32u));
    }
    ctx.endPass();
  }

  void dispatchConv1x1(const char* passName, GpuBuffer& src, GpuBuffer* res, const ConvWeightsGpu& w,
                       GpuBuffer& dst, uint32_t H, uint32_t W, uint32_t convMode, uint32_t featCPadded) {
    ctx.beginPass(passName);
    auto* cmd = ctx.cmdList();
    ctx.queueTransition(src, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (res) ctx.queueTransition(*res, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ctx.queueTransition(dst, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    ctx.flushBarriers();

    Conv1x1CB cb{ H, W, w.IC, w.OC, w.OCPadded, convMode, featCPadded, w.residualScale };
    const bool useOc256 = ctx.info().usingLinAlg && ctx.info().usingWaveScope && (w.OCPadded > 128u);
    cmd->SetComputeRootSignature(rsConv1x1.Get());
    ID3D12PipelineState* conv1x1Pso = psoConv1x1.Get();
    if (ctx.info().usingLinAlg && ctx.info().usingWaveScope) {
      if (convMode == 2u)      conv1x1Pso = psoConv1x1M2Oc128.Get();
      else if (convMode == 1u) conv1x1Pso = psoConv1x1M1Oc128.Get();
      else if (useOc256)       conv1x1Pso = psoConv1x1M0Oc256.Get();
    }
    cmd->SetPipelineState(conv1x1Pso);
    cmd->SetComputeRoot32BitConstants(0, sizeof(cb) / 4, &cb, 0);
    cmd->SetComputeRootShaderResourceView(1, src.gpuAddress());
    cmd->SetComputeRootShaderResourceView(2, res ? res->gpuAddress() : dummyBuf.gpuAddress());
    cmd->SetComputeRootShaderResourceView(3, w.weight.gpuAddress());
    cmd->SetComputeRootShaderResourceView(4, w.scale.gpuAddress());
    cmd->SetComputeRootShaderResourceView(5, w.bias.gpuAddress());
    cmd->SetComputeRootUnorderedAccessView(6, dst.gpuAddress());

    if (ctx.info().usingLinAlg) {
      if (ctx.info().usingWaveScope) {
        if (convMode == 2u) {
          cmd->Dispatch(ceilDiv(W, 16u), ceilDiv(H, 4u), ceilDiv(w.OCPadded, 128u));
        } else if (useOc256) {
          cmd->Dispatch(ceilDiv(H * W, 32u), ceilDiv(w.OCPadded, 256u), 1);
        } else {
          cmd->Dispatch(ceilDiv(H * W, 64u), ceilDiv(w.OCPadded, 128u), 1);
        }
      } else {
        cmd->Dispatch(ceilDiv(H * W, 16u), ceilDiv(w.OCPadded, 16u), 1);
      }
    } else {
      if (convMode == 2u) {
        cmd->Dispatch(ceilDiv(H * W, 128u), ceilDiv(featCPadded, 8u), 1);
      } else {
        cmd->Dispatch(ceilDiv(H * W, 128u), ceilDiv(w.OC, 32u), 1);
      }
    }
    ctx.endPass();
  }

  void dispatchMaxPool2x2(const char* passName, GpuBuffer& src, GpuBuffer& dst,
                          uint32_t H, uint32_t W, uint32_t OC) {
    ctx.beginPass(passName);
    auto* cmd = ctx.cmdList();
    ctx.queueTransition(src, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ctx.queueTransition(dst, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    ctx.flushBarriers();

    Conv1x1CB cb{ H, W, OC, OC, OC, 0u, 0u, 0.0f };
    cmd->SetComputeRootSignature(rsConv1x1.Get());
    cmd->SetPipelineState(psoMaxPool.Get());
    cmd->SetComputeRoot32BitConstants(0, sizeof(cb) / 4, &cb, 0);
    cmd->SetComputeRootShaderResourceView(1, src.gpuAddress());
    cmd->SetComputeRootShaderResourceView(2, dummyBuf.gpuAddress());
    cmd->SetComputeRootShaderResourceView(3, dummyBuf.gpuAddress());
    cmd->SetComputeRootShaderResourceView(4, dummyBuf.gpuAddress());
    cmd->SetComputeRootShaderResourceView(5, dummyBuf.gpuAddress());
    cmd->SetComputeRootUnorderedAccessView(6, dst.gpuAddress());

    uint32_t totalOut = (H >> 1) * (W >> 1) * (OC >> 2);
    cmd->Dispatch(ceilDiv(totalOut, 64u), 1, 1);
    ctx.endPass();
  }

  void dispatchConv1x1Fused(const char* passName, ID3D12PipelineState* pso,
                            GpuBuffer& src, const ConvWeightsGpu& wExpd,
                            const ConvWeightsGpu& wStage2, const ConvWeightsGpu* wFe,
                            GpuBuffer& out0, GpuBuffer* out1,
                            uint32_t H, uint32_t W,
                            uint32_t feOC, uint32_t feOCPadded, uint32_t featCPadded,
                            float resScale) {
    ctx.beginPass(passName);
    auto* cmd = ctx.cmdList();
    ctx.queueTransition(src, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ctx.queueTransition(out0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (out1) ctx.queueTransition(*out1, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    ctx.flushBarriers();

    Conv1x1FusedCB cb{
      H, W, wExpd.IC, wExpd.OC, wStage2.OC,
      feOC, feOCPadded, featCPadded, resScale, 0u, 0u, 0u
    };
    cmd->SetComputeRootSignature(rsConv1x1Fused.Get());
    cmd->SetPipelineState(pso);
    cmd->SetComputeRoot32BitConstants(0, sizeof(cb) / 4, &cb, 0);
    cmd->SetComputeRootShaderResourceView(1,  src.gpuAddress());
    cmd->SetComputeRootShaderResourceView(2,  wExpd.weight.gpuAddress());
    cmd->SetComputeRootShaderResourceView(3,  wExpd.scale.gpuAddress());
    cmd->SetComputeRootShaderResourceView(4,  wExpd.bias.gpuAddress());
    cmd->SetComputeRootShaderResourceView(5,  wStage2.weight.gpuAddress());
    cmd->SetComputeRootShaderResourceView(6,  wStage2.scale.gpuAddress());
    cmd->SetComputeRootShaderResourceView(7,  wStage2.bias.gpuAddress());
    cmd->SetComputeRootShaderResourceView(8,  wFe ? wFe->weight.gpuAddress() : dummyBuf.gpuAddress());
    cmd->SetComputeRootShaderResourceView(9,  wFe ? wFe->scale.gpuAddress()  : dummyBuf.gpuAddress());
    cmd->SetComputeRootShaderResourceView(10, wFe ? wFe->bias.gpuAddress()   : dummyBuf.gpuAddress());
    cmd->SetComputeRootUnorderedAccessView(11, out0.gpuAddress());
    cmd->SetComputeRootUnorderedAccessView(12, out1 ? out1->gpuAddress() : dummyBuf.gpuAddress());

    cmd->Dispatch(ceilDiv(W, 16u), ceilDiv(H, 2u), 1);
    ctx.endPass();
  }

  void runEncBlock(const char* name, const BlockWeightsGpu& blk, GpuBuffer& in, GpuBuffer& outPooled,
                   uint32_t H, uint32_t W) {
    std::string p(name);
    dispatchConv3x3((p + ".spat_conv").c_str(), in, nullptr, blk.spat, bufTmpSpat, H, W, 0, 0);
    if (enableFusion && (!ctx.info().usingLinAlg || ctx.info().usingWaveScope) &&
        ((ctx.info().usingLinAlg && blk.expd.IC == 48u && blk.expd.OC == 96u && blk.proj.OC == 48u) ||
         (blk.expd.IC == 64u && blk.expd.OC == 128u && blk.proj.OC == 64u) ||
         (blk.expd.IC == 96u && blk.expd.OC == 192u && blk.proj.OC == 96u) ||
         (blk.expd.IC == 128u && blk.expd.OC == 256u && blk.proj.OC == 128u))) {
      ID3D12PipelineState* pso = (blk.expd.OC == 96u)  ? psoConv1x1FusedEnc96.Get()
                               : (blk.expd.OC == 128u) ? psoConv1x1FusedEnc128.Get()
                               : (blk.expd.OC == 192u) ? psoConv1x1FusedEnc192.Get()
                                                       : psoConv1x1FusedEnc256.Get();
      dispatchConv1x1Fused((p + ".fused_expd_proj_pool").c_str(), pso,
                           bufTmpSpat, blk.expd, blk.proj, nullptr,
                           outPooled, nullptr, H, W, 0u, 0u, 0u, blk.proj.residualScale);
      return;
    }
    dispatchConv1x1((p + ".expd_conv").c_str(), bufTmpSpat, nullptr, blk.expd, bufTmpExpd, H, W, 0u, 0u);
    dispatchConv1x1((p + ".proj_conv").c_str(), bufTmpExpd, &bufTmpSpat, blk.proj, bufTmpProj, H, W, 1u, 0u);
    dispatchMaxPool2x2((p + ".pool").c_str(), bufTmpProj, outPooled, H, W, blk.proj.OC);
  }

  void runDecBlock(const char* name, const BlockWeightsGpu& blk, GpuBuffer& skip, GpuBuffer& upSrc,
                   GpuBuffer* outTensor, GpuBuffer& outFe, uint32_t H, uint32_t W) {
    std::string p(name);
    dispatchConv3x3((p + ".spat_conv").c_str(), skip, &upSrc, blk.spat, bufTmpSpat, H, W, H >> 1, W >> 1);
    if (enableFusion && ctx.info().usingLinAlg) {
      if (!blk.proj.valid && !outTensor && useThreadDec0 &&
          blk.expd.IC == 128u && blk.expd.OC == 256u && blk.fe.OCPadded <= 128u) {
        ctx.beginPass((p + ".fused_expd_fe").c_str());
        auto* cmd = ctx.cmdList();
        ctx.queueTransition(bufTmpSpat, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        ctx.queueTransition(outFe, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        ctx.flushBarriers();
        Conv1x1FusedCB cb{
          H, W, blk.expd.IC, blk.expd.OC, blk.fe.OCPadded,
          blk.fe.OC, blk.fe.OCPadded, blk.featCPadded, 0.0f,
          dec0ExpdTileBytes, dec0FeTileBytes, 0u
        };
        cmd->SetComputeRootSignature(rsConv1x1Fused.Get());
        cmd->SetPipelineState(psoConv1x1FusedDec0Thread.Get());
        cmd->SetComputeRoot32BitConstants(0, sizeof(cb) / 4, &cb, 0);
        cmd->SetComputeRootShaderResourceView(1,  bufTmpSpat.gpuAddress());
        cmd->SetComputeRootShaderResourceView(2,  dec0ExpdMulOpt.gpuAddress());
        cmd->SetComputeRootShaderResourceView(3,  blk.expd.scale.gpuAddress());
        cmd->SetComputeRootShaderResourceView(4,  blk.expd.bias.gpuAddress());
        cmd->SetComputeRootShaderResourceView(5,  dec0FeMulOpt.gpuAddress());
        cmd->SetComputeRootShaderResourceView(6,  blk.fe.scale.gpuAddress());
        cmd->SetComputeRootShaderResourceView(7,  blk.fe.bias.gpuAddress());
        cmd->SetComputeRootShaderResourceView(8,  dummyBuf.gpuAddress());
        cmd->SetComputeRootShaderResourceView(9,  dummyBuf.gpuAddress());
        cmd->SetComputeRootShaderResourceView(10, dummyBuf.gpuAddress());
        cmd->SetComputeRootUnorderedAccessView(11, outFe.gpuAddress());
        cmd->SetComputeRootUnorderedAccessView(12, dummyBuf.gpuAddress());
        cmd->Dispatch(ceilDiv(W, 32u), H, 1);
        ctx.endPass();
        return;
      }
    }
    if (enableFusion && (!ctx.info().usingLinAlg || ctx.info().usingWaveScope)) {
      if (!blk.proj.valid && !outTensor && blk.fe.OCPadded <= 128u &&
          ((blk.expd.IC == 64u && blk.expd.OC == 128u) ||
           (blk.expd.IC == 128u && blk.expd.OC == 256u))) {
        ID3D12PipelineState* pso = (blk.expd.OC == 128u) ? psoConv1x1FusedDec0_128.Get()
                                                         : psoConv1x1FusedDec0_256.Get();
        dispatchConv1x1Fused((p + ".fused_expd_fe").c_str(), pso,
                             bufTmpSpat, blk.expd, blk.fe, nullptr,
                             outFe, nullptr, H, W,
                             blk.fe.OC, blk.fe.OCPadded, blk.featCPadded, 0.0f);
        return;
      }
      if (blk.proj.valid && outTensor && blk.fe.OCPadded <= 128u &&
          ((blk.expd.IC == 64u && blk.expd.OC == 128u && blk.proj.OC == 64u) ||
           (blk.expd.IC == 96u && blk.expd.OC == 192u && blk.proj.OC == 96u) ||
           (blk.expd.IC == 128u && blk.expd.OC == 256u && blk.proj.OC == 128u))) {
        ID3D12PipelineState* pso = (blk.expd.OC == 128u) ? psoConv1x1FusedDec128.Get()
                                 : (blk.expd.OC == 192u) ? psoConv1x1FusedDec192.Get()
                                                         : psoConv1x1FusedDec256.Get();
        dispatchConv1x1Fused((p + ".fused_expd_proj_fe").c_str(), pso,
                             bufTmpSpat, blk.expd, blk.proj, &blk.fe,
                             *outTensor, &outFe, H, W,
                             blk.fe.OC, blk.fe.OCPadded, blk.featCPadded, blk.proj.residualScale);
        return;
      }
    }
    dispatchConv1x1((p + ".expd_conv").c_str(), bufTmpSpat, nullptr, blk.expd, bufTmpExpd, H, W, 0u, 0u);
    if (blk.proj.valid && outTensor) {
      dispatchConv1x1((p + ".proj_conv").c_str(), bufTmpExpd, &bufTmpSpat, blk.proj, *outTensor, H, W, 1u, 0u);
      dispatchConv1x1((p + ".fe_conv").c_str(), *outTensor, nullptr, blk.fe, outFe, H, W, 2u, blk.featCPadded);
    } else {
      dispatchConv1x1((p + ".fe_conv").c_str(), bufTmpExpd, nullptr, blk.fe, outFe, H, W, 2u, blk.featCPadded);
    }
  }

  struct BoundIO {
    D3D12_GPU_VIRTUAL_ADDRESS color = 0;
    D3D12_GPU_VIRTUAL_ADDRESS albedo = 0;
    D3D12_GPU_VIRTUAL_ADDRESS specAlbedo = 0;
    D3D12_GPU_VIRTUAL_ADDRESS normal = 0;
    D3D12_GPU_VIRTUAL_ADDRESS roughness = 0;
    D3D12_GPU_VIRTUAL_ADDRESS depth = 0;
    D3D12_GPU_VIRTUAL_ADDRESS motion = 0;
    D3D12_GPU_VIRTUAL_ADDRESS output = 0;
    bool hasAlbedo = false;
    bool hasNormal = false;
    bool transitionInternalIO = true;
  };

  struct PipelineParams {
    uint32_t srcW = 0, srcH = 0, imgW = 0, imgH = 0, imgC = 3;
    std::optional<float> exposure;
    bool hwDepth = false;
    bool invertedDepth = false;
    float cameraNear = 0.0f;
    float cameraFar = 0.0f;
    float jitterX = 0.0f;
    float jitterY = 0.0f;
    float motionScaleX = 1.0f;
    float motionScaleY = 1.0f;
  };

  void recordPipeline(const BoundIO& io, const PipelineParams& p) {
    const uint32_t srcW = p.srcW, srcH = p.srcH, imgW = p.imgW, imgH = p.imgH, imgC = p.imgC;
    const bool hasFixedExp = p.exposure.has_value() && !std::isnan(p.exposure.value());
    const float invScaleX = static_cast<float>(srcW) / static_cast<float>(imgW);
    const float invScaleY = static_cast<float>(srcH) / static_cast<float>(imgH);
    const float upscaleX  = static_cast<float>(imgW) / static_cast<float>(srcW);
    const float upscaleY  = static_cast<float>(imgH) / static_cast<float>(srcH);
    const float frameMotionScaleX = (mode == FilterMode::Temporal && frameIndex > 0) ? p.motionScaleX : 0.0f;
    const float frameMotionScaleY = (mode == FilterMode::Temporal && frameIndex > 0) ? p.motionScaleY : 0.0f;
    const float frameAccumScale   = (mode == FilterMode::Temporal && frameIndex > 0) ? accumScale : 0.0f;
    const float frameDisoccThresh = (mode == FilterMode::Temporal && frameIndex > 0) ? disoccThreshold : 0.0f;

    auto* cmd = ctx.cmdList();
    {
      const char* frameMarker = (mode == FilterMode::Temporal) ? "OIDN3_KPU_Net_Temporal" : "OIDN3_KPU_Net_Spatial";
      cmd->BeginEvent(1, frameMarker, static_cast<UINT>(std::strlen(frameMarker) + 1));
    }

    // 1. Autoexposure
    if (!hasFixedExp) {
      ctx.beginPass("autoexposure");
      uint32_t binsW = ceilDiv(srcW, 16u);
      uint32_t binsH = ceilDiv(srcH, 16u);
      uint32_t numBins = binsW * binsH;
      uint32_t aeGroups = std::min(ceilDiv(numBins, 256u), 256u);
      float smooth = (mode == FilterMode::Temporal && prevAutoExp) ? 0.05f : 1.0f;

      if (io.transitionInternalIO)
        ctx.queueTransition(bufColor, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      ctx.queueTransition(bufAeBins, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      ctx.queueTransition(bufAeSums, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      ctx.queueTransition(bufAeCounts, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      ctx.queueTransition(bufAeResult, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      ctx.flushBarriers();

      AutoexposureCB cb{ srcW, srcH, imgC, binsW, binsH, numBins, aeGroups, smooth };
      cmd->SetComputeRootSignature(rsAutoExp.Get());
      cmd->SetComputeRoot32BitConstants(0, sizeof(cb) / 4, &cb, 0);
      cmd->SetComputeRootShaderResourceView(1, io.color);
      cmd->SetComputeRootUnorderedAccessView(2, bufAeBins.gpuAddress());
      cmd->SetComputeRootUnorderedAccessView(3, bufAeSums.gpuAddress());
      cmd->SetComputeRootUnorderedAccessView(4, bufAeCounts.gpuAddress());
      cmd->SetComputeRootUnorderedAccessView(5, bufAeResult.gpuAddress());

      cmd->SetPipelineState(psoAutoExpDown.Get());
      cmd->Dispatch(ceilDiv(binsW, 8u), ceilDiv(binsH, 8u), 1);
      ctx.uavBarrier(&bufAeBins);

      cmd->SetPipelineState(psoAutoExpRed.Get());
      cmd->Dispatch(aeGroups, 1, 1);
      ctx.uavBarrier(&bufAeSums);
      ctx.uavBarrier(&bufAeCounts);

      cmd->SetPipelineState(psoAutoExpFinal.Get());
      cmd->Dispatch(1, 1, 1);
      ctx.endPass();
    }

    // 2. Disocclusion (Temporal only)
    if (mode == FilterMode::Temporal) {
      ctx.beginPass("disocclusion");
      bool even = (frameIndex % 2 == 0);
      GpuBuffer& prevDepthRead  = even ? bufPrevDepthA : bufPrevDepthB;
      GpuBuffer& prevDepthWrite = even ? bufPrevDepthB : bufPrevDepthA;

      float m22 = 0.0f, m32 = 0.0f;
      if (p.hwDepth) {
        float revM22 = std::isinf(p.cameraFar) ? 0.0f : (p.cameraNear / (p.cameraNear - p.cameraFar));
        float revM32 = std::isinf(p.cameraFar) ? p.cameraNear : (p.cameraNear * p.cameraFar / (p.cameraFar - p.cameraNear));
        m22 = p.invertedDepth ? revM22 : (1.0f - revM22);
        m32 = p.invertedDepth ? revM32 : -revM32;
      }

      if (io.transitionInternalIO) {
        ctx.queueTransition(bufMotion, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        ctx.queueTransition(bufDepth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      }
      ctx.queueTransition(prevDepthRead, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      ctx.queueTransition(bufDilatedMDS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      ctx.queueTransition(prevDepthWrite, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      ctx.flushBarriers();

      DisocclusionCB cb{
        srcW, srcH, p.hwDepth ? 1u : 0u, 0u,
        p.jitterX, p.jitterY, prevJitterX, prevJitterY,
        frameMotionScaleX, frameMotionScaleY, frameDisoccThresh, m22,
        m32, 0.0f, 0.0f, 0.0f
      };
      cmd->SetComputeRootSignature(rsDisocc.Get());
      cmd->SetPipelineState(psoDisocc.Get());
      cmd->SetComputeRoot32BitConstants(0, sizeof(cb) / 4, &cb, 0);
      cmd->SetComputeRootShaderResourceView(1, io.motion);
      cmd->SetComputeRootShaderResourceView(2, io.depth);
      cmd->SetComputeRootShaderResourceView(3, prevDepthRead.gpuAddress());
      cmd->SetComputeRootUnorderedAccessView(4, bufDilatedMDS.gpuAddress());
      cmd->SetComputeRootUnorderedAccessView(5, prevDepthWrite.gpuAddress());
      cmd->Dispatch(ceilDiv(srcW, 8u), ceilDiv(srcH, 8u), 1);
      ctx.endPass();
    }

    // 3. InputEmbed (SM 6.10 LinearAlgebra or Fallback)
    {
      ctx.beginPass("input_embed");
      if (io.transitionInternalIO) {
        ctx.queueTransition(bufColor, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        ctx.queueTransition(bufAlbedo, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        ctx.queueTransition(bufNormal, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      }
      ctx.queueTransition(bufAeResult, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      ctx.queueTransition(bufSkip0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      if (mode == FilterMode::Temporal) {
        if (io.transitionInternalIO) {
          ctx.queueTransition(bufSpecAlbedo, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
          ctx.queueTransition(bufRoughness, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        }
        ctx.queueTransition(bufDilatedMDS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        ctx.queueTransition(bufHistOutput, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        ctx.queueTransition(bufHistHidden, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        ctx.queueTransition(bufWarpedPrev, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        ctx.queueTransition(bufWarpedHid, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      }
      ctx.flushBarriers();

      EmbedCB cb{
        imgW, imgH, srcW, srcH, tileW, tileH, imgC, embedInCPadded,
        (mode == FilterMode::Temporal) ? 1u : 0u,
        io.hasAlbedo ? 1u : 0u,
        io.hasNormal ? 1u : 0u,
        hasFixedExp ? 0u : 1u,
        hasFixedExp ? p.exposure.value() : 1.0f,
        puNormScale, p.jitterX, p.jitterY,
        invScaleX, invScaleY, upscaleX, upscaleY,
        frameMotionScaleX, frameMotionScaleY, 0u, 0u
      };
      cmd->SetComputeRootSignature(rsEmbed.Get());
      cmd->SetPipelineState(psoEmbed.Get());
      cmd->SetComputeRoot32BitConstants(0, sizeof(cb) / 4, &cb, 0);
      cmd->SetComputeRootShaderResourceView(1,  io.color);
      cmd->SetComputeRootShaderResourceView(2,  io.albedo);
      cmd->SetComputeRootShaderResourceView(3,  io.normal);
      cmd->SetComputeRootShaderResourceView(4,  (mode == FilterMode::Temporal) ? io.specAlbedo : dummyBuf.gpuAddress());
      cmd->SetComputeRootShaderResourceView(5,  (mode == FilterMode::Temporal) ? io.roughness  : dummyBuf.gpuAddress());
      cmd->SetComputeRootShaderResourceView(6,  (mode == FilterMode::Temporal) ? io.motion     : dummyBuf.gpuAddress());
      cmd->SetComputeRootShaderResourceView(7,  (mode == FilterMode::Temporal) ? bufDilatedMDS.gpuAddress() : dummyBuf.gpuAddress());
      cmd->SetComputeRootShaderResourceView(8,  (mode == FilterMode::Temporal) ? bufHistOutput.gpuAddress() : dummyBuf.gpuAddress());
      cmd->SetComputeRootShaderResourceView(9,  (mode == FilterMode::Temporal) ? bufHistHidden.gpuAddress() : dummyBuf.gpuAddress());
      cmd->SetComputeRootShaderResourceView(10, bufAeResult.gpuAddress());
      cmd->SetComputeRootShaderResourceView(11, embedWeightA.gpuAddress());
      cmd->SetComputeRootShaderResourceView(12, embedBiasA.gpuAddress());
      cmd->SetComputeRootShaderResourceView(13, embedWeightB.gpuAddress());
      cmd->SetComputeRootShaderResourceView(14, embedBiasB.gpuAddress());
      cmd->SetComputeRootUnorderedAccessView(15, bufSkip0.gpuAddress());
      cmd->SetComputeRootUnorderedAccessView(16, (mode == FilterMode::Temporal) ? bufWarpedPrev.gpuAddress() : dummyBuf.gpuAddress());
      cmd->SetComputeRootUnorderedAccessView(17, (mode == FilterMode::Temporal) ? bufWarpedHid.gpuAddress()  : dummyBuf.gpuAddress());

      uint32_t halfW = tileW >> 1;
      uint32_t halfH = tileH >> 1;
      if (useThreadEmbed || !ctx.info().usingLinAlg) {
        cmd->Dispatch(ceilDiv(halfW, 32u), halfH, 1);
      } else {
        cmd->Dispatch(ceilDiv(halfW, 4u), halfH, 1);
      }
      ctx.endPass();
    }

    // 4. U-Net Encoder (SM 6.10 LinearAlgebra or Fallback)
    uint32_t h0 = tileH >> 1, w0 = tileW >> 1;
    uint32_t h1 = h0 >> 1,    w1 = w0 >> 1;
    uint32_t h2 = h1 >> 1,    w2 = w1 >> 1;
    uint32_t h3 = h2 >> 1,    w3 = w2 >> 1;
    uint32_t h4 = h3 >> 1,    w4 = w3 >> 1;

    runEncBlock("enc0", enc0, bufSkip0, bufSkip1, h0, w0);
    runEncBlock("enc1", enc1, bufSkip1, bufSkip2, h1, w1);
    runEncBlock("enc2", enc2, bufSkip2, bufSkip3, h2, w2);
    runEncBlock("enc3", enc3, bufSkip3, bufEnc3Out, h3, w3);

    // 5. Bottleneck
    dispatchConv3x3("enc4a.spat_conv", bufEnc3Out,  nullptr, enc4a.spat, bufEnc4aOut, h4, w4, 0, 0);
    dispatchConv3x3("enc4b.spat_conv", bufEnc4aOut, nullptr, enc4b.spat, bufEnc4bOut, h4, w4, 0, 0);
    dispatchConv1x1("enc4b.fe_conv",   bufEnc4bOut, nullptr, enc4b.fe,   bufFe[4],    h4, w4, 2u, enc4b.featCPadded);

    // 6. U-Net Decoder
    runDecBlock("dec3", dec3, bufSkip3, bufEnc4bOut, &bufDec3Out, bufFe[3], h3, w3);
    runDecBlock("dec2", dec2, bufSkip2, bufDec3Out,  &bufDec2Out, bufFe[2], h2, w2);
    runDecBlock("dec1", dec1, bufSkip1, bufDec2Out,  &bufDec1Out, bufFe[1], h1, w1);
    runDecBlock("dec0", dec0, bufSkip0, bufDec1Out,  nullptr,     bufFe[0], h0, w0);

    // 7. Single-Pass InputPyramid (builds L0..L4 in ONE 16x16 dispatch via LDS reduction!)
    const bool activeDemod = enableDemodulate && io.hasAlbedo && (imgC >= 3u);
    const bool evenDemod = (frameIndex % 2 == 0);
    GpuBuffer& demodPrevBuf = evenDemod ? bufDemodAlbedoA : bufDemodAlbedoB;
    GpuBuffer& demodCurrBuf = evenDemod ? bufDemodAlbedoB : bufDemodAlbedoA;
    {
      ctx.beginPass("input_pyramid");
      if (mode == FilterMode::Temporal) {
        ctx.queueTransition(bufFe[0], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        ctx.queueTransition(bufWarpedPrev, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        ctx.queueTransition(bufWarpedHid, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        ctx.queueTransition(bufHistHidden, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      }
      if (activeDemod) {
        ctx.queueTransition(demodPrevBuf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        ctx.queueTransition(demodCurrBuf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      }
      for (int lvl = 0; lvl < 5; ++lvl)
        ctx.queueTransition(bufPyr[lvl], D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      ctx.flushBarriers();

      PyramidCB cb{
        imgW, imgH, srcW, srcH, tileW, tileH, imgC,
        (mode == FilterMode::Temporal) ? 1u : 0u,
        dec0.featCPadded,
        activeDemod ? 1u : 0u,
        (mode == FilterMode::Temporal && io.specAlbedo != 0) ? 1u : 0u,
        frameAccumScale,
        p.jitterX, p.jitterY, invScaleX, invScaleY,
        upscaleX, upscaleY, 0.05f, 0u
      };
      cmd->SetComputeRootSignature(rsPyramid.Get());
      cmd->SetPipelineState(psoPyrBuildAll.Get());
      cmd->SetComputeRoot32BitConstants(0, sizeof(cb) / 4, &cb, 0);
      cmd->SetComputeRootShaderResourceView(1,  io.color);
      cmd->SetComputeRootShaderResourceView(2,  (mode == FilterMode::Temporal) ? bufFe[0].gpuAddress() : dummyBuf.gpuAddress());
      cmd->SetComputeRootShaderResourceView(3,  (mode == FilterMode::Temporal) ? bufWarpedPrev.gpuAddress() : dummyBuf.gpuAddress());
      cmd->SetComputeRootShaderResourceView(4,  (mode == FilterMode::Temporal) ? bufWarpedHid.gpuAddress()  : dummyBuf.gpuAddress());
      cmd->SetComputeRootShaderResourceView(5,  activeDemod ? io.albedo : dummyBuf.gpuAddress());
      cmd->SetComputeRootShaderResourceView(6,  (activeDemod && mode == FilterMode::Temporal) ? io.specAlbedo : dummyBuf.gpuAddress());
      cmd->SetComputeRootShaderResourceView(7,  (activeDemod && mode == FilterMode::Temporal) ? bufDilatedMDS.gpuAddress() : dummyBuf.gpuAddress());
      cmd->SetComputeRootShaderResourceView(8,  activeDemod ? demodPrevBuf.gpuAddress() : dummyBuf.gpuAddress());
      cmd->SetComputeRootUnorderedAccessView(9,  bufPyr[0].gpuAddress());
      cmd->SetComputeRootUnorderedAccessView(10, bufPyr[1].gpuAddress());
      cmd->SetComputeRootUnorderedAccessView(11, bufPyr[2].gpuAddress());
      cmd->SetComputeRootUnorderedAccessView(12, bufPyr[3].gpuAddress());
      cmd->SetComputeRootUnorderedAccessView(13, bufPyr[4].gpuAddress());
      cmd->SetComputeRootUnorderedAccessView(14, (mode == FilterMode::Temporal) ? bufHistHidden.gpuAddress() : dummyBuf.gpuAddress());
      cmd->SetComputeRootUnorderedAccessView(15, activeDemod ? demodCurrBuf.gpuAddress() : dummyBuf.gpuAddress());
      cmd->Dispatch(ceilDiv(tileW, 16u), ceilDiv(tileH, 16u), 1);
      ctx.endPass();
    }

    // 8. OutputFilter (L4 -> L3 -> L2 -> L1 -> L0)
    const uint32_t fePads[5] = { dec0.featCPadded, dec1.featCPadded, dec2.featCPadded, dec3.featCPadded, enc4b.featCPadded };
    const char* filtNames[5] = { "output_filter.L0", "output_filter.L1", "output_filter.L2", "output_filter.L3", "output_filter.L4" };
    cmd->SetComputeRootSignature(rsOutput.Get());
    cmd->SetPipelineState(psoOutputFilter.Get());
    for (int lvl = 4; lvl >= 0; --lvl) {
      ctx.beginPass(filtNames[lvl]);
      uint32_t fw = tileW >> lvl;
      uint32_t fh = tileH >> lvl;
      uint32_t cw = (lvl < 4) ? (tileW >> (lvl + 1)) : 0u;
      uint32_t ch = (lvl < 4) ? (tileH >> (lvl + 1)) : 0u;

      ctx.queueTransition(bufPyr[lvl], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      ctx.queueTransition(bufFe[lvl],  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      if (lvl < 4) ctx.queueTransition(bufFilt[lvl + 1], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      if (lvl > 0) {
        ctx.queueTransition(bufFilt[lvl], D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      } else {
        if (activeDemod)
          ctx.queueTransition(demodCurrBuf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        if (io.transitionInternalIO)
          ctx.queueTransition(bufOutput, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        if (mode == FilterMode::Temporal)
          ctx.queueTransition(bufHistOutput, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      }
      ctx.flushBarriers();

      OutputFilterCB cb{
        fw, fh, cw, ch, imgW, imgH, imgC, filterK,
        fePads[lvl], (lvl < 4) ? 1u : 0u, (lvl == 0) ? 1u : 0u,
        (lvl == 0 && mode == FilterMode::Temporal) ? 1u : 0u,
        (lvl == 0 && activeDemod) ? 1u : 0u, 0u, 0u, 0u
      };
      cmd->SetComputeRoot32BitConstants(0, sizeof(cb) / 4, &cb, 0);
      cmd->SetComputeRootShaderResourceView(1, bufPyr[lvl].gpuAddress());
      cmd->SetComputeRootShaderResourceView(2, (lvl < 4) ? bufFilt[lvl + 1].gpuAddress() : dummyBuf.gpuAddress());
      cmd->SetComputeRootShaderResourceView(3, bufFe[lvl].gpuAddress());
      cmd->SetComputeRootShaderResourceView(4, (lvl == 0 && activeDemod) ? demodCurrBuf.gpuAddress() : dummyBuf.gpuAddress());
      cmd->SetComputeRootUnorderedAccessView(5, (lvl > 0) ? bufFilt[lvl].gpuAddress() : dummyBuf.gpuAddress());
      cmd->SetComputeRootUnorderedAccessView(6, (lvl == 0) ? io.output : dummyBuf.gpuAddress());
      cmd->SetComputeRootUnorderedAccessView(7, (lvl == 0 && mode == FilterMode::Temporal) ? bufHistOutput.gpuAddress() : dummyBuf.gpuAddress());

      uint32_t dispW = (lvl == 0) ? imgW : fw;
      uint32_t dispH = (lvl == 0) ? imgH : fh;
      cmd->Dispatch(ceilDiv(dispW, 16u), ceilDiv(dispH, 16u), 1);
      ctx.endPass();
    }

    cmd->EndEvent(); // OIDN3_KPU_Net_*

    if (mode == FilterMode::Temporal) {
      prevJitterX = p.jitterX;
      prevJitterY = p.jitterY;
      prevAutoExp = !hasFixedExp;
      frameIndex++;
    }
  }

  double execute(const FrameInputs& inputs, const ImageView& output) {
    if (!inputs.color.valid() || !output.valid())
      throw std::invalid_argument("color and output images are required");
    if (inputs.color.channels != output.channels || inputs.color.channels < 1 || inputs.color.channels > 4)
      throw std::invalid_argument("invalid or mismatched image channels");

    const uint32_t srcW = static_cast<uint32_t>(inputs.color.width);
    const uint32_t srcH = static_cast<uint32_t>(inputs.color.height);
    const uint32_t imgW = static_cast<uint32_t>(output.width);
    const uint32_t imgH = static_cast<uint32_t>(output.height);
    const uint32_t imgC = static_cast<uint32_t>(output.channels);

    ensureBuffers(imgW, imgH, srcW, srcH, imgC, /*allocHostIO=*/true);

    if (inputs.resetHistory) resetHistory();

    // Upload per-frame host inputs
    const uint64_t srcPix = static_cast<uint64_t>(srcW) * srcH;
    ctx.uploadBufferSync(bufColor, inputs.color.data, srcPix * imgC * sizeof(float));
    if (inputs.albedo.valid())
      ctx.uploadBufferSync(bufAlbedo, inputs.albedo.data, srcPix * 3 * sizeof(float));
    if (inputs.normal.valid())
      ctx.uploadBufferSync(bufNormal, inputs.normal.data, srcPix * 3 * sizeof(float));

    if (mode == FilterMode::Temporal) {
      if (!inputs.albedo.valid() || !inputs.specularAlbedo.valid() || !inputs.normal.valid() ||
          !inputs.roughness.valid() || !inputs.depth.valid() || !inputs.motionBack.valid()) {
        throw std::invalid_argument("Temporal mode requires diffuseAlbedo, specularAlbedo, normal, roughness, depth, and motionBack");
      }
      ctx.uploadBufferSync(bufSpecAlbedo, inputs.specularAlbedo.data, srcPix * 3 * sizeof(float));
      ctx.uploadBufferSync(bufRoughness,  inputs.roughness.data,      srcPix * 1 * sizeof(float));
      ctx.uploadBufferSync(bufDepth,      inputs.depth.data,          srcPix * 1 * sizeof(float));
      ctx.uploadBufferSync(bufMotion,     inputs.motionBack.data,     srcPix * 3 * sizeof(float));
    }

    BoundIO io{};
    io.color      = bufColor.gpuAddress();
    io.albedo     = bufAlbedo.gpuAddress();
    io.specAlbedo = bufSpecAlbedo.gpuAddress();
    io.normal     = bufNormal.gpuAddress();
    io.roughness  = bufRoughness.gpuAddress();
    io.depth      = bufDepth.gpuAddress();
    io.motion     = bufMotion.gpuAddress();
    io.output     = bufOutput.gpuAddress();
    io.hasAlbedo  = inputs.albedo.valid();
    io.hasNormal  = inputs.normal.valid();
    io.transitionInternalIO = true;

    PipelineParams p{
      srcW, srcH, imgW, imgH, imgC,
      inputs.exposure, inputs.hwDepth, inputs.invertedDepth,
      inputs.cameraNear, inputs.cameraFar, inputs.jitterX, inputs.jitterY,
      inputs.motionScaleX, inputs.motionScaleY
    };

    ctx.beginCommands();
    recordPipeline(io, p);
    double gpuMs = ctx.endCommandsAndWait();

    // Readback output image
    const uint64_t outBytes = static_cast<uint64_t>(imgW) * imgH * imgC * sizeof(float);
    ctx.readbackBufferSync(bufOutput, output.data, outBytes);
    return gpuMs;
  }

  void recordGpu(ID3D12GraphicsCommandList* extCmd, const GpuFrameInputs& gpu) {
    if (!extCmd || !gpu.color || !gpu.output)
      throw std::invalid_argument("recordGpu requires non-null cmdList, color, and output resources");
    if (gpu.srcWidth <= 0 || gpu.srcHeight <= 0 || gpu.outWidth <= 0 || gpu.outHeight <= 0 ||
        gpu.channels < 1 || gpu.channels > 4)
      throw std::invalid_argument("recordGpu: invalid dimensions or channel count");
    if (mode == FilterMode::Temporal &&
        (!gpu.albedo || !gpu.specularAlbedo || !gpu.normal || !gpu.roughness || !gpu.depth || !gpu.motionBack)) {
      throw std::invalid_argument("recordGpu(Temporal) requires albedo, specularAlbedo, normal, roughness, depth, and motionBack");
    }

    const uint32_t srcW = static_cast<uint32_t>(gpu.srcWidth);
    const uint32_t srcH = static_cast<uint32_t>(gpu.srcHeight);
    const uint32_t imgW = static_cast<uint32_t>(gpu.outWidth);
    const uint32_t imgH = static_cast<uint32_t>(gpu.outHeight);
    const uint32_t imgC = static_cast<uint32_t>(gpu.channels);

    ensureBuffers(imgW, imgH, srcW, srcH, imgC, /*allocHostIO=*/false);
    if (gpu.resetHistory) {
      frameIndex = 0;
      prevJitterX = 0.0f;
      prevJitterY = 0.0f;
      prevAutoExp = false;
    }

    BoundIO io{};
    io.color      = gpu.color->GetGPUVirtualAddress();
    io.albedo     = gpu.albedo ? gpu.albedo->GetGPUVirtualAddress() : dummyBuf.gpuAddress();
    io.specAlbedo = gpu.specularAlbedo ? gpu.specularAlbedo->GetGPUVirtualAddress() : dummyBuf.gpuAddress();
    io.normal     = gpu.normal ? gpu.normal->GetGPUVirtualAddress() : dummyBuf.gpuAddress();
    io.roughness  = gpu.roughness ? gpu.roughness->GetGPUVirtualAddress() : dummyBuf.gpuAddress();
    io.depth      = gpu.depth ? gpu.depth->GetGPUVirtualAddress() : dummyBuf.gpuAddress();
    io.motion     = gpu.motionBack ? gpu.motionBack->GetGPUVirtualAddress() : dummyBuf.gpuAddress();
    io.output     = gpu.output->GetGPUVirtualAddress();
    io.hasAlbedo  = (gpu.albedo != nullptr);
    io.hasNormal  = (gpu.normal != nullptr);
    io.transitionInternalIO = false;

    PipelineParams p{
      srcW, srcH, imgW, imgH, imgC,
      gpu.exposure, gpu.hwDepth, gpu.invertedDepth,
      gpu.cameraNear, gpu.cameraFar, gpu.jitterX, gpu.jitterY,
      gpu.motionScaleX, gpu.motionScaleY
    };

    struct ExternalCmdGuard {
      Dx12Context& c;
      explicit ExternalCmdGuard(Dx12Context& ctxIn, ID3D12GraphicsCommandList* cmd) : c(ctxIn) {
        c.setExternalCommandList(cmd);
      }
      ~ExternalCmdGuard() { c.setExternalCommandList(nullptr); }
    } guard(ctx, extCmd);

    recordPipeline(io, p);
  }
};

Denoiser::Denoiser() : impl(std::make_unique<Impl>()) {}
Denoiser::~Denoiser() = default;

void Denoiser::init(const DeviceConfig& config, FilterMode mode, const std::string& tzaWeightsPath) {
  impl->init(config, mode, tzaWeightsPath);
}

const DeviceInfo& Denoiser::getDeviceInfo() const {
  return impl->ctx.info();
}

double Denoiser::execute(const FrameInputs& inputs, const ImageView& output) {
  return impl->execute(inputs, output);
}

void Denoiser::recordGpu(ID3D12GraphicsCommandList* cmdList, const GpuFrameInputs& inputs) {
  impl->recordGpu(cmdList, inputs);
}

void Denoiser::resetHistory() {
  impl->resetHistory();
}

void Denoiser::setDemodulate(bool enable) {
  if (impl->enableDemodulate != enable) {
    impl->enableDemodulate = enable;
    impl->resetHistory();
  }
}

bool Denoiser::getDemodulate() const {
  return impl->enableDemodulate;
}

const std::vector<PassTiming>& Denoiser::getLastPassTimings() const {
  return impl->ctx.lastPassTimings();
}

} // namespace oidn3_dx12
