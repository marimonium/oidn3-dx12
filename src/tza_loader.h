#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace oidn3_dx12 {

enum class TensorDType {
  Float32,
  Float16,
  Int8,
  UInt8
};

struct TzaTensor {
  std::string name;
  std::vector<int> dims;
  std::string layout; // "x" or "oihw"
  TensorDType dtype = TensorDType::Float32;
  std::vector<uint8_t> bytes;

  size_t elemSize() const;
  size_t numElements() const;
  const float* asFloat() const { return reinterpret_cast<const float*>(bytes.data()); }
  const uint16_t* asHalfBits() const { return reinterpret_cast<const uint16_t*>(bytes.data()); }
  const int8_t* asInt8() const { return reinterpret_cast<const int8_t*>(bytes.data()); }
};

struct TzaArchive {
  int majorVersion = 0;
  int minorVersion = 0;
  std::unordered_map<std::string, TzaTensor> tensors;

  const TzaTensor& get(const std::string& name) const;
  bool has(const std::string& name) const;
  float getScalarFloat(const std::string& name, float defaultVal) const;
};

TzaArchive loadTzaFile(const std::string& path);

// Weight repacking helpers for DX12 LinearAlgebra RowMajor B matrices:
// [OC, IC, 1, 1] F16 -> [IC_padded][OC_padded] F16 RowMajor
std::vector<uint16_t> repackWeight1x1F16(const TzaTensor& w, int icPadded, int ocPadded);

// [OC, IC, 1, 1] I8 -> [IC][OC_padded] I8 RowMajor
std::vector<int8_t> repackWeight1x1I8(const TzaTensor& w, int ocPadded);

// [OC, IC, 3, 3] I8 -> [9][IC][OC_padded] I8 RowMajor (tap = kh * 3 + kw)
std::vector<int8_t> repackWeight3x3I8(const TzaTensor& w, int ocPadded);

// FP8 E4M3FN conversion & repacking (PTQ from INT8 .tza weights; small integers [-16..16] are exact)
uint8_t floatToFp8E4M3FN(float v);
std::vector<uint8_t> repackWeight1x1Fp8(const TzaTensor& w, int ocPadded);
std::vector<uint8_t> repackWeight3x3Fp8(const TzaTensor& w, int ocPadded);

// Pad 1D float32 tensor [C] -> [cPadded] with zeros
std::vector<float> padFloat1D(const TzaTensor& t, int cPadded);

} // namespace oidn3_dx12
