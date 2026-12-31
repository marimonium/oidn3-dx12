#include "tza_loader.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace oidn3_dx12 {

size_t TzaTensor::elemSize() const {
  switch (dtype) {
    case TensorDType::Float32: return 4;
    case TensorDType::Float16: return 2;
    case TensorDType::Int8:    return 1;
    case TensorDType::UInt8:   return 1;
  }
  return 1;
}

size_t TzaTensor::numElements() const {
  size_t n = 1;
  for (int d : dims) n *= static_cast<size_t>(d);
  return n;
}

const TzaTensor& TzaArchive::get(const std::string& name) const {
  auto it = tensors.find(name);
  if (it == tensors.end())
    throw std::runtime_error("TZA missing tensor: " + name);
  return it->second;
}

bool TzaArchive::has(const std::string& name) const {
  return tensors.find(name) != tensors.end();
}

float TzaArchive::getScalarFloat(const std::string& name, float defaultVal) const {
  auto it = tensors.find(name);
  if (it == tensors.end()) return defaultVal;
  if (it->second.dtype != TensorDType::Float32 || it->second.numElements() != 1)
    throw std::runtime_error("TZA scalar tensor invalid: " + name);
  return it->second.asFloat()[0];
}

namespace {

template <typename T>
T readVal(const uint8_t*& ptr, const uint8_t* end) {
  if (static_cast<size_t>(end - ptr) < sizeof(T))
    throw std::runtime_error("TZA unexpected EOF");
  T val;
  std::memcpy(&val, ptr, sizeof(T));
  ptr += sizeof(T);
  return val;
}

} // namespace

TzaArchive loadTzaFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f)
    throw std::runtime_error("Failed to open TZA weights file: " + path);
  const size_t fileSize = static_cast<size_t>(f.tellg());
  f.seekg(0);
  std::vector<uint8_t> buf(fileSize);
  if (!f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(fileSize)))
    throw std::runtime_error("Failed to read TZA weights file: " + path);

  const uint8_t* begin = buf.data();
  const uint8_t* end = begin + fileSize;
  const uint8_t* ptr = begin;

  const uint16_t magic = readVal<uint16_t>(ptr, end);
  if (magic != 0x41D7)
    throw std::runtime_error("Invalid TZA magic in: " + path);

  TzaArchive archive;
  archive.majorVersion = readVal<uint8_t>(ptr, end);
  archive.minorVersion = readVal<uint8_t>(ptr, end);
  if (archive.majorVersion != 3)
    throw std::runtime_error("Unsupported TZA major version (expected 3 for OIDN 3): " +
                             std::to_string(archive.majorVersion));

  const uint64_t tableOffset = readVal<uint64_t>(ptr, end);
  if (tableOffset > fileSize)
    throw std::runtime_error("TZA tableOffset out of range");

  ptr = begin + tableOffset;
  const uint32_t numTensors = readVal<uint32_t>(ptr, end);

  for (uint32_t i = 0; i < numTensors; ++i) {
    TzaTensor t;
    const uint16_t nameLen = readVal<uint16_t>(ptr, end);
    if (static_cast<size_t>(end - ptr) < nameLen)
      throw std::runtime_error("TZA truncated tensor name");
    t.name.assign(reinterpret_cast<const char*>(ptr), nameLen);
    ptr += nameLen;

    const uint8_t ndims = readVal<uint8_t>(ptr, end);
    t.dims.resize(ndims);
    for (int d = 0; d < ndims; ++d)
      t.dims[d] = static_cast<int>(readVal<uint32_t>(ptr, end));

    if (static_cast<size_t>(end - ptr) < ndims)
      throw std::runtime_error("TZA truncated tensor layout");
    t.layout.assign(reinterpret_cast<const char*>(ptr), ndims);
    ptr += ndims;

    const char dt = readVal<char>(ptr, end);
    switch (dt) {
      case 'f': t.dtype = TensorDType::Float32; break;
      case 'h': t.dtype = TensorDType::Float16; break;
      case 'b': t.dtype = TensorDType::Int8; break;
      case 'B': t.dtype = TensorDType::UInt8; break;
      default:
        throw std::runtime_error(std::string("Unsupported TZA dtype: ") + dt);
    }

    const char comp = readVal<char>(ptr, end);
    if (comp != 0)
      throw std::runtime_error("Unsupported TZA tensor compression");

    const uint64_t dataOff = readVal<uint64_t>(ptr, end);
    const uint64_t dataSize = readVal<uint64_t>(ptr, end);
    const size_t expectedSize = t.numElements() * t.elemSize();
    if (dataSize != expectedSize || dataOff > fileSize || dataSize > fileSize - dataOff)
      throw std::runtime_error("Invalid TZA tensor data range for: " + t.name);

    t.bytes.resize(expectedSize);
    std::memcpy(t.bytes.data(), begin + dataOff, expectedSize);
    archive.tensors.emplace(t.name, std::move(t));
  }

  return archive;
}

std::vector<uint16_t> repackWeight1x1F16(const TzaTensor& w, int icPadded, int ocPadded) {
  if (w.dtype != TensorDType::Float16 || w.dims.size() != 4 || w.dims[2] != 1 || w.dims[3] != 1)
    throw std::runtime_error("Expected 1x1 F16 oihw weight: " + w.name);
  const int OC = w.dims[0];
  const int IC = w.dims[1];
  const uint16_t* src = w.asHalfBits();
  std::vector<uint16_t> dst(static_cast<size_t>(icPadded) * ocPadded, 0);
  for (int oc = 0; oc < OC; ++oc) {
    for (int ic = 0; ic < IC; ++ic) {
      dst[static_cast<size_t>(ic) * ocPadded + oc] = src[static_cast<size_t>(oc) * IC + ic];
    }
  }
  return dst;
}

std::vector<int8_t> repackWeight1x1I8(const TzaTensor& w, int ocPadded) {
  if (w.dtype != TensorDType::Int8 || w.dims.size() != 4 || w.dims[2] != 1 || w.dims[3] != 1)
    throw std::runtime_error("Expected 1x1 I8 oihw weight: " + w.name);
  const int OC = w.dims[0];
  const int IC = w.dims[1];
  const int8_t* src = w.asInt8();
  std::vector<int8_t> dst(static_cast<size_t>(IC) * ocPadded, 0);
  for (int oc = 0; oc < OC; ++oc) {
    for (int ic = 0; ic < IC; ++ic) {
      dst[static_cast<size_t>(ic) * ocPadded + oc] = src[static_cast<size_t>(oc) * IC + ic];
    }
  }
  return dst;
}

std::vector<int8_t> repackWeight3x3I8(const TzaTensor& w, int ocPadded) {
  if (w.dtype != TensorDType::Int8 || w.dims.size() != 4 || w.dims[2] != 3 || w.dims[3] != 3)
    throw std::runtime_error("Expected 3x3 I8 oihw weight: " + w.name);
  const int OC = w.dims[0];
  const int IC = w.dims[1];
  const int8_t* src = w.asInt8();
  std::vector<int8_t> dst(static_cast<size_t>(9) * IC * ocPadded, 0);
  for (int oc = 0; oc < OC; ++oc) {
    for (int ic = 0; ic < IC; ++ic) {
      for (int kh = 0; kh < 3; ++kh) {
        for (int kw = 0; kw < 3; ++kw) {
          const int tap = kh * 3 + kw;
          const size_t srcIdx = ((static_cast<size_t>(oc) * IC + ic) * 3 + kh) * 3 + kw;
          const size_t dstIdx = (static_cast<size_t>(tap) * IC + ic) * ocPadded + oc;
          dst[dstIdx] = src[srcIdx];
        }
      }
    }
  }
  return dst;
}

uint8_t floatToFp8E4M3FN(float v) {
  const uint8_t sign = (v < 0.0f) ? 0x80u : 0u;
  const float a = std::fabs(v);
  if (a >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
  if (a == 0.0f) return sign;
  int best = 0;
  float bestDiff = a;
  for (int c = 1; c <= 0x7E; ++c) {
    const int e = (c >> 3) & 0xF;
    const int m = c & 0x7;
    const float val = (e == 0) ? std::ldexp(static_cast<float>(m), -9)
                               : std::ldexp(static_cast<float>(8 + m), e - 10);
    const float d = std::fabs(a - val);
    if (d < bestDiff || (d == bestDiff && (c & 1) == 0)) {
      bestDiff = d;
      best = c;
    }
  }
  return static_cast<uint8_t>(sign | best);
}

std::vector<uint8_t> repackWeight1x1Fp8(const TzaTensor& w, int ocPadded) {
  auto i8 = repackWeight1x1I8(w, ocPadded);
  std::vector<uint8_t> fp8(i8.size());
  for (size_t i = 0; i < i8.size(); ++i)
    fp8[i] = floatToFp8E4M3FN(static_cast<float>(i8[i]));
  return fp8;
}

std::vector<uint8_t> repackWeight3x3Fp8(const TzaTensor& w, int ocPadded) {
  auto i8 = repackWeight3x3I8(w, ocPadded);
  std::vector<uint8_t> fp8(i8.size());
  for (size_t i = 0; i < i8.size(); ++i)
    fp8[i] = floatToFp8E4M3FN(static_cast<float>(i8[i]));
  return fp8;
}

std::vector<float> padFloat1D(const TzaTensor& t, int cPadded) {
  if (t.dtype != TensorDType::Float32 || t.dims.size() != 1)
    throw std::runtime_error("Expected 1D F32 tensor: " + t.name);
  std::vector<float> out(static_cast<size_t>(cPadded), 0.0f);
  std::memcpy(out.data(), t.asFloat(), static_cast<size_t>(t.dims[0]) * sizeof(float));
  return out;
}

} // namespace oidn3_dx12
