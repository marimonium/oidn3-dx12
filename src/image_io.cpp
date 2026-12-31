#include "oidn3_dx12.h"

#include "tinyexr.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace oidn3_dx12 {

namespace {

std::string toLowerExt(const std::string& path) {
  auto pos = path.find_last_of('.');
  if (pos == std::string::npos) return "";
  std::string ext = path.substr(pos + 1);
  for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return ext;
}

uint16_t floatToHalfBits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  uint32_t exp = (bits >> 23) & 0xFFu;
  uint32_t mant = bits & 0x7FFFFFu;

  if (exp == 0xFFu) {
    if (mant != 0) return static_cast<uint16_t>(sign | 0x7E00u); // NaN
    return static_cast<uint16_t>(sign | 0x7C00u);               // Inf
  }
  int newExp = static_cast<int>(exp) - 127 + 15;
  if (newExp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  if (newExp <= 0) {
    if (newExp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    int shift = 14 - newExp;
    uint32_t halfMant = mant >> shift;
    uint32_t rem = mant & ((1u << shift) - 1u);
    uint32_t halfWay = 1u << (shift - 1);
    if (rem > halfWay || (rem == halfWay && (halfMant & 1u))) halfMant++;
    return static_cast<uint16_t>(sign | halfMant);
  }
  uint32_t halfMant = mant >> 13;
  uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (halfMant & 1u))) {
    halfMant++;
    if (halfMant == 0x400u) {
      halfMant = 0;
      newExp++;
      if (newExp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(newExp) << 10) | halfMant);
}

HostImage loadEXR(const std::string& path) {
  EXRVersion version;
  if (ParseEXRVersionFromFile(&version, path.c_str()) != TINYEXR_SUCCESS)
    throw std::runtime_error("Failed to parse EXR version: " + path);
  if (version.multipart || version.non_image)
    throw std::runtime_error("Multipart/deep EXR not supported: " + path);

  EXRHeader header;
  InitEXRHeader(&header);
  const char* err = nullptr;
  int ret = ParseEXRHeaderFromFile(&header, &version, path.c_str(), &err);
  if (ret != TINYEXR_SUCCESS) {
    std::string msg = err ? err : "ParseEXRHeaderFromFile failed";
    if (err) FreeEXRErrorMessage(err);
    FreeEXRHeader(&header);
    throw std::runtime_error("EXR header error (" + path + "): " + msg);
  }

  for (int c = 0; c < header.num_channels; ++c) {
    if (header.pixel_types[c] == TINYEXR_PIXELTYPE_HALF)
      header.requested_pixel_types[c] = TINYEXR_PIXELTYPE_FLOAT;
  }

  std::vector<int> channels(header.num_channels);
  std::iota(channels.begin(), channels.end(), 0);

  auto findChannel = [&](const char* name) {
    return std::find_if(channels.begin(), channels.end(), [&](int c) {
      return std::strcmp(header.channels[c].name, name) == 0;
    });
  };

  if (findChannel("R") != channels.end() || findChannel("G") != channels.end() ||
      findChannel("B") != channels.end()) {
    auto dst = channels.begin();
    for (const char* name : { "R", "G", "B", "A" }) {
      auto src = findChannel(name);
      if (src != channels.end()) std::iter_swap(dst++, src);
    }
  } else if (channels.size() == 2 && findChannel("Y") != channels.end() &&
             findChannel("A") != channels.end()) {
    std::iter_swap(channels.begin(), findChannel("Y"));
  }

  EXRImage exrImg;
  InitEXRImage(&exrImg);
  err = nullptr;
  ret = LoadEXRImageFromFile(&exrImg, &header, path.c_str(), &err);
  if (ret != TINYEXR_SUCCESS) {
    std::string msg = err ? err : "LoadEXRImageFromFile failed";
    if (err) FreeEXRErrorMessage(err);
    FreeEXRHeader(&header);
    throw std::runtime_error("EXR load error (" + path + "): " + msg);
  }

  HostImage out;
  out.width = exrImg.width;
  out.height = exrImg.height;
  out.channels = std::min(header.num_channels, 4);
  out.isHalf = true;
  for (int c = 0; c < out.channels; ++c) {
    if (header.pixel_types[channels[c]] != TINYEXR_PIXELTYPE_HALF)
      out.isHalf = false;
  }
  out.data.resize(static_cast<size_t>(out.width) * out.height * out.channels, 0.0f);

  auto copyRegion = [&](unsigned char** planes, int w, int h, int stride, int xOff, int yOff) {
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        for (int c = 0; c < out.channels; ++c) {
          int ch = channels[c];
          size_t sIdx = static_cast<size_t>(y) * stride + x;
          float v = (header.pixel_types[ch] == TINYEXR_PIXELTYPE_UINT)
                        ? static_cast<float>(reinterpret_cast<const uint32_t*>(planes[ch])[sIdx])
                        : reinterpret_cast<const float*>(planes[ch])[sIdx];
          out.data[(static_cast<size_t>(y + yOff) * out.width + (x + xOff)) * out.channels + c] = v;
        }
      }
    }
  };

  if (header.tiled) {
    for (int t = 0; t < exrImg.num_tiles; ++t) {
      const auto& tile = exrImg.tiles[t];
      int xOff = tile.offset_x * header.tile_size_x;
      int yOff = tile.offset_y * header.tile_size_y;
      copyRegion(tile.images, tile.width, tile.height, header.tile_size_x, xOff, yOff);
    }
  } else {
    copyRegion(exrImg.images, out.width, out.height, out.width, 0, 0);
  }

  FreeEXRImage(&exrImg);
  FreeEXRHeader(&header);
  return out;
}

void saveEXR(const std::string& path, const HostImage& img, bool saveAsHalf) {
  EXRHeader header;
  InitEXRHeader(&header);
  EXRImage exrImg;
  InitEXRImage(&exrImg);

  const int C = img.channels;
  if (C < 1 || C > 4)
    throw std::runtime_error("saveEXR supports 1..4 channels");

  static const char* names1[1] = { "Y" };
  static const char* names2[2] = { "X", "Y" };
  static const char* names3[3] = { "B", "G", "R" };
  static const char* names4[4] = { "A", "B", "G", "R" };
  const char** chNames = (C == 1) ? names1 : (C == 2) ? names2 : (C == 3) ? names3 : names4;
  // Map output EXR channel index -> HostImage interleaved channel index
  int srcOrder[4] = { 0, 1, 2, 3 };
  if (C == 3) { srcOrder[0] = 2; srcOrder[1] = 1; srcOrder[2] = 0; }
  else if (C == 4) { srcOrder[0] = 3; srcOrder[1] = 2; srcOrder[2] = 1; srcOrder[3] = 0; }

  const size_t numPix = static_cast<size_t>(img.width) * img.height;
  std::vector<std::vector<float>> planesF32;
  std::vector<std::vector<uint16_t>> planesF16;
  std::vector<unsigned char*> imagePtrs(C);

  if (saveAsHalf) {
    planesF16.resize(C, std::vector<uint16_t>(numPix));
    for (size_t i = 0; i < numPix; ++i) {
      for (int c = 0; c < C; ++c)
        planesF16[c][i] = floatToHalfBits(img.data[i * C + srcOrder[c]]);
    }
    for (int c = 0; c < C; ++c)
      imagePtrs[c] = reinterpret_cast<unsigned char*>(planesF16[c].data());
  } else {
    planesF32.resize(C, std::vector<float>(numPix));
    for (size_t i = 0; i < numPix; ++i) {
      for (int c = 0; c < C; ++c)
        planesF32[c][i] = img.data[i * C + srcOrder[c]];
    }
    for (int c = 0; c < C; ++c)
      imagePtrs[c] = reinterpret_cast<unsigned char*>(planesF32[c].data());
  }

  exrImg.num_channels = C;
  exrImg.width = img.width;
  exrImg.height = img.height;
  exrImg.images = imagePtrs.data();

  header.num_channels = C;
  header.compression_type = TINYEXR_COMPRESSIONTYPE_ZIP;
  std::vector<EXRChannelInfo> chInfo(C);
  std::vector<int> pixelTypes(C, saveAsHalf ? TINYEXR_PIXELTYPE_HALF : TINYEXR_PIXELTYPE_FLOAT);
  std::vector<int> reqTypes(C, saveAsHalf ? TINYEXR_PIXELTYPE_HALF : TINYEXR_PIXELTYPE_FLOAT);
  for (int c = 0; c < C; ++c) {
    std::memset(&chInfo[c], 0, sizeof(EXRChannelInfo));
    std::strncpy(chInfo[c].name, chNames[c], 255);
  }
  header.channels = chInfo.data();
  header.pixel_types = pixelTypes.data();
  header.requested_pixel_types = reqTypes.data();

  const char* err = nullptr;
  int ret = SaveEXRImageToFile(&exrImg, &header, path.c_str(), &err);
  if (ret != TINYEXR_SUCCESS) {
    std::string msg = err ? err : "SaveEXRImageToFile failed";
    if (err) FreeEXRErrorMessage(err);
    throw std::runtime_error("EXR save error (" + path + "): " + msg);
  }
}

HostImage loadPFM(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot open PFM: " + path);
  std::string magic;
  f >> magic;
  int C = 0;
  if (magic == "PF") C = 3;
  else if (magic == "Pf") C = 1;
  else if (magic == "P=") C = 2;
  else throw std::runtime_error("Invalid PFM magic: " + path);

  int W = 0, H = 0;
  float scale = 0.0f;
  f >> W >> H >> scale;
  f.get();
  if (!f || scale >= 0.0f)
    throw std::runtime_error("Unsupported or invalid PFM header: " + path);
  scale = std::fabs(scale);

  HostImage img;
  img.width = W;
  img.height = H;
  img.channels = C;
  img.data.resize(static_cast<size_t>(W) * H * C);
  for (int h = 0; h < H; ++h) {
    for (int w = 0; w < W; ++w) {
      for (int c = 0; c < C; ++c) {
        float v = 0.0f;
        f.read(reinterpret_cast<char*>(&v), sizeof(float));
        img.data[(static_cast<size_t>(H - 1 - h) * W + w) * C + c] = v * scale;
      }
    }
  }
  return img;
}

void savePFM(const std::string& path, const HostImage& img) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot write PFM: " + path);
  const char* magic = (img.channels == 3) ? "PF" : (img.channels == 1) ? "Pf" : (img.channels == 2) ? "P=" : nullptr;
  if (!magic) throw std::runtime_error("PFM supports 1, 2, or 3 channels");
  f << magic << "\n" << img.width << " " << img.height << "\n-1.0\n";
  for (int h = 0; h < img.height; ++h) {
    for (int w = 0; w < img.width; ++w) {
      for (int c = 0; c < img.channels; ++c) {
        float v = img.data[(static_cast<size_t>(img.height - 1 - h) * img.width + w) * img.channels + c];
        f.write(reinterpret_cast<const char*>(&v), sizeof(float));
      }
    }
  }
}

} // namespace

HostImage loadImage(const std::string& path) {
  std::string ext = toLowerExt(path);
  if (ext == "exr") return loadEXR(path);
  if (ext == "pfm") return loadPFM(path);
  throw std::runtime_error("Unsupported image extension (expected .exr or .pfm): " + path);
}

void saveImage(const std::string& path, const HostImage& img, bool saveAsHalf) {
  std::string ext = toLowerExt(path);
  if (ext == "exr") { saveEXR(path, img, saveAsHalf); return; }
  if (ext == "pfm") { savePFM(path, img); return; }
  throw std::runtime_error("Unsupported output extension (expected .exr or .pfm): " + path);
}

ImageMetrics compareImages(const HostImage& a, const HostImage& b) {
  if (a.width != b.width || a.height != b.height || a.channels != b.channels)
    throw std::runtime_error("compareImages: dimension or channel mismatch");
  ImageMetrics m;
  m.numValues = a.data.size();
  double sumAbs = 0.0;
  double sumSq = 0.0;
  double maxAbs = 0.0;
  double maxRef = 0.0;
  for (size_t i = 0; i < m.numValues; ++i) {
    double da = static_cast<double>(a.data[i]);
    double db = static_cast<double>(b.data[i]);
    double d = std::fabs(da - db);
    sumAbs += d;
    sumSq += d * d;
    if (d > maxAbs) maxAbs = d;
    if (std::fabs(db) > maxRef) maxRef = std::fabs(db);
  }
  if (m.numValues > 0) {
    m.meanAbsError = sumAbs / static_cast<double>(m.numValues);
    m.maxAbsError = maxAbs;
    m.rmse = std::sqrt(sumSq / static_cast<double>(m.numValues));
    double peak = std::max(1.0, maxRef);
    m.psnrDb = (m.rmse > 0.0) ? (20.0 * std::log10(peak / m.rmse)) : std::numeric_limits<double>::infinity();
  }
  return m;
}

} // namespace oidn3_dx12
