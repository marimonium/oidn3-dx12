# Third-Party Notices & License Attributions

The original source code in this repository (DirectX 12 C++20 host code, HLSL SM 6.10 LinearAlgebra / SM 6.6 compute shaders, build scripts, and CLI tool) is licensed under the **MIT License** (see [`LICENSE`](LICENSE)).

Portions derived from third-party specifications or referencing third-party software, libraries, SDKs, and pre-trained model weights remain governed by their respective licenses as detailed below.

---

## 1. Intel® Open Image Denoise (OIDN 3 / `oidn3` branch & pre-trained weights)

- **Upstream Repository**: https://github.com/RenderKit/oidn/tree/oidn3
- **Copyright**: Copyright 2018–2026 Intel Corporation
- **License**: **Apache License, Version 2.0** (`SPDX-License-Identifier: Apache-2.0`)
- **Scope & Attribution**:
  - This project is an independent DirectX 12 SM 6.10 LinearAlgebra port of the **Kernel-Predicting U-Net (KPU-Net)** inference pipeline from Intel® Open Image Denoise 3 (`oidn3` branch).
  - The network architecture, mathematical formulations and constants (PU transfer function, E3M4 encoding, LSQ quantization semantics, autoexposure, disocclusion, Catmull-Rom warping, kernel-predicting multi-scale filter, and TZA v3 binary archive format) are derived from Intel® Open Image Denoise 3 and remain subject to the terms and attribution requirements of the **Apache License, Version 2.0**.
  - Pre-trained model weight files (`*.tza`, e.g. `rtvsd_col_alb_nrm_i8.tza`, `rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza`) are **not** stored in this repository; they are fetched locally via `scripts/setup_deps.ps1` from `RenderKit/oidn` and are licensed under the **Apache License, Version 2.0**.
  - Full license text: https://www.apache.org/licenses/LICENSE-2.0

---

## 2. TinyEXR & miniz (fetched via `third_party/oidn/external/tinyexr`)

- **TinyEXR**:
  - **Copyright**: Copyright (c) 2014–2021, Syoyo Fujita and many contributors
  - **License**: **BSD 3-Clause License**
  - **Upstream**: https://github.com/syoyo/tinyexr
- **miniz**:
  - **Copyright**: Copyright 2013–2014 RAD Game Tools and Valve Software; Copyright 2010–2014 Rich Geldreich and Tenacious Software LLC
  - **License**: **MIT License**
  - **Upstream**: https://github.com/richgel999/miniz

*(Neither library is committed to this repository; both are built from `third_party/oidn/external/tinyexr` fetched by `scripts/setup_deps.ps1`.)*

---

## 3. DirectX 12 Agility SDK, DXC, and WARP (fetched via `scripts/setup_deps.ps1`)

The following Microsoft NuGet packages are downloaded locally into `third_party/` by `scripts/setup_deps.ps1` and are **not** redistributed in this repository:

- **DirectX 12 Agility SDK (`Microsoft.Direct3D.D3D12`)**: Licensed under Microsoft's DirectX 12 Agility SDK license terms.
- **Microsoft WARP (`Microsoft.Direct3D.WARP`)**: Licensed under Microsoft's WARP NuGet package license terms.
- **DirectX Shader Compiler (`Microsoft.Direct3D.DXC`)**: Licensed under the **University of Illinois / NCSA Open Source License** and **Apache License, Version 2.0 with LLVM Exception** (https://github.com/microsoft/DirectXShaderCompiler).
