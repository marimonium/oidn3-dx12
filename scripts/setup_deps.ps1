# Fetches third-party dependencies required to build oidn3_dx12:
#   - RenderKit/oidn (oidn3 branch + weights submodule)
#   - Microsoft.Direct3D.D3D12 1.621.0 (DirectX 12 Agility SDK, SM 6.10 LinAlg)
#   - Microsoft.Direct3D.DXC 1.10.2611.19 (DirectX Shader Compiler, SM 6.10)
#   - Microsoft.Direct3D.WARP 1.0.23 (WARP software adapter with SM 6.10 LinAlg)

$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Force -Path "third_party/downloads", "third_party/agility_sdk", "third_party/dxc", "third_party/warp" | Out-Null

if (-not (Test-Path "third_party/oidn/.git")) {
    Write-Host "Cloning RenderKit/oidn (oidn3 branch)..."
    git clone --depth 1 --branch oidn3 https://github.com/RenderKit/oidn.git third_party/oidn
}
Write-Host "Updating OIDN 3 weights submodule..."
git -C third_party/oidn submodule update --init --depth 1 weights

$packages = @(
    @{
        Name = "Microsoft.Direct3D.D3D12 1.621.0"
        Url  = "https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.d3d12/1.621.0/microsoft.direct3d.d3d12.1.621.0.nupkg"
        Zip  = "third_party/downloads/d3d12.1.621.0.nupkg"
        Dest = "third_party/agility_sdk"
    },
    @{
        Name = "Microsoft.Direct3D.DXC 1.10.2611.19"
        Url  = "https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.dxc/1.10.2611.19/microsoft.direct3d.dxc.1.10.2611.19.nupkg"
        Zip  = "third_party/downloads/dxc.1.10.2611.19.nupkg"
        Dest = "third_party/dxc"
    },
    @{
        Name = "Microsoft.Direct3D.WARP 1.0.23"
        Url  = "https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.warp/1.0.23/microsoft.direct3d.warp.1.0.23.nupkg"
        Zip  = "third_party/downloads/warp.1.0.23.nupkg"
        Dest = "third_party/warp"
    }
)

foreach ($pkg in $packages) {
    if (-not (Test-Path $pkg.Zip)) {
        Write-Host "Downloading $($pkg.Name)..."
        curl.exe -L --fail -o $pkg.Zip $pkg.Url
    }
    Write-Host "Extracting $($pkg.Name)..."
    tar.exe -xf $pkg.Zip -C $pkg.Dest
}

Write-Host "Done! All dependencies are ready in third_party/."
