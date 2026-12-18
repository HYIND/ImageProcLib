# Prepare local Android dependencies (large files, not tracked in Git):
#   1) app/src/main/jniLibs/<abi>/libonnxruntime.so
#        extracted from the onnxruntime-android AAR on Maven Central
#   2) app/src/main/assets/model/doc_unet.onnx
#        copied from <repo>/bin/model/doc_unet.onnx
#   3) OpenCV Android SDK (manual):
#        download https://github.com/opencv/opencv/releases/download/4.14.0/opencv-4.14.0-android-sdk.zip
#        and put its sdk directory at <repo>/ThirdParty/opencv-android-sdk/sdk
#        (only sdk/native with jni, staticlibs, 3rdparty/libs and libs is needed)
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File AndroidApp\scripts\prepare-deps.ps1
#   add -Force to re-download / re-copy

param(
    [string]$OrtVersion = "1.32.0",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$abiList = @("arm64-v8a", "x86_64")
$appMain = (Resolve-Path (Join-Path $PSScriptRoot "..\app\src\main")).Path
$jniLibs = Join-Path $appMain "jniLibs"
$modelDst = Join-Path $appMain "assets\model\doc_unet.onnx"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$modelSrc = Join-Path $repoRoot "bin\model\doc_unet.onnx"
$opencvDir = Join-Path $repoRoot "ThirdParty\opencv-android-sdk"

# ---------- 1) ONNX Runtime .so ----------
$missingAbis = @()
foreach ($abi in $abiList) {
    $so = Join-Path $jniLibs "$abi\libonnxruntime.so"
    if ($Force -or -not (Test-Path $so)) { $missingAbis += $abi }
}

if ($missingAbis.Count -gt 0) {
    $url = "https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/$OrtVersion/onnxruntime-android-$OrtVersion.aar"
    $tmp = Join-Path $env:TEMP "ort-android-$OrtVersion"
    New-Item -ItemType Directory -Force -Path $tmp | Out-Null
    $aar = Join-Path $tmp "ort.aar"
    $zip = Join-Path $tmp "ort.zip"
    Write-Host "Downloading $url"
    Invoke-WebRequest -Uri $url -OutFile $aar
    Copy-Item $aar $zip -Force
    Expand-Archive -Path $zip -DestinationPath $tmp -Force

    foreach ($abi in $missingAbis) {
        $src = Join-Path $tmp "jni\$abi\libonnxruntime.so"
        if (-not (Test-Path $src)) { throw "libonnxruntime.so for $abi not found in AAR" }
        $dstDir = Join-Path $jniLibs $abi
        New-Item -ItemType Directory -Force -Path $dstDir | Out-Null
        Copy-Item $src (Join-Path $dstDir "libonnxruntime.so") -Force
        Write-Host "Placed jniLibs/$abi/libonnxruntime.so"
    }
    Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
} else {
    Write-Host "jniLibs/libonnxruntime.so already exists, skipped (-Force to overwrite)"
}

# ---------- 2) Model ----------
if ($Force -or -not (Test-Path $modelDst)) {
    if (Test-Path $modelSrc) {
        New-Item -ItemType Directory -Force -Path (Split-Path $modelDst) | Out-Null
        Copy-Item $modelSrc $modelDst -Force
        Write-Host "Copied model to assets/model/doc_unet.onnx"
    } else {
        Write-Warning "Missing $modelSrc; place doc_unet.onnx at $modelDst manually"
    }
} else {
    Write-Host "assets/model/doc_unet.onnx already exists, skipped (-Force to overwrite)"
}

# ---------- 3) OpenCV Android SDK ----------
if (Test-Path (Join-Path $opencvDir "sdk\native\jni\OpenCVConfig.cmake")) {
    Write-Host "ThirdParty/opencv-android-sdk is ready"
} else {
    Write-Warning "Missing ThirdParty/opencv-android-sdk; download opencv-4.14.0-android-sdk.zip and put sdk at $opencvDir\sdk"
}
