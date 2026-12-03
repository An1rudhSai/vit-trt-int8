#!/usr/bin/env bash
# Builds kernels/build/libvtq_plugins.so against the pip-installed TensorRT.
# The pip wheel ships libnvinfer but no headers, so headers are fetched from the
# NVIDIA/TensorRT repo at the branch matching the installed version.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python}
TRT_VERSION=$($PY -c "import tensorrt; print(tensorrt.__version__)")
TRT_MM=$(echo "$TRT_VERSION" | cut -d. -f1,2)
TRT_MAJOR=$(echo "$TRT_VERSION" | cut -d. -f1)
TRT_LIB_DIR=$($PY - <<'PY'
import glob, os, site
for d in site.getsitepackages():
    hits = glob.glob(os.path.join(d, "tensorrt*", "libnvinfer.so.*"))
    if hits:
        print(os.path.dirname(hits[0]))
        break
PY
)
[ -n "$TRT_LIB_DIR" ] || { echo "libnvinfer.so not found in site-packages"; exit 1; }
echo "TensorRT $TRT_VERSION, libs in $TRT_LIB_DIR"

mkdir -p build/include
if [ ! -f "build/include/.version-$TRT_MM" ]; then
    rm -f build/include/*.h build/include/.version-*
    for h in NvInfer.h NvInferImpl.h NvInferLegacyDims.h NvInferPluginBase.h NvInferRuntime.h NvInferRuntimeBase.h \
             NvInferRuntimeCommon.h NvInferRuntimePlugin.h NvInferVersion.h; do
        curl -sfL "https://raw.githubusercontent.com/NVIDIA/TensorRT/release/$TRT_MM/include/$h" -o "build/include/$h"
    done
    touch "build/include/.version-$TRT_MM"
fi

NVCC=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
"$NVCC" -O3 -std=c++17 -shared -Xcompiler -fPIC -arch=native -Ibuild/include \
    layernorm_kernel.cu layernorm_plugin.cpp \
    -o build/libvtq_plugins.so \
    -L"$TRT_LIB_DIR" -l:libnvinfer.so.$TRT_MAJOR -Xlinker -rpath,"$TRT_LIB_DIR"
echo "built kernels/build/libvtq_plugins.so"
