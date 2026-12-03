// TensorRT IPluginV3 wrapping the LayerNorm kernel.
//
// The ONNX parser has no importer for op type "VtqLayerNorm", so it falls back to the
// plugin registry and looks up a creator with that name (version "1"). Node attributes
// become plugin fields; the node's inputs (x, gamma, beta) become plugin inputs.
// Loading the shared library is enough to register the creator (REGISTER_TENSORRT_PLUGIN
// runs at load time).

#include <cstring>
#include <iostream>
#include <memory>
#include <new>
#include <vector>

#include <NvInferRuntime.h>
#include <cuda_fp16.h>

#include "layernorm_kernel.h"

using namespace nvinfer1;

namespace
{

constexpr char const* kName = "VtqLayerNorm";
constexpr char const* kVersion = "1";
constexpr char const* kNamespace = "";

class VtqLayerNormPlugin : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime
{
public:
    explicit VtqLayerNormPlugin(float epsilon)
        : mEpsilon(epsilon)
    {
        initFieldsToSerialize();
    }

    VtqLayerNormPlugin(VtqLayerNormPlugin const& other)
        : mEpsilon(other.mEpsilon)
    {
        initFieldsToSerialize();
    }

    // IPluginV3

    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override
    {
        switch (type)
        {
        case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuild*>(this);
        case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime*>(this);
        case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore*>(this);
        }
        return nullptr;
    }

    IPluginV3* clone() noexcept override
    {
        return new (std::nothrow) VtqLayerNormPlugin(*this);
    }

    // IPluginV3OneCore

    char const* getPluginName() const noexcept override
    {
        return kName;
    }

    char const* getPluginVersion() const noexcept override
    {
        return kVersion;
    }

    char const* getPluginNamespace() const noexcept override
    {
        return kNamespace;
    }

    // IPluginV3OneBuild

    int32_t getNbOutputs() const noexcept override
    {
        return 1;
    }

    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs, DynamicPluginTensorDesc const* out,
        int32_t nbOutputs) noexcept override
    {
        return (nbInputs == 3 && nbOutputs == 1) ? 0 : -1;
    }

    // inOut = [x, gamma, beta, y]. x/y: FP32 or FP16 (same type), gamma/beta: FP32. All linear.
    bool supportsFormatCombination(
        int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override
    {
        PluginTensorDesc const& desc = inOut[pos].desc;
        if (desc.format != TensorFormat::kLINEAR)
        {
            return false;
        }
        switch (pos)
        {
        case 0: return desc.type == DataType::kFLOAT || desc.type == DataType::kHALF;
        case 1:
        case 2: return desc.type == DataType::kFLOAT;
        case 3: return desc.type == inOut[0].desc.type;
        }
        return false;
    }

    int32_t getOutputDataTypes(
        DataType* outputTypes, int32_t nbOutputs, DataType const* inputTypes, int32_t nbInputs) const noexcept override
    {
        outputTypes[0] = inputTypes[0];
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const* inputs, int32_t nbInputs, DimsExprs const* shapeInputs,
        int32_t nbShapeInputs, DimsExprs* outputs, int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept override
    {
        outputs[0] = inputs[0];
        return 0;
    }

    // IPluginV3OneRuntime

    int32_t onShapeChange(
        PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept override
    {
        return 0;
    }

    int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc, void const* const* inputs,
        void* const* outputs, void* workspace, cudaStream_t stream) noexcept override
    {
        Dims const& dims = inputDesc[0].dims;
        int const cols = static_cast<int>(dims.d[dims.nbDims - 1]);
        int64_t rows = 1;
        for (int i = 0; i < dims.nbDims - 1; ++i)
        {
            rows *= dims.d[i];
        }

        auto const* gamma = static_cast<float const*>(inputs[1]);
        auto const* beta = static_cast<float const*>(inputs[2]);
        cudaError_t err;
        if (inputDesc[0].type == DataType::kFLOAT)
        {
            err = vtq::layerNorm<float>(static_cast<float const*>(inputs[0]), gamma, beta,
                static_cast<float*>(outputs[0]), static_cast<int>(rows), cols, mEpsilon, stream);
        }
        else
        {
            err = vtq::layerNorm<__half>(static_cast<__half const*>(inputs[0]), gamma, beta,
                static_cast<__half*>(outputs[0]), static_cast<int>(rows), cols, mEpsilon, stream);
        }
        if (err != cudaSuccess)
        {
            std::cerr << "VtqLayerNorm: " << cudaGetErrorString(err) << std::endl;
            return -1;
        }
        return 0;
    }

    IPluginV3* attachToContext(IPluginResourceContext* context) noexcept override
    {
        return clone();
    }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override
    {
        return &mFieldsToSerialize;
    }

private:
    void initFieldsToSerialize()
    {
        mFields.clear();
        mFields.emplace_back("epsilon", &mEpsilon, PluginFieldType::kFLOAT32, 1);
        mFieldsToSerialize.nbFields = static_cast<int32_t>(mFields.size());
        mFieldsToSerialize.fields = mFields.data();
    }

    float mEpsilon;
    std::vector<PluginField> mFields;
    PluginFieldCollection mFieldsToSerialize{};
};

class VtqLayerNormPluginCreator : public IPluginCreatorV3One
{
public:
    VtqLayerNormPluginCreator()
    {
        mFields.emplace_back("epsilon", nullptr, PluginFieldType::kFLOAT32, 1);
        mFieldNames.nbFields = static_cast<int32_t>(mFields.size());
        mFieldNames.fields = mFields.data();
    }

    char const* getPluginName() const noexcept override
    {
        return kName;
    }

    char const* getPluginVersion() const noexcept override
    {
        return kVersion;
    }

    char const* getPluginNamespace() const noexcept override
    {
        return kNamespace;
    }

    PluginFieldCollection const* getFieldNames() noexcept override
    {
        return &mFieldNames;
    }

    IPluginV3* createPlugin(char const* name, PluginFieldCollection const* fc, TensorRTPhase phase) noexcept override
    {
        float epsilon = 1e-5f;
        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            PluginField const& f = fc->fields[i];
            if (std::strcmp(f.name, "epsilon") == 0 && f.type == PluginFieldType::kFLOAT32)
            {
                epsilon = *static_cast<float const*>(f.data);
            }
        }
        return new (std::nothrow) VtqLayerNormPlugin(epsilon);
    }

private:
    std::vector<PluginField> mFields;
    PluginFieldCollection mFieldNames{};
};

} // namespace

REGISTER_TENSORRT_PLUGIN(VtqLayerNormPluginCreator);
