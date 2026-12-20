// Exercise the v0.12.1 weight manager without loading either TensorRT engine.
#include "common/safetensorsUtils.h"
#include "runtime/config/llmEngineConfig.h"
#include "runtime/state/externalWeightManager.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace fs = std::filesystem;
namespace rt = trt_edgellm::rt;
using Json = nlohmann::json;
using Manager = rt::ExternalWeightManager;

static void require(bool ok, std::string const& error)
{
    if (!ok) throw std::runtime_error(error);
}

static void options(bool readOnly, bool share)
{
    require(setenv("EDGELLM_READONLY_CHECKPOINT", readOnly ? "1" : "0", 1) == 0
            && setenv("EDGELLM_SHARE_NANBEIGE_HEAD", share ? "1" : "0", 1) == 0, "setenv");
}

static bool isHead(std::string const& name)
{
    return name == "lm_head.qweight" || name == "lm_head.scales";
}

// Expose the generated binding shapes and types through the encoder validation API.
class Inputs final : public rt::ModelView
{
public:
    explicit Inputs(Json const& config)
    {
        for (auto const& x : config.at("checkpoint_weight_bindings"))
        {
            names.push_back(x.at("engine_name").get<std::string>());
            specs.emplace(names.back(), x);
        }
    }

    int32_t getNumIOTensors() const override { return static_cast<int32_t>(names.size()); }
    char const* getIOTensorName(int32_t i) const override { return names.at(i).c_str(); }
    bool hasIOTensor(char const* name) const override { return specs.count(name) != 0; }
    bool isInput(char const* name) const override { return hasIOTensor(name); }
    trt_edgellm::DataType getBindingDataType(char const* name) const override
    {
        return rt::safetensors::dataTypeFromString(specs.at(name).at("dtype").get<std::string>());
    }
    std::optional<rt::Coords> declaredShape(char const* name) const override
    {
        return rt::Coords(specs.at(name).at("shape").get<std::vector<int64_t>>());
    }

private:
    std::map<std::string, Json> specs;
    std::vector<std::string> names;
};

struct View
{
    unsigned char const* ptr;
    size_t bytes;
};
using Views = std::map<std::string, View>;

static Views bindInputs(Manager& manager, Json const& config)
{
    Views result;
    manager.bindToModel(Inputs(config), [&](rt::Tensor& t) {
        result.emplace(t.getName(), View{static_cast<unsigned char const*>(t.rawPointer()),
                                     static_cast<size_t>(t.getMemoryCapacity())});
    }, "test");
    require(result.size() == config.at("checkpoint_weight_bindings").size(), "missing inputs");
    return result;
}

static size_t compare(Views const& expected, Views const& actual)
{
    size_t total = 0;
    std::vector<unsigned char> a(1 << 20), b(a.size());
    require(expected.size() == actual.size(), "binding count changed");
    for (auto const& [name, src] : expected)
    {
        auto const dst = actual.at(name);
        require(src.bytes && src.bytes == dst.bytes && src.ptr != dst.ptr, "bad reference for " + name);
        for (size_t offset = 0; offset < src.bytes; offset += a.size())
        {
            auto n = std::min(a.size(), src.bytes - offset);
            require(cudaMemcpy(a.data(), src.ptr + offset, n, cudaMemcpyDeviceToHost) == cudaSuccess
                    && cudaMemcpy(b.data(), dst.ptr + offset, n, cudaMemcpyDeviceToHost) == cudaSuccess,
                "CUDA read failed for " + name);
            require(std::memcmp(a.data(), b.data(), n) == 0, "transform mismatch for " + name);
        }
        total += src.bytes;
    }
    return total;
}

static Json subset(Json config, bool includeProjection)
{
    Json kept = Json::array();
    for (auto const& x : config.at("checkpoint_weight_bindings"))
    {
        auto name = x.at("engine_name").get<std::string>();
        if (isHead(name) || (includeProjection && name == "fc.weight")) kept.push_back(x);
    }
    require(kept.size() == (includeProjection ? 3 : 2), "wrong fixture");
    config["checkpoint_weight_bindings"] = kept;
    return config;
}

static void writeConfig(fs::path const& path, Json const& config)
{
    std::ofstream f(path);
    f << config;
    f.close();
    require(f.good(), "could not write temporary metadata");
}

int main(int argc, char** argv)
try
{
    require(argc == 3, "usage: test_lowmem PORT_ROOT NEW_SCRATCH_DIR");
    fs::path const root(argv[1]), tmp(argv[2]), bundle = root / "paired8";
    require(fs::create_directory(tmp), "use a fresh directory outside Git");
    auto const base = subset(Json::parse(std::ifstream(bundle / "base_config.json")), false);
    auto const draft = Json::parse(std::ifstream(bundle / "draft_config.json"));
    require(draft.at("checkpoint_weight_bindings").size() == 116, "wrong draft");
    writeConfig(tmp / "base.json", base);

    auto loadDraft = [&](Manager& manager, Json const& config, Manager const* owner) {
        writeConfig(tmp / "draft.json", config);
        manager.load(bundle, tmp / "draft.json", nullptr, root / "draft4", root / "int4",
            std::nullopt, std::nullopt, {}, owner);
        return bindInputs(manager, config);
    };

    // The baseline has no target manager. Its two head tensors are independently transformed.
    Manager reference;
    options(false, false);
    auto original = loadDraft(reference, draft, nullptr);
    Manager survivor;
    Views shared;
    {
        options(true, true);
        Manager target;
        target.load(bundle, tmp / "base.json", nullptr, root / "int4");
        auto head = bindInputs(target, base);
        Manager moved(std::move(target));

        // A change to either recipe must disable both aliases, as must the opt-out.
        for (int test = 0; test < 2; ++test)
        {
            options(true, test != 0);
            Json small = subset(draft, true);
            if (test == 1) small["checkpoint_weight_bindings"].back()["source_layout"] = "fp16";
            Manager independent;
            auto got = loadDraft(independent, small, &moved);
            for (auto const& [name, view] : head)
                require(got.at(name).ptr != view.ptr, "unexpected alias " + name);
        }

        options(true, true);
        Manager borrower;
        shared = loadDraft(borrower, draft, &moved);
        for (auto const& [name, view] : head)
            require(shared.at(name).ptr == view.ptr, "head was copied " + name);
        survivor = std::move(borrower);
    }
    // All base and moved-from managers are gone. Force reads of both shared inputs.
    auto const bytes = compare(original, shared);
    std::cout << "PASS: " << shared.size() << " transformed inputs, " << bytes
              << " bytes matched, two shared addresses survived owner destruction and both fallbacks copied\n";
    return 0;
}
catch (std::exception const& error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
