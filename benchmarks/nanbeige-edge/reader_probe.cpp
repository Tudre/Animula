// Isolate the v0.12.1 checkpoint reader. No engines, weight transforms or generation.
#include "runtime/weight/checkpointReader.h"
#include <fstream>
#include <iostream>
#include <algorithm>
#include <cstring>
#include <cuda_runtime_api.h>
#include <stdexcept>

using trt_edgellm::rt::CheckpointReader;

long kib(std::string const& field) {
    std::ifstream in("/proc/meminfo");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind(field + ":", 0) == 0)
            return std::stol(line.substr(field.size() + 1));
    }
    throw std::runtime_error("missing memory counter");
}

void snapshot(CheckpointReader const& reader, char const* label, char const* stage) {
    std::ifstream in("/proc/self/smaps");
    std::string line;
    bool match = false;
    long rss = 0, anon = 0, dirty = 0, mappings = 0;
    while (std::getline(in, line)) {
        if (line.find('-') < line.find(' ')) {
            match = line.find("/model.safetensors") != std::string::npos;
            if (match) ++mappings;
        } else if (match) {
            if (line.rfind("Rss:", 0) == 0) rss += std::stol(line.substr(4));
            if (line.rfind("Anonymous:", 0) == 0) anon += std::stol(line.substr(10));
            if (line.rfind("Private_Dirty:", 0) == 0) dirty += std::stol(line.substr(14));
        }
    }
    if (!mappings) throw std::runtime_error("no checkpoint mapping visible");
    std::cout << label << ',' << stage << ',' << reader.registeredBytes() << ',' << rss << ','
              << anon << ',' << dirty << ',' << kib("MemAvailable") << ',' << kib("SwapFree") << std::endl;
}

void cudaCheck(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// Exercise the mapped CUDA pointer, then check every returned byte against the source.
void verify(CheckpointReader& reader, std::vector<std::string> const& keys) {
    std::vector<unsigned char> copy(1 << 20);
    void* buffer = nullptr;
    cudaCheck(cudaMalloc(&buffer, copy.size()));
    for (auto const& key : keys) {
        CheckpointReader::View view;
        if (!reader.find(key, view) || !view.deviceData) throw std::runtime_error("missing CUDA view");
        for (size_t pos = 0; pos < view.bytes; pos += copy.size()) {
            size_t bytes = std::min(copy.size(), view.bytes - pos);
            cudaCheck(cudaMemcpy(buffer, view.deviceData + pos, bytes, cudaMemcpyDeviceToDevice));
            cudaCheck(cudaMemcpy(copy.data(), buffer, bytes, cudaMemcpyDeviceToHost));
            if (std::memcmp(view.data + pos, copy.data(), bytes)) throw std::runtime_error("copy mismatch");
        }
    }
    cudaCheck(cudaFree(buffer));
}

void check(char const* root, char const* label, std::vector<std::string> const& keys, size_t expected) {
    if (kib("MemAvailable") < 3500 * 1024 || kib("SwapFree") < 1024 * 1024)
        throw std::runtime_error("insufficient memory margin");
    CheckpointReader reader(root);
    size_t n = 0;
    for (auto const& key : keys) {
        auto bytes = reader.locate(key).bytes;
        if (bytes > expected - n) throw std::runtime_error("unexpected tensor size");
        n += bytes;
    }
    if (n != expected) throw std::runtime_error("wrong conversion");
    snapshot(reader, label, "mapped");
    reader.registerTensors(keys);
    snapshot(reader, label, "registered");
    verify(reader, keys);
    snapshot(reader, label, "verified");
    reader.unregisterTensors();
    snapshot(reader, label, "unregistered");
    reader.discardTensors(keys);
    snapshot(reader, label, "discarded");
    if (reader.registeredBytes()) throw std::runtime_error("registration left active");
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    int supported = 0;
    cudaCheck(cudaDeviceGetAttribute(&supported, cudaDevAttrHostRegisterReadOnlySupported, 0));
    if (!supported) throw std::runtime_error("read-only registration unsupported");
    std::cout << "tensor,stage,registered_bytes,rss_kib,anonymous_kib,private_dirty_kib,available_kib,swap_free_kib\n";
    check(argv[1], "base_head", {"lm_head.qweight", "lm_head.qzeros"}, 257190912);
    check(argv[2], "draft_fc", {"fc.weight"}, 94371840);
    check(argv[1], "draft_head", {"lm_head.qweight", "lm_head.qzeros"}, 257190912);
}
