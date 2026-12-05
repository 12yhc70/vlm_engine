#include "vlm/core/weight_loader.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace vlm {

namespace {

// RAII wrapper for pinned host staging buffer
class PinnedHostBuffer {
public:
    explicit PinnedHostBuffer(size_t bytes) : bytes_(bytes) {
        CUDA_CHECK(cudaMallocHost(&ptr_, bytes_));
    }
    ~PinnedHostBuffer() {
        if (ptr_ != nullptr) {
            cudaFreeHost(ptr_);
        }
    }
    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

    uint8_t* data() noexcept { return ptr_; }
    size_t bytes() const noexcept { return bytes_; }

private:
    uint8_t* ptr_ = nullptr;
    size_t bytes_ = 0;
};

}  // namespace

WeightLoader::WeightLoader(const std::string& bin_path) {
    load(bin_path);
}

void WeightLoader::load(const std::string& bin_path) {
    std::ifstream fin(bin_path, std::ios::binary | std::ios::ate);
    if (!fin) {
        throw std::runtime_error("WeightLoader: failed to open file: " + bin_path);
    }

    const uint64_t actual_file_size = static_cast<uint64_t>(fin.tellg());
    if (actual_file_size < sizeof(WeightFileHeader)) {
        throw std::runtime_error("WeightLoader: file smaller than WeightFileHeader");
    }

    // 1. Read & validate header
    fin.seekg(0, std::ios::beg);
    fin.read(reinterpret_cast<char*>(&header_), sizeof(WeightFileHeader));
    if (!fin || !validate_weight_header(header_)) {
        throw std::runtime_error("WeightLoader: invalid VLMW4A16 header in " + bin_path);
    }
    if (header_.total_file_size != actual_file_size) {
        std::ostringstream oss;
        oss << "WeightLoader: file size mismatch (header=" << header_.total_file_size
            << ", actual=" << actual_file_size << ")";
        throw std::runtime_error(oss.str());
    }
    if (header_.data_section_offset >= actual_file_size) {
        throw std::runtime_error("WeightLoader: invalid data_section_offset");
    }

    // 2. Read TensorEntry directory table
    std::vector<TensorEntry> entries(header_.num_tensors);
    fin.seekg(static_cast<std::streamoff>(header_.tensor_table_offset), std::ios::beg);
    fin.read(reinterpret_cast<char*>(entries.data()),
             static_cast<std::streamsize>(entries.size() * sizeof(TensorEntry)));
    if (!fin) {
        throw std::runtime_error("WeightLoader: failed to read TensorEntry table");
    }

    // 3. Single contiguous cudaMalloc for the entire data section
    const uint64_t data_bytes = header_.total_file_size - header_.data_section_offset;
    gpu_pool_.resize(static_cast<size_t>(data_bytes));

    const uintptr_t gpu_base_addr = reinterpret_cast<uintptr_t>(gpu_pool_.data());
    if ((gpu_base_addr % kWeightAlignment) != 0) {
        throw std::runtime_error("WeightLoader: cudaMalloc base pointer is not 256B aligned");
    }

    // 4. Stream data section from disk -> 64 MB pinned staging buffer -> GPU
    constexpr size_t kChunkBytes = 64ull * 1024ull * 1024ull;
    PinnedHostBuffer staging(static_cast<size_t>(std::min<uint64_t>(data_bytes, kChunkBytes)));

    fin.seekg(static_cast<std::streamoff>(header_.data_section_offset), std::ios::beg);
    uint64_t copied = 0;
    while (copied < data_bytes) {
        const size_t chunk = static_cast<size_t>(
            std::min<uint64_t>(data_bytes - copied, staging.bytes()));
        fin.read(reinterpret_cast<char*>(staging.data()), static_cast<std::streamsize>(chunk));
        if (!fin) {
            throw std::runtime_error("WeightLoader: unexpected EOF while reading data section");
        }
        CUDA_CHECK(cudaMemcpy(gpu_pool_.data() + copied,
                              staging.data(),
                              chunk,
                              cudaMemcpyHostToDevice));
        copied += chunk;
    }

    // 5. Build name -> TensorView index & verify 256B alignment per tensor
    tensors_.clear();
    name_to_idx_.clear();
    tensors_.reserve(entries.size());
    name_to_idx_.reserve(entries.size());

    for (const auto& e : entries) {
        if ((e.data_offset % kWeightAlignment) != 0 ||
            e.data_offset < header_.data_section_offset ||
            e.data_offset + e.nbytes > header_.total_file_size) {
            throw std::runtime_error(
                std::string("WeightLoader: invalid/unaligned tensor entry: ") + e.name);
        }

        const uint64_t rel_offset = e.data_offset - header_.data_section_offset;
        const uint8_t* dev_ptr = gpu_pool_.data() + rel_offset;
        if ((reinterpret_cast<uintptr_t>(dev_ptr) % kWeightAlignment) != 0) {
            throw std::runtime_error(
                std::string("WeightLoader: GPU pointer not 256B aligned for: ") + e.name);
        }

        TensorView tv;
        tv.name = std::string(e.name, strnlen(e.name, sizeof(e.name)));
        tv.dtype = static_cast<TensorDType>(e.dtype);
        tv.ndim = e.ndim;
        for (int d = 0; d < 4; ++d) {
            tv.shape[d] = e.shape[d];
        }
        tv.orig_rows = e.orig_rows;
        tv.orig_cols = e.orig_cols;
        tv.group_size = e.group_size;
        tv.nbytes = e.nbytes;
        tv.device_ptr = dev_ptr;

        const size_t idx = tensors_.size();
        auto [it, inserted] = name_to_idx_.emplace(tv.name, idx);
        if (!inserted) {
            throw std::runtime_error("WeightLoader: duplicate tensor name: " + tv.name);
        }
        tensors_.push_back(std::move(tv));
    }
}

bool WeightLoader::has(const std::string& name) const noexcept {
    return name_to_idx_.find(name) != name_to_idx_.end();
}

const TensorView& WeightLoader::get(const std::string& name) const {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end()) {
        throw std::out_of_range("WeightLoader: tensor not found: " + name);
    }
    return tensors_[it->second];
}

W4LinearWeights WeightLoader::get_w4_linear(const std::string& prefix) const {
    const TensorView& qw = get(prefix + ".qweight");
    const TensorView& sc = get(prefix + ".scales");

    if (qw.dtype != TensorDType::kUINT32_W4 || sc.dtype != TensorDType::kFP16) {
        throw std::runtime_error("WeightLoader: invalid W4 dtypes for prefix: " + prefix);
    }

    W4LinearWeights w;
    w.qweight = static_cast<const uint32_t*>(qw.device_ptr);
    w.scales = static_cast<const uint16_t*>(sc.device_ptr);
    w.out_features = qw.orig_rows;
    w.in_features = qw.orig_cols;
    w.group_size = qw.group_size;

    const std::string bias_name = prefix + ".bias";
    if (has(bias_name)) {
        w.bias = get_ptr<uint16_t>(bias_name, TensorDType::kFP16);
    }
    return w;
}

}  // namespace vlm