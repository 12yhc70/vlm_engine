#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace vlm {

inline constexpr char kWeightFileMagic[8] = {'V', 'L', 'M', 'W', '4', 'A', '1', '6'};
inline constexpr uint32_t kWeightFormatVersion = 1;
inline constexpr uint32_t kWeightAlignment = 256;
inline constexpr uint32_t kDefaultGroupSize = 128;

constexpr uint64_t align_up(uint64_t value, uint64_t alignment = kWeightAlignment) noexcept {
    return (value + alignment - 1) & ~(alignment - 1);
}

enum class TensorDType : uint32_t {
    kFP16 = 0,       // IEEE 754 float16 (2 bytes/elem)
    kFP32 = 1,       // IEEE 754 float32 (4 bytes/elem)
    kBF16 = 2,       // bfloat16 (2 bytes/elem)
    kUINT32_W4 = 3,  // 8 packed 4-bit weights per uint32_t (4 bytes/elem, little-endian nibbles)
};

enum class QuantScheme : uint32_t {
    // Symmetric group-wise INT4 stored with +8 unsigned offset:
    //   q_u4 in [0, 15],  w_hat = (float(q_u4) - 8.0f) * scale_fp16
    // Packed along K (in_features): 8 consecutive K values in one uint32_t:
    //   word = sum_{i=0..7} ((q_u4[n, 8*j + i] & 0xFu) << (4 * i))
    kSymmetricInt4Offset8 = 0,
};

constexpr size_t dtype_element_size(TensorDType dtype) noexcept {
    switch (dtype) {
        case TensorDType::kFP16:
        case TensorDType::kBF16:
            return 2;
        case TensorDType::kFP32:
        case TensorDType::kUINT32_W4:
            return 4;
        default:
            return 0;
    }
}

// -----------------------------------------------------------------------------
// Binary File Layout (256-byte aligned for single-buffer GPU upload & uint4/float4 loads)
//
//   [0 .. 255]                                : WeightFileHeader (256 bytes)
//   [tensor_table_offset .. +N*128)           : TensorEntry[num_tensors] (128 bytes each)
//   [data_section_offset .. total_file_size)  : Raw tensor payloads, each starting at a
//                                               256-byte aligned offset (data_offset % 256 == 0).
// -----------------------------------------------------------------------------

struct WeightFileHeader {
    char magic[8];               // "VLMW4A16"
    uint32_t version;            // kWeightFormatVersion (1)
    uint32_t header_size;        // 256
    uint32_t alignment;          // 256
    uint32_t num_tensors;        // Total TensorEntry count
    uint64_t tensor_table_offset;// Offset of TensorEntry[0] (= 256)
    uint64_t data_section_offset;// 256-byte aligned offset of first tensor payload
    uint64_t total_file_size;    // Exact file size in bytes (256-byte aligned)

    // Qwen2.5-VL LLM Architecture Hyperparameters
    uint32_t vocab_size;             // 151936
    uint32_t hidden_size;            // 2048
    uint32_t intermediate_size;      // 11008
    uint32_t num_hidden_layers;      // 36
    uint32_t num_attention_heads;    // 16
    uint32_t num_key_value_heads;    // 2
    uint32_t head_dim;               // 128
    uint32_t group_size;             // 128
    uint32_t quant_scheme;           // QuantScheme::kSymmetricInt4Offset8 (0)
    uint32_t tie_word_embeddings;    // 1 (lm_head shares embed_tokens)
    float rms_norm_eps;              // 1e-6f
    float rope_theta;                // 1000000.0f
    uint32_t mrope_section[3];       // {16, 24, 24}
    uint32_t bos_token_id;           // 151643
    uint32_t eos_token_id;           // 151645
    uint32_t vision_start_token_id;  // 151652
    uint32_t vision_end_token_id;    // 151653
    uint32_t image_token_id;         // 151655
    uint32_t video_token_id;         // 151656

    uint8_t reserved[124];           // Zero-filled padding to 256 bytes
};

static_assert(sizeof(WeightFileHeader) == 256, "WeightFileHeader must be exactly 256 bytes");

struct TensorEntry {
    char name[64];         // Null-terminated ASCII tensor name
    uint32_t dtype;        // TensorDType
    uint32_t ndim;         // 1..4
    uint32_t shape[4];     // Physical stored shape (for kUINT32_W4: [out_features, in_features / 8])
    uint32_t orig_rows;    // Logical out_features (for W4 tensors; 0 otherwise)
    uint32_t orig_cols;    // Logical in_features  (for W4 tensors; 0 otherwise)
    uint32_t group_size;   // 128 for W4 tensors; 0 otherwise
    uint32_t reserved0;    // Alignment padding
    uint64_t data_offset;  // Absolute file offset (guaranteed multiple of 256)
    uint64_t nbytes;       // Exact payload byte size (unpadded)
    uint64_t reserved1;    // Reserved for future checksum/flags
};

static_assert(sizeof(TensorEntry) == 128, "TensorEntry must be exactly 128 bytes");

inline bool validate_weight_header(const WeightFileHeader& hdr) noexcept {
    if (std::memcmp(hdr.magic, kWeightFileMagic, sizeof(kWeightFileMagic)) != 0) {
        return false;
    }
    if (hdr.version != kWeightFormatVersion || hdr.header_size != sizeof(WeightFileHeader)) {
        return false;
    }
    if (hdr.alignment != kWeightAlignment) {
        return false;
    }
    if ((hdr.data_section_offset % kWeightAlignment) != 0) {
        return false;
    }
    return true;
}

}  // namespace vlm
