#pragma once

#include "vlm/core/cuda_utils.hpp"
#include "vlm/core/weight_format.hpp"

#include <cstdint> //提供固定宽度的整数数据类型
#include <string>//提供字符串类
#include <unordered_map>//提供哈希表键值对容器
#include <vector>//提供动态数组容器

namespace vlm{ //命名空间

struct TensorView{//TensorView结构体
    std :: string name;//张量名称
    TensorDType dtype = TensorDType ::kFP16; //张量数据类型，默认为kFP16
    uint32_t ndim = 0;
    uint32_t shape[4] = {0, 0, 0, 0}; //张量形状，最多支持4维
    uint32_t orig_rows = 0; //原始行数
    uint32_t orig_cols = 0; //原始列数
    uint32_t group_size = 0; //分组大小
    uint64_t nbytes = 0; //张量数据字节数
    const void*device_ptr = nullptr; //指向设备内存的指针
};

struct W4LinearWeights{
    const uint32_t* qweight = nullptr; //指向量化权重的指针 [out_features, in_features / 8]
    const uint16_t* scales = nullptr; //指向缩放因子的指针 [out_features,in_features / grounp_size](FP16)
    const uint16_t* bias = nullptr; //指向偏置的指针 [out_features] (FP16,nullptr if no bias)
    uint32_t out_features = 0; //输出特征数
    uint32_t in_features = 0; //输入特征数
    uint32_t group_size = 0; //分组大小
};


class WeightLoader{
public:
    WeightLoader() = default; //默认构造函数
    explicit WeightLoader(const std::string& weight_file_path);//构造函数，接受权重文件路径作为参数 explict关键字用于防止隐式类型转换

    WeightLoader(const WeightLoader&) = delete;//禁止拷贝构造函数
    WeightLoader& operator=(const WeightLoader&) = delete;//禁止拷贝赋值运算符
    WeightLoader(WeightLoader&&) noexcept= default;//默认移动构造函数
    WeightLoader& operator=(WeightLoader&&) noexcept= default;//默认移动赋值运算符

    void load(const std::string& bin_path);//加载权重文件

    const WeightFileHeader& header() const noexcept { return header_; }
    size_t num_tensors() const noexcept { return tensors_.size(); }
    size_t gpu_bytes() const noexcept { return gpu_pool_.bytes(); }
    bool has(const std::string& name) const noexcept;

    const TensorView& get(const std::string& name) const;
    const std::vector<TensorView>& all_tensors() const noexcept { return tensors_; }

    template <typename T>
    const T* get_ptr(const std::string& name, TensorDType expected_dtype) const {
        const TensorView& tv = get(name);
        if (tv.dtype != expected_dtype) {
            throw std::runtime_error("WeightLoader: dtype mismatch for tensor '" + name + "'");
        }
        return static_cast<const T*>(tv.device_ptr);
    }
    // Fetch <prefix>.qweight, <prefix>.scales, and optional <prefix>.bias
    W4LinearWeights get_w4_linear(const std::string& prefix) const;
private:
    WeightFileHeader header_{};
    DeviceBuffer<uint8_t> gpu_pool_;
    std::vector<TensorView> tensors_;
    std::unordered_map<std::string, size_t> name_to_idx_;
};
}