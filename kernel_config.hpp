#pragma once

#include <array>
#include <stdexcept>
#include <string>
#include <vulkan/vulkan.h>

namespace experiment {
struct KernelConfig {
    const char* shader;
    std::array<uint32_t, 3> local;
    uint32_t rows, cols, shared_bytes;
    bool rows_on_x = false;

    std::array<uint32_t, 3> groups(uint32_t m, uint32_t n) const {
        const auto ceil_div = [](uint32_t x, uint32_t y) { return x / y + (x % y != 0); };
        if (rows_on_x) return {ceil_div(m, rows), ceil_div(n, cols), 1};
        return {ceil_div(n, cols), ceil_div(m, rows), 1};
    }
    void validate(const VkPhysicalDeviceLimits& limits) const {
        uint64_t count = 1;
        for (size_t i = 0; i < local.size(); ++i) {
            if (local[i] > limits.maxComputeWorkGroupSize[i])
                throw std::invalid_argument("Kernel local size exceeds device limits");
            count *= local[i];
        }
        if (count > limits.maxComputeWorkGroupInvocations || shared_bytes > limits.maxComputeSharedMemorySize)
            throw std::invalid_argument("Kernel workgroup resources exceed device limits");
    }
};

inline KernelConfig kernel_config(const std::string& name, uint32_t m, uint32_t n, uint32_t k) {
    if (name == "naive") return {"matmul", {16,16,1}, 16,16,0,true};
    if (name == "contiguous") return {"matmul_contiguous", {16,16,1}, 16,16,0};
    if (name == "tiled") return {"matmul_tiled", {16,16,1}, 16,16,2176};
    if (name == "tiled_register") return {"matmul_tiled_register", {8,8,1}, 16,16,2176};
    if (name == "tiled_fast") {
        // The unchecked shader is selected only when every block is complete.
        const bool full = m % 16 == 0 && n % 16 == 0 && k % 16 == 0;
        return {full ? "matmul_tiled_full" : "matmul_tiled_register", {8,8,1}, 16,16,2176};
    }
    if (name == "gemv") {
        if (m == 1) return {"gemv", {64,1,1}, 1,64,0};
        if (n == 1) return {"gemv_column", {64,1,1}, 1,1,256};
        throw std::invalid_argument("gemv requires M=1 or N=1; use a GEMM kernel otherwise");
    }
    if (name == "narrow") return {"matmul_narrow", {64,1,1}, 4,64,0};
    throw std::invalid_argument("Kernel must be naive, contiguous, tiled, tiled_register, tiled_fast, narrow or gemv");
}
} // namespace experiment
