#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>
#include <vector>

namespace compute {
struct Binding {
    uint32_t binding;
    VkDescriptorType type;
    const void* input;
    void* output;
    size_t bytes;
};

struct DeviceInfo {
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    uint32_t queue_family = 0;
    uint32_t timestamp_valid_bits = 0;
};

struct DispatchOptions {
    uint32_t warmup = 0;
    uint32_t iterations = 1;
    bool gpu_timing = true;
};

struct IterationTiming {
    double submit_ms = 0;
    double wait_ms = 0;
    double submit_wait_ms = 0;
    // Absent when disabled or unsupported; a zero timestamp delta remains zero.
    std::optional<double> gpu_ms;
};

struct DispatchStats {
    double validation_ms = 0;
    double shader_read_ms = 0;
    double buffer_setup_ms = 0;
    double upload_ms = 0; // CPU mapped-memory writes, zero initialization and flush.
    double pipeline_ms = 0;
    double descriptors_ms = 0;
    double command_setup_ms = 0;
    double warmup_ms = 0;
    double measured_runs_ms = 0; // Includes query readback and loop overhead.
    double query_read_ms = 0;
    double readback_ms = 0; // CPU invalidate and memcpy, once after the last run.
    double cleanup_ms = 0;
    double total_ms = 0; // Entire call, including warmup, repeats and Vulkan cleanup.
    uint64_t buffer_bytes = 0;
    uint64_t allocation_bytes = 0;
    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
    uint64_t zeroed_bytes = 0;
    uint32_t coherent_buffers = 0;
    std::array<uint32_t, 3> groups{};
    std::array<uint32_t, 3> local_size{16, 16, 1};
    std::vector<IterationTiming> samples;
};

class Runtime {
public:
    explicit Runtime(bool validation = false);
    ~Runtime();

    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    const std::string& device_name() const;
    const DeviceInfo& device_info() const;

    DispatchStats dispatch(const std::vector<uint32_t>& spirv_code,
                           const std::vector<Binding>& bindings,
                           std::array<uint32_t, 3> groups,
                           const char* entry = "computeMain",
                           DispatchOptions options = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace compute
