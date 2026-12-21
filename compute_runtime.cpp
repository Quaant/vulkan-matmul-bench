#include "compute_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>

namespace compute {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void check(VkResult result, const char* operation) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": VkResult " + std::to_string(result));
    }
}

VKAPI_ATTR VkBool32 VKAPI_CALL debug_message(VkDebugUtilsMessageSeverityFlagBitsEXT,
                                             VkDebugUtilsMessageTypeFlagsEXT,
                                             const VkDebugUtilsMessengerCallbackDataEXT* data,
                                             void*) {
    std::cerr << "Vulkan validation: " << data->pMessage << '\n';
    return VK_FALSE;
}

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr; // cpu адрес
    bool coherent = false;  // ?
};

struct Dispatch {
    VkDevice device;
    std::vector<Buffer> buffers;
    VkShaderModule shader = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool descriptors = VK_NULL_HANDLE;
    VkCommandPool commands = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool queries = VK_NULL_HANDLE;
    bool submitted = false;

    ~Dispatch() {
        if (submitted) {
            vkDeviceWaitIdle(device);
        }
        if (fence) {
            vkDestroyFence(device, fence, nullptr);
        }
        if (commands) {
            vkDestroyCommandPool(device, commands, nullptr);
        }
        if (queries) {
            vkDestroyQueryPool(device, queries, nullptr);
        }
        if (pipeline) {
            vkDestroyPipeline(device, pipeline, nullptr);
        }
        if (layout) {
            vkDestroyPipelineLayout(device, layout, nullptr);
        }
        if (descriptors) {
            vkDestroyDescriptorPool(device, descriptors, nullptr);
        }
        if (set_layout) {
            vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
        }
        if (shader) {
            vkDestroyShaderModule(device, shader, nullptr);
        }
        for (auto& b : buffers) {
            if (b.mapped) {
                vkUnmapMemory(device, b.memory);
            }
            if (b.buffer) {
                vkDestroyBuffer(device, b.buffer, nullptr);
            }
            if (b.memory) {
                vkFreeMemory(device, b.memory, nullptr);
            }
        }
    }
};
} // namespace

struct Runtime::Impl {
    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t family = 0;
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceMemoryProperties memory{};
    std::string name;
    DeviceInfo info;

    ~Impl() {
        if (device) {
            vkDeviceWaitIdle(device);
            vkDestroyDevice(device, nullptr);
        }
        if (messenger) {
            auto destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
            if (destroy) {
                destroy(instance, messenger, nullptr);
            }
        }
        if (instance) {
            vkDestroyInstance(instance, nullptr);
        }
    }
};

Runtime::Runtime(bool validation) : impl_(std::make_unique<Impl>()) {
    auto& r = *impl_;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "Vulkan compute runtime";
    app.apiVersion = VK_API_VERSION_1_2; // Existing shader uses SPIR-V 1.5.

    const char* layer = "VK_LAYER_KHRONOS_validation";
    const char* extension = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
    VkDebugUtilsMessengerCreateInfoEXT debug{
        VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    debug.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    debug.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                        VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                        VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    debug.pfnUserCallback = debug_message;

    VkInstanceCreateInfo instance{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instance.pApplicationInfo = &app;
    if (validation) {
        instance.enabledLayerCount = 1;
        instance.ppEnabledLayerNames = &layer;
        instance.enabledExtensionCount = 1;
        instance.ppEnabledExtensionNames = &extension;
        instance.pNext = &debug;
    }
    check(vkCreateInstance(&instance, nullptr, &r.instance), "vkCreateInstance");
    if (validation) {
        auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(r.instance, "vkCreateDebugUtilsMessengerEXT"));
        if (!create) {
            throw std::runtime_error("VK_EXT_debug_utils is unavailable");
        }
        check(create(r.instance, &debug, nullptr, &r.messenger), "vkCreateDebugUtilsMessengerEXT");
    }

    uint32_t count = 0;
    check(vkEnumeratePhysicalDevices(r.instance, &count, nullptr), "enumerate devices");
    std::vector<VkPhysicalDevice> devices(count);
    check(vkEnumeratePhysicalDevices(r.instance, &count, devices.data()), "enumerate devices");

    int best = -1;
    for (auto physical : devices) {
        VkPhysicalDeviceProperties properties;
        vkGetPhysicalDeviceProperties(physical, &properties);
        if (properties.apiVersion < VK_API_VERSION_1_2) {
            continue;
        }

        uint32_t queues = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &queues, nullptr);
        std::vector<VkQueueFamilyProperties> families(queues);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &queues, families.data());

        for (uint32_t i = 0; i < queues; ++i) {
            if (!families[i].queueCount || !(families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                continue;
            }

            int score = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU     ? 100
                        : properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 50
                                                                                          : 0;
            if (!(families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
                score += 1;
            }
            if (score > best) {
                best = score;
                r.physical = physical;
                r.family = i;
                r.properties = properties;
                r.info.timestamp_valid_bits = families[i].timestampValidBits;
            }
        }
    }

    if (!r.physical) {
        throw std::runtime_error("No Vulkan 1.2 compute device found");
    }

    r.info.queue_family = r.family;
    VkPhysicalDeviceProperties2 properties2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    properties2.pNext = &r.info.driver;
    vkGetPhysicalDeviceProperties2(r.physical, &properties2);
    r.info.properties = properties2.properties;
    r.name = r.properties.deviceName;
    vkGetPhysicalDeviceMemoryProperties(r.physical, &r.memory);

    float priority = 1.0f;

    VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue.queueFamilyIndex = r.family;
    queue.queueCount = 1;
    queue.pQueuePriorities = &priority;

    VkDeviceCreateInfo device{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    device.queueCreateInfoCount = 1;
    device.pQueueCreateInfos = &queue;
    check(vkCreateDevice(r.physical, &device, nullptr, &r.device), "vkCreateDevice");
    vkGetDeviceQueue(r.device, r.family, 0, &r.queue);
}

Runtime::~Runtime() = default;

const std::string& Runtime::device_name() const {
    return impl_->name;
}

const DeviceInfo& Runtime::device_info() const {
    return impl_->info;
}

DispatchStats Runtime::dispatch(const std::filesystem::path& spirv,
                                const std::vector<Binding>& bindings,
                                std::array<uint32_t, 3> groups,
                                const char* entry,
                                DispatchOptions options) {
    const auto total_start = Clock::now();
    DispatchStats stats;
    stats.groups = groups;
    if (!options.iterations || uint64_t(options.warmup) + options.iterations > 100000) {
        throw std::invalid_argument("Require iterations > 0 and warmup + iterations <= 100000");
    }
    stats.samples.reserve(options.iterations);
    auto& r = *impl_;
    if (!entry || !*entry || bindings.empty()) {
        throw std::invalid_argument("Entry and bindings are required");
    }
    if (bindings.size() > r.properties.limits.maxMemoryAllocationCount) {
        throw std::invalid_argument("Too many buffer allocations");
    }

    for (size_t i = 0; i < 3; ++i) {
        if (!groups[i] || groups[i] > r.properties.limits.maxComputeWorkGroupCount[i]) {
            throw std::invalid_argument("Dispatch group count exceeds device limits");
        }
    }

    std::set<uint32_t> indices;
    uint32_t uniforms = 0;
    uint32_t storage = 0;
    for (const auto& b : bindings) {
        if (!indices.insert(b.binding).second) {
            throw std::invalid_argument("Duplicate binding");
        }
        if (b.type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
            b.type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
            throw std::invalid_argument("Only uniform and storage buffers are supported");
        }
        const auto limit = b.type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                               ? r.properties.limits.maxUniformBufferRange
                               : r.properties.limits.maxStorageBufferRange;
        if (!b.bytes || b.bytes > limit) {
            throw std::invalid_argument("Buffer size exceeds device limits");
        }
        if (b.type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) {
            ++uniforms;
        } else {
            ++storage;
        }
    }

    const auto& limits = r.properties.limits;
    if (uniforms > std::min(limits.maxPerStageDescriptorUniformBuffers,
                            limits.maxDescriptorSetUniformBuffers) ||
        storage > std::min(limits.maxPerStageDescriptorStorageBuffers,
                           limits.maxDescriptorSetStorageBuffers) ||
        bindings.size() > limits.maxPerStageResources) {
        throw std::invalid_argument("Descriptor count exceeds device limits");
    }

    stats.validation_ms = elapsed_ms(total_start);
    const auto shader_start = Clock::now();
    std::ifstream file(spirv, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("Cannot open shader: " + spirv.string());
    }

    const auto length = file.tellg();
    if (length < 20 || length % 4) {
        throw std::runtime_error("Invalid SPIR-V size");
    }

    std::vector<uint32_t> code(static_cast<size_t>(length) / 4);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(code.data()), length) || code[0] != 0x07230203) {
        throw std::runtime_error("Invalid SPIR-V file");
    }

    stats.shader_read_ms = elapsed_ms(shader_start);
    Clock::time_point cleanup_start;
    {
        Dispatch d{r.device};
        d.buffers.resize(bindings.size());
        std::vector<VkDescriptorSetLayoutBinding> layout_bindings;

        for (size_t i = 0; i < bindings.size(); ++i) {
            const auto& b = bindings[i];

            auto& buffer = d.buffers[i];

            const auto buffer_start = Clock::now();
            VkBufferCreateInfo create{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            create.size = b.bytes;
            create.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            create.usage = b.type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                               ? VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
                               : VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            check(vkCreateBuffer(r.device, &create, nullptr, &buffer.buffer), "vkCreateBuffer");

            VkMemoryRequirements requirements;
            vkGetBufferMemoryRequirements(r.device, buffer.buffer, &requirements);

            uint32_t selected = UINT32_MAX;
            for (uint32_t m = 0; m < r.memory.memoryTypeCount; ++m) {
                const auto flags = r.memory.memoryTypes[m].propertyFlags;
                if ((requirements.memoryTypeBits & (1u << m)) &&
                    (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
                    selected = m;
                    if (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) {
                        break;
                    }
                }
            }

            if (selected == UINT32_MAX) {
                throw std::runtime_error("No host-visible memory for buffer");
            }

            buffer.coherent =
                r.memory.memoryTypes[selected].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

            VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            allocate.allocationSize = requirements.size;
            stats.buffer_bytes += b.bytes;
            stats.allocation_bytes += requirements.size;
            stats.coherent_buffers += buffer.coherent ? 1 : 0;
            allocate.memoryTypeIndex = selected;
            check(vkAllocateMemory(r.device, &allocate, nullptr, &buffer.memory),
                  "vkAllocateMemory");

            check(vkBindBufferMemory(r.device, buffer.buffer, buffer.memory, 0),
                  "vkBindBufferMemory");
            check(vkMapMemory(r.device, buffer.memory, 0, VK_WHOLE_SIZE, 0, &buffer.mapped),
                  "vkMapMemory");

            stats.buffer_setup_ms += elapsed_ms(buffer_start);
            const auto upload_start = Clock::now();
            if (b.input) {
                stats.input_bytes += b.bytes;
                std::memcpy(buffer.mapped, b.input, b.bytes);
            } else {
                stats.zeroed_bytes += b.bytes;
                std::memset(buffer.mapped, 0, b.bytes);
            }

            if (!buffer.coherent) {
                VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
                range.memory = buffer.memory;
                range.size = VK_WHOLE_SIZE;
                check(vkFlushMappedMemoryRanges(r.device, 1, &range), "vkFlushMappedMemoryRanges");
            }

            stats.upload_ms += elapsed_ms(upload_start);
            layout_bindings.push_back({b.binding, b.type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        }

        const auto pipeline_start = Clock::now();
        VkShaderModuleCreateInfo shader{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        shader.codeSize = code.size() * 4;
        shader.pCode = code.data();
        check(vkCreateShaderModule(r.device, &shader, nullptr, &d.shader), "vkCreateShaderModule");

        VkDescriptorSetLayoutCreateInfo set_layout{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        set_layout.bindingCount = static_cast<uint32_t>(layout_bindings.size());
        set_layout.pBindings = layout_bindings.data();
        check(vkCreateDescriptorSetLayout(r.device, &set_layout, nullptr, &d.set_layout),
              "vkCreateDescriptorSetLayout");

        VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout.setLayoutCount = 1;
        layout.pSetLayouts = &d.set_layout;
        check(vkCreatePipelineLayout(r.device, &layout, nullptr, &d.layout),
              "vkCreatePipelineLayout");

        VkComputePipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipeline.layout = d.layout;
        pipeline.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeline.stage.module = d.shader;
        pipeline.stage.pName = entry;
        check(
            vkCreateComputePipelines(r.device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &d.pipeline),
            "vkCreateComputePipelines");

        stats.pipeline_ms = elapsed_ms(pipeline_start);
        const auto descriptors_start = Clock::now();
        std::vector<VkDescriptorPoolSize> sizes;
        if (uniforms) {
            sizes.push_back({VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, uniforms});
        }
        if (storage) {
            sizes.push_back({VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, storage});
        }

        VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool.maxSets = 1;
        pool.poolSizeCount = static_cast<uint32_t>(sizes.size());
        pool.pPoolSizes = sizes.data();
        check(vkCreateDescriptorPool(r.device, &pool, nullptr, &d.descriptors),
              "vkCreateDescriptorPool");

        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = d.descriptors;
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &d.set_layout;

        VkDescriptorSet set;
        check(vkAllocateDescriptorSets(r.device, &allocate, &set), "vkAllocateDescriptorSets");

        for (size_t i = 0; i < bindings.size(); ++i) {
            VkDescriptorBufferInfo info{d.buffers[i].buffer, 0, bindings[i].bytes};

            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.dstSet = set;
            write.dstBinding = bindings[i].binding;
            write.descriptorCount = 1;
            write.descriptorType = bindings[i].type;
            write.pBufferInfo = &info;
            vkUpdateDescriptorSets(r.device, 1, &write, 0, nullptr);
        }

        stats.descriptors_ms = elapsed_ms(descriptors_start);
        const auto command_start = Clock::now();
        const bool timestamps = options.gpu_timing && r.info.timestamp_valid_bits != 0 &&
                                r.properties.limits.timestampPeriod > 0;
        if (timestamps) {
            VkQueryPoolCreateInfo queries{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            queries.queryType = VK_QUERY_TYPE_TIMESTAMP;
            queries.queryCount = 2;
            check(vkCreateQueryPool(r.device, &queries, nullptr, &d.queries), "vkCreateQueryPool");
        }
        VkCommandPoolCreateInfo commands{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        commands.queueFamilyIndex = r.family;
        commands.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        check(vkCreateCommandPool(r.device, &commands, nullptr, &d.commands),
              "vkCreateCommandPool");

        VkCommandBufferAllocateInfo command_allocate{
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        command_allocate.commandPool = d.commands;
        command_allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        command_allocate.commandBufferCount = 1;

        VkCommandBuffer command;
        check(vkAllocateCommandBuffers(r.device, &command_allocate, &command),
              "vkAllocateCommandBuffers");

        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = 0;
        check(vkBeginCommandBuffer(command, &begin), "vkBeginCommandBuffer");

        VkMemoryBarrier inputs{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        inputs.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        inputs.dstAccessMask =
            VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(command,
                             VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,
                             1,
                             &inputs,
                             0,
                             nullptr,
                             0,
                             nullptr);
        if (timestamps) {
            vkCmdResetQueryPool(command, d.queries, 0, 2);
        }
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.pipeline);
        vkCmdBindDescriptorSets(
            command, VK_PIPELINE_BIND_POINT_COMPUTE, d.layout, 0, 1, &set, 0, nullptr);
        if (timestamps) {
            vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, d.queries, 0);
        }
        vkCmdDispatch(command, groups[0], groups[1], groups[2]);
        if (timestamps) {
            vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, d.queries, 1);
        }

        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(command,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0,
                             1,
                             &barrier,
                             0,
                             nullptr,
                             0,
                             nullptr);

        check(vkEndCommandBuffer(command), "vkEndCommandBuffer");

        VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(r.device, &fence, nullptr, &d.fence), "vkCreateFence");

        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command;

        stats.command_setup_ms = elapsed_ms(command_start);
        auto run_once = [&]() {
            check(vkResetFences(r.device, 1, &d.fence), "vkResetFences");
            IterationTiming timing;
            const auto submit_start = Clock::now();
            check(vkQueueSubmit(r.queue, 1, &submit, d.fence), "vkQueueSubmit");
            d.submitted = true;
            const auto wait_start = Clock::now();
            timing.submit_ms =
                std::chrono::duration<double, std::milli>(wait_start - submit_start).count();
            check(vkWaitForFences(r.device, 1, &d.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
            const auto complete = Clock::now();
            d.submitted = false;
            timing.wait_ms =
                std::chrono::duration<double, std::milli>(complete - wait_start).count();
            timing.submit_wait_ms =
                std::chrono::duration<double, std::milli>(complete - submit_start).count();
            if (timestamps) {
                const auto query_start = Clock::now();
                uint64_t ticks[2]{};
                check(vkGetQueryPoolResults(r.device,
                                            d.queries,
                                            0,
                                            2,
                                            sizeof(ticks),
                                            ticks,
                                            sizeof(uint64_t),
                                            VK_QUERY_RESULT_64_BIT),
                      "vkGetQueryPoolResults");
                const uint32_t bits = r.info.timestamp_valid_bits;
                const uint64_t mask = bits == 64 ? UINT64_MAX : (uint64_t(1) << bits) - 1;
                const uint64_t delta = (ticks[1] - ticks[0]) & mask;
                timing.gpu_ms = double(delta) * r.properties.limits.timestampPeriod / 1e6;
                stats.query_read_ms += elapsed_ms(query_start);
            }
            return timing;
        };

        const auto warmup_start = Clock::now();
        for (uint32_t i = 0; i < options.warmup; ++i) {
            run_once();
        }
        stats.warmup_ms = elapsed_ms(warmup_start);

        const auto measured_start = Clock::now();
        for (uint32_t i = 0; i < options.iterations; ++i) {
            stats.samples.push_back(run_once());
        }
        stats.measured_runs_ms = elapsed_ms(measured_start);

        const auto readback_start = Clock::now();
        for (size_t i = 0; i < bindings.size(); ++i) {
            if (!bindings[i].output) {
                continue;
            }

            auto& buffer = d.buffers[i];

            if (!buffer.coherent) {
                VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
                range.memory = buffer.memory;
                range.size = VK_WHOLE_SIZE;
                check(vkInvalidateMappedMemoryRanges(r.device, 1, &range),
                      "vkInvalidateMappedMemoryRanges");
            }
            stats.output_bytes += bindings[i].bytes;
            std::memcpy(bindings[i].output, buffer.mapped, bindings[i].bytes);
        }
        stats.readback_ms = elapsed_ms(readback_start);
        cleanup_start = Clock::now();
    } // Release Vulkan resources before finishing the total wall-clock measurement.
    stats.cleanup_ms = elapsed_ms(cleanup_start);
    stats.total_ms = elapsed_ms(total_start);
    return stats;
}
} // namespace compute
