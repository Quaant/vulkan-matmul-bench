#include "compute_runtime.hpp"
#include "experiment.hpp"
#include "kernel_config.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

uint32_t number(const char* value, bool allow_zero = false) {
    const std::string text(value);
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("Expected an unsigned integer: " + text);
    }

    const auto n = std::stoull(text);
    if ((!allow_zero && !n) || n > UINT32_MAX) {
        throw std::invalid_argument("Integer out of range: " + text);
    }
    return static_cast<uint32_t>(n);
}

size_t elements(uint32_t a, uint32_t b) {
    const auto n = uint64_t(a) * b;
    if (n > UINT32_MAX || n > std::numeric_limits<size_t>::max() / sizeof(float)) {
        throw std::invalid_argument("Matrix size exceeds addressable range");
    }
    return static_cast<size_t>(n);
}

struct Summary {
    double minimum;
    double median;
    double mean;
    double maximum;
    double p95;
    double stddev;
};

Summary summarize(std::vector<double> values) {
    if (values.empty()) {
        throw std::invalid_argument("No timing samples");
    }
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    const double mean = std::accumulate(values.begin(), values.end(), 0.0) / n;
    double variance = 0;
    for (double value : values) {
        variance += (value - mean) * (value - mean);
    }
    return {values.front(),
            (values[(n - 1) / 2] + values[n / 2]) / 2,
            mean,
            values.back(),
            values[static_cast<size_t>(std::ceil(0.95 * n)) - 1],
            std::sqrt(variance / n)};
}

const char* device_type(VkPhysicalDeviceType type) {
    switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
        return "discrete GPU";
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
        return "integrated GPU";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
        return "virtual GPU";
    case VK_PHYSICAL_DEVICE_TYPE_CPU:
        return "CPU / software Vulkan";
    default:
        return "other";
    }
}

void print_device(const compute::Runtime& runtime, double initialization_ms, bool validation) {
    const auto& info = runtime.device_info();
    const auto& p = info.properties;
    const auto& limits = p.limits;
    std::cout << "Device: " << runtime.device_name() << " (" << device_type(p.deviceType) << ")\n"
              << "  Vulkan API: " << VK_VERSION_MAJOR(p.apiVersion) << '.'
              << VK_VERSION_MINOR(p.apiVersion) << '.' << VK_VERSION_PATCH(p.apiVersion) << '\n'
              << "  Driver: " << info.driver.driverName << " / " << info.driver.driverInfo << '\n'
              << "  Driver version (raw): 0x" << std::hex << p.driverVersion
              << ", vendor/device: 0x" << p.vendorID << "/0x" << p.deviceID << std::dec << '\n'
              << "  Compute queue family: " << info.queue_family << '\n'
              << "  Max workgroup size: " << limits.maxComputeWorkGroupSize[0] << " x "
              << limits.maxComputeWorkGroupSize[1] << " x " << limits.maxComputeWorkGroupSize[2]
              << ", max invocations: " << limits.maxComputeWorkGroupInvocations << '\n'
              << "  Max shared memory/workgroup: " << limits.maxComputeSharedMemorySize
              << " bytes\n"
              << "  Max storage buffer range: " << limits.maxStorageBufferRange << " bytes\n"
              << "  Timestamp valid bits: " << info.timestamp_valid_bits
              << ", period: " << limits.timestampPeriod << " ns/tick\n"
              << "  Validation: " << (validation ? "on" : "off") << '\n'
              << "  Runtime initialization: " << initialization_ms << " ms\n";
}

void print_stage(const char* name, double ms) {
    std::cout << "  " << std::left << std::setw(31) << name << std::right << std::setw(12) << ms
              << " ms\n";
}

void print_summary(const char* name, const std::vector<double>& values) {
    const auto s = summarize(values);
    std::cout << "  " << std::left << std::setw(18) << name << std::right << std::setw(12)
              << s.minimum << std::setw(12) << s.median << std::setw(12) << s.mean << std::setw(12)
              << s.maximum << std::setw(12) << s.p95 << std::setw(12) << s.stddev << '\n';
}

void print_stats(const compute::DispatchStats& stats,
                 compute::DispatchOptions options,
                 uint32_t m,
                 uint32_t n,
                 uint32_t k,
                 double prepare_ms,
                 double reference_ms,
                 double case_ms,
                 bool print_samples) {
    const auto& g = stats.groups;
    const uint64_t workgroups = uint64_t(g[0]) * g[1] * g[2];
    const double flop = 2.0 * m * n * k; // Conventional GEMM operation count (FMA = 2 FLOP).
    std::cout << "  Shape M/N/K: " << m << " / " << n << " / " << k << " (FP32)\n"
              << "  Groups: " << g[0] << " x " << g[1] << " x " << g[2]
              << ", local size: " << stats.local_size[0] << " x " << stats.local_size[1]
              << " x " << stats.local_size[2] << '\n'
              << "  Workgroups: " << workgroups << ", launched invocations: " << workgroups * stats.local_size[0] * stats.local_size[1] * stats.local_size[2]
              << ", useful outputs: " << uint64_t(m) * n << '\n'
              << "  Work per run: " << flop / 1e6 << " MFLOP (2*M*N*K)\n"
              << "  Buffer payload/allocation: " << stats.buffer_bytes << " / "
              << stats.allocation_bytes << " bytes\n"
              << "  Input/zero-filled/output: " << stats.input_bytes << " / " << stats.zeroed_bytes
              << " / " << stats.output_bytes << " bytes\n"
              << "  Host-visible buffers: 4, coherent: " << stats.coherent_buffers << '\n'
              << "  Warmup: " << options.warmup << ", measured iterations: " << stats.samples.size()
              << " (same pipeline and buffers)\n"
              << "Host stages (steady_clock, one-time unless marked):\n";
    print_stage("CPU input preparation", prepare_ms);
    print_stage("Argument validation", stats.validation_ms);
    print_stage("SPIR-V file read", stats.shader_read_ms);
    print_stage("Buffer allocation + mapping", stats.buffer_setup_ms);
    print_stage("Mapped writes + zero + flush", stats.upload_ms);
    print_stage("Shader + layouts + pipeline", stats.pipeline_ms);
    print_stage("Descriptor setup", stats.descriptors_ms);
    print_stage("Commands + queries + fence", stats.command_setup_ms);
    print_stage("Warmup loop (total)", stats.warmup_ms);
    print_stage("Measured loop (total)", stats.measured_runs_ms);
    print_stage("Query reads (all runs)*", stats.query_read_ms);
    print_stage("Mapped readback + invalidate", stats.readback_ms);
    print_stage("Vulkan cleanup", stats.cleanup_ms);
    print_stage("Dispatch call total", stats.total_ms);
    print_stage("CPU reference + comparison", reference_ms);
    print_stage("Case total (before printing)", case_ms);
    std::cout << "  * Query reads are already included in the warmup/measured loops.\n"
              << "  Mapped writes/readback are CPU memory operations, not PCIe transfer timings.\n"
              << "Per measured run (ms; warmup excluded):\n"
              << "  " << std::left << std::setw(18) << "Metric" << std::right << std::setw(12)
              << "min" << std::setw(12) << "median" << std::setw(12) << "mean" << std::setw(12)
              << "max" << std::setw(12) << "p95" << std::setw(12) << "stddev" << '\n';
    std::vector<double> gpu, submit, wait, host;
    for (const auto& sample : stats.samples) {
        if (sample.gpu_ms) {
            gpu.push_back(*sample.gpu_ms);
        }
        submit.push_back(sample.submit_ms);
        wait.push_back(sample.wait_ms);
        host.push_back(sample.submit_wait_ms);
    }
    if (!gpu.empty()) {
        print_summary("GPU dispatch", gpu);
        const auto median_ms = summarize(gpu).median;
        if (median_ms > 0) {
            std::cout << "  GPU throughput (median): " << flop / (median_ms * 1e6) << " GFLOP/s\n";
        } else {
            std::cout << "  GPU throughput: n/a (zero timestamp delta)\n";
        }
    } else {
        std::cout << "  GPU dispatch: n/a ("
                  << (options.gpu_timing ? "queue timestamps unsupported" : "disabled") << ")\n";
    }
    print_summary("CPU queue submit", submit);
    print_summary("CPU fence wait", wait);
    print_summary("CPU submit + wait", host);
    if (print_samples) {
        std::cout << "Raw measured samples (ms):\n";
        for (size_t i = 0; i < stats.samples.size(); ++i) {
            const auto& sample = stats.samples[i];
            std::cout << "  [" << i << "] gpu=";
            if (sample.gpu_ms) {
                std::cout << *sample.gpu_ms;
            } else {
                std::cout << "n/a";
            }
            std::cout << " submit=" << sample.submit_ms << " wait=" << sample.wait_ms
                      << " submit+wait=" << sample.submit_wait_ms << '\n';
        }
    }
}

experiment::CaseResult matmul(compute::Runtime& runtime,
                              uint32_t m,
                              uint32_t n,
                              uint32_t k,
                              compute::DispatchOptions options,
                              bool print_samples,
                              const experiment::Selection& selection) {
    const auto case_start = Clock::now();
    const auto ac = elements(m, k);
    const auto bc = elements(k, n);
    const auto cc = elements(m, n);

    if (std::max({ac, bc, cc}) > 16 * 1024 * 1024) {
        throw std::invalid_argument("Example limits each matrix to 16M elements");
    }
    std::vector<float> a(ac);
    std::vector<float> b(bc);
    std::vector<float> c(cc);
    experiment::fill_inputs(a, b, selection);
    const auto a_hash = experiment::hash_floats(a);
    const auto b_hash = experiment::hash_floats(b);
    struct alignas(16) Params {
        uint32_t m;
        uint32_t n;
        uint32_t k;
        uint32_t padding;
    } params{m, n, k, 0};

    const auto config = experiment::kernel_config(selection.kernel, m, n, k);
    config.validate(runtime.device_info().properties.limits);
    const auto groups = config.groups(m, n);
    const auto shader = std::filesystem::path(MATMUL_SHADER_DIR) / (std::string(config.shader) + ".spv");
    const std::vector<compute::Binding> bindings{
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &params, nullptr, sizeof(params)},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, a.data(), nullptr, ac * sizeof(float)},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, b.data(), nullptr, bc * sizeof(float)},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, c.data(), cc * sizeof(float)}};
    const double prepare_ms = elapsed_ms(case_start);
    auto stats = runtime.dispatch(shader, bindings, groups, "computeMain", options);
    stats.local_size = config.local;

    const auto reference_start = Clock::now();
    double max_error = 0;
    for (uint32_t row = 0; row < m; ++row) {
        for (uint32_t col = 0; col < n; ++col) {
            double expected = 0;
            for (uint32_t j = 0; j < k; ++j) {
                expected += double(a[size_t(row) * k + j]) * b[size_t(j) * n + col];
            }
            const float actual = c[size_t(row) * n + col];
            const auto error = std::abs(double(actual) - expected);
            if (!std::isfinite(actual) || error > 1e-4 * std::max(1.0, std::abs(expected))) {
                throw std::runtime_error("CPU verification failed at [" + std::to_string(row) +
                                         ", " + std::to_string(col) + "]");
            }
            max_error = std::max(max_error, error);
        }
    }
    const double reference_ms = elapsed_ms(reference_start);
    const auto c_hash = experiment::hash_floats(c);
    const double case_ms = elapsed_ms(case_start);
    std::cout << "\nKernel: " << selection.kernel << ", input: " << selection.input
              << ", seed: " << selection.seed << '\n';
    std::cout << "\nPASS " << m << 'x' << k << " * " << k << 'x' << n
              << ", max error = " << max_error << '\n';
    print_stats(stats, options, m, n, k, prepare_ms, reference_ms, case_ms, print_samples);
    return {m,
            n,
            k,
            std::move(stats),
            a_hash,
            b_hash,
            c_hash,
            max_error,
            prepare_ms,
            reference_ms,
            case_ms};
}

constexpr const char* usage =
    "Usage: matmul [M N K] [--validation] [--self-test]\n"
    "              [--warmup N] [--iterations N] [--samples] [--no-gpu-timing]\n"
    "              [--kernel naive|contiguous|tiled|tiled_register|tiled_fast|narrow|gemv] [--input pattern|random] [--seed N]\n"
    "              [--json PATH]\n"
    "Defaults: M=N=K=64, warmup=0, iterations=1, kernel=naive, input=pattern, seed=0.\n"
    "Example: matmul 256 256 256 --warmup 3 --iterations 20 --samples\n";

} // namespace

int main(int argc, char** argv) {
    try {
        bool validation = false;
        bool self_test = false;
        bool print_samples = false;
        compute::DispatchOptions options;
        experiment::Selection selection;
        std::filesystem::path json_path;
        std::vector<const char*> args;
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            if (arg == "--validation") {
                validation = true;
            } else if (arg == "--self-test") {
                self_test = true;
            } else if (arg == "--samples") {
                print_samples = true;
            } else if (arg == "--no-gpu-timing") {
                options.gpu_timing = false;
            } else if (arg == "--warmup" || arg == "--iterations") {
                if (i + 1 == argc) {
                    throw std::invalid_argument("Missing value for " + arg);
                }
                const auto n = number(argv[++i], arg == "--warmup");
                if (arg == "--warmup") {
                    options.warmup = n;
                } else {
                    options.iterations = n;
                }
            } else if (arg == "--kernel" || arg == "--input" || arg == "--seed" ||
                       arg == "--json") {
                if (i + 1 == argc) {
                    throw std::invalid_argument("Missing value for " + arg);
                }
                const char* value = argv[++i];
                if (arg == "--kernel") {
                    selection.kernel = value;
                } else if (arg == "--input") {
                    selection.input = value;
                } else if (arg == "--seed") {
                    selection.seed = number(value, true);
                } else {
                    json_path = value;
                }
            } else if (arg == "--help") {
                std::cout << usage;
                return 0;
            } else if (arg.rfind("--", 0) == 0) {
                throw std::invalid_argument("Unknown option: " + arg);
            } else {
                args.push_back(argv[i]);
            }
        }
        if ((!args.empty() && args.size() != 3) || (self_test && !args.empty())) {
            throw std::invalid_argument(usage);
        }
        if (uint64_t(options.warmup) + options.iterations > 100000) {
            throw std::invalid_argument("warmup + iterations must be <= 100000");
        }
        experiment::kernel_config(selection.kernel, 1, 1, 1); // Validate the name before initializing Vulkan.
        if (selection.input != "pattern" && selection.input != "random") {
            throw std::invalid_argument("Input must be pattern or random");
        }
        if (selection.input == "pattern" && selection.seed != 0) {
            throw std::invalid_argument("--seed applies to random input; use --input random");
        }
        uint32_t m = 64;
        uint32_t n = 64;
        uint32_t k = 64;
        if (!args.empty()) {
            m = number(args[0]);
            n = number(args[1]);
            k = number(args[2]);
        }

        if (!self_test) experiment::kernel_config(selection.kernel, m, n, k);
        const auto initialization_start = Clock::now();
        compute::Runtime runtime(validation);
        const double initialization_ms = elapsed_ms(initialization_start);
        std::cout << std::fixed << std::setprecision(6);
        print_device(runtime, initialization_ms, validation);
        std::vector<experiment::CaseResult> results;
        if (self_test) {
            const std::vector<std::array<uint32_t, 3>> shapes = selection.kernel == "gemv"
                ? std::vector<std::array<uint32_t, 3>>{{1,1,1}, {1,65,31}, {65,1,31}, {257,1,513}}
                : std::vector<std::array<uint32_t, 3>>{{1,1,1}, {17,19,7}, {16,32,13}, {65,33,21}};
            for (const auto& shape : shapes) {
                results.push_back(matmul(
                    runtime, shape[0], shape[1], shape[2], options, print_samples, selection));
            }
        } else {
            results.push_back(matmul(runtime, m, n, k, options, print_samples, selection));
        }
        if (!json_path.empty()) {
            experiment::write_json(
                json_path, runtime, selection, options, initialization_ms, validation, results);
            std::cout << "\nSaved JSON: " << json_path << '\n';
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
