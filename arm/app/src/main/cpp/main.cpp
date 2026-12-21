#include "compute_runtime.hpp"
#include "experiment.hpp"
#include "kernel_config.hpp"

#include <android/log.h>
#include <android/asset_manager.h>
#include <android_native_app_glue.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#define LOG_TAG "MatMul"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

size_t elements(uint32_t a, uint32_t b) {
    const auto n = uint64_t(a) * b;
    if (n > UINT32_MAX || n > std::numeric_limits<size_t>::max() / sizeof(float)) {
        throw std::invalid_argument("Matrix size exceeds addressable range");
    }
    return static_cast<size_t>(n);
}

std::vector<uint32_t> loadShader(AAssetManager* mgr, const char* name) {
    std::string path = std::string("shaders/") + name;
    AAsset* asset = AAssetManager_open(mgr, path.c_str(), AASSET_MODE_BUFFER);
    if (!asset) {
        throw std::runtime_error("Cannot open shader: " + path);
    }
    size_t len = AAsset_getLength(asset);
    if (len < 20 || len % 4) {
        AAsset_close(asset);
        throw std::runtime_error("Invalid SPIR-V size: " + path);
    }
    std::vector<uint32_t> code(len / 4);
    AAsset_read(asset, code.data(), len);
    AAsset_close(asset);
    if (code[0] != 0x07230203) {
        throw std::runtime_error("Invalid SPIR-V magic: " + path);
    }
    return code;
}

struct Summary {
    double minimum, median, mean, maximum, p95, stddev;
};

Summary summarize(std::vector<double> values) {
    if (values.empty()) throw std::invalid_argument("No timing samples");
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    const double mean = std::accumulate(values.begin(), values.end(), 0.0) / n;
    double variance = 0;
    for (double v : values) variance += (v - mean) * (v - mean);
    return {values.front(),
            (values[(n - 1) / 2] + values[n / 2]) / 2,
            mean,
            values.back(),
            values[static_cast<size_t>(std::ceil(0.95 * n)) - 1],
            std::sqrt(variance / n)};
}

void print_device(const compute::Runtime& runtime, double init_ms) {
    const auto& info = runtime.device_info();
    const auto& p = info.properties;
    const auto& limits = p.limits;
    LOGI("Device: %s", runtime.device_name().c_str());
    LOGI("  Vulkan API: %d.%d.%d", VK_VERSION_MAJOR(p.apiVersion),
         VK_VERSION_MINOR(p.apiVersion), VK_VERSION_PATCH(p.apiVersion));
    LOGI("  Driver: %s / %s", info.driver.driverName, info.driver.driverInfo);
    LOGI("  Max workgroup: %u x %u x %u, max invocations: %u",
         limits.maxComputeWorkGroupSize[0], limits.maxComputeWorkGroupSize[1],
         limits.maxComputeWorkGroupSize[2], limits.maxComputeWorkGroupInvocations);
    LOGI("  Max shared memory/workgroup: %u bytes", limits.maxComputeSharedMemorySize);
    LOGI("  Timestamp valid bits: %u, period: %f ns/tick",
         info.timestamp_valid_bits, limits.timestampPeriod);
    LOGI("  Runtime initialization: %.3f ms", init_ms);
}

void print_stats(const compute::DispatchStats& stats,
                 compute::DispatchOptions options,
                 uint32_t m, uint32_t n, uint32_t k,
                 double prepare_ms, double reference_ms, double case_ms) {
    const double flop = 2.0 * m * n * k;
    std::vector<double> host;
    for (const auto& s : stats.samples) {
        host.push_back(s.submit_wait_ms);
    }
    auto hs = summarize(host);
    LOGI("  [M=%u, N=%u, K=%u] Work: %.3f MFLOP | CPU submit+wait median: %.6f ms (min %.6f, max %.6f) | Total: %.2f ms",
         m, n, k, flop / 1e6, hs.median, hs.minimum, hs.maximum, case_ms);
    (void)options;
    (void)prepare_ms;
    (void)reference_ms;
}

experiment::CaseResult matmul(compute::Runtime& runtime,
                              AAssetManager* mgr,
                              uint32_t m, uint32_t n, uint32_t k,
                              compute::DispatchOptions options,
                              const experiment::Selection& selection) {
    const auto case_start = Clock::now();
    const auto ac = elements(m, k);
    const auto bc = elements(k, n);
    const auto cc = elements(m, n);

    if (std::max({ac, bc, cc}) > 16 * 1024 * 1024) {
        throw std::invalid_argument("Example limits each matrix to 16M elements");
    }
    std::vector<float> a(ac), b(bc), c(cc);
    experiment::fill_inputs(a, b, selection);
    const auto a_hash = experiment::hash_floats(a);
    const auto b_hash = experiment::hash_floats(b);

    struct alignas(16) Params {
        uint32_t m, n, k, padding;
    } params{m, n, k, 0};

    const auto config = experiment::kernel_config(selection.kernel, m, n, k);
    config.validate(runtime.device_info().properties.limits);
    const auto groups = config.groups(m, n);
    const std::string shader_name = std::string(config.shader) + ".spv";
    auto code = loadShader(mgr, shader_name.c_str());

    const std::vector<compute::Binding> bindings{
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &params, nullptr, sizeof(params)},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, a.data(), nullptr, ac * sizeof(float)},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, b.data(), nullptr, bc * sizeof(float)},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, c.data(), cc * sizeof(float)}};
    const double prepare_ms = elapsed_ms(case_start);

    auto stats = runtime.dispatch(code, bindings, groups, "computeMain", options);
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

    LOGI("PASS %s (%ux%ux%u, %s, s=%u), max error = %f",
         selection.kernel.c_str(), m, n, k, selection.input.c_str(), selection.seed, max_error);
    print_stats(stats, options, m, n, k, prepare_ms, reference_ms, case_ms);

    return {m, n, k, std::move(stats), a_hash, b_hash, c_hash, max_error,
            prepare_ms, reference_ms, case_ms};
}

struct BenchConfig {
    uint32_t m, n, k;
    const char* input;
    uint32_t seed;
};

} // namespace

void android_main(struct android_app* app) {
    try {
        AAssetManager* mgr = app->activity->assetManager;
        std::filesystem::path out_dir = std::filesystem::path(app->activity->internalDataPath) / "mali_optimized_results";
        std::filesystem::create_directories(out_dir);

        compute::DispatchOptions options;
        options.warmup = 30;
        options.iterations = 30;
        options.gpu_timing = true;

        const bool validation = false;
        LOGI("=== MatMul Full Suite on Android ===");
        const auto init_start = Clock::now();
        compute::Runtime runtime(validation);
        const double init_ms = elapsed_ms(init_start);
        print_device(runtime, init_ms);

        const std::vector<BenchConfig> configs = {
            {64, 64, 64, "pattern", 0},
            {64, 64, 64, "random", 42},
            {128, 128, 128, "pattern", 0},
            {128, 128, 128, "random", 42},
            {256, 256, 256, "pattern", 0},
            {256, 256, 256, "random", 42},
            {512, 512, 512, "pattern", 0},
            {512, 512, 512, "random", 42},
            {128, 512, 256, "pattern", 0},
            {128, 512, 256, "random", 42},
            {127, 259, 513, "pattern", 0},
            {127, 259, 513, "random", 42},
            {257, 259, 263, "pattern", 0},
            {257, 259, 263, "random", 42},
            {1, 2048, 1024, "pattern", 0},
            {1, 2048, 1024, "random", 42},
            {257, 1, 513, "pattern", 0},
            {257, 1, 513, "random", 42},
            {1, 1024, 1024, "pattern", 0},
            {1, 1024, 1024, "random", 42},
            {4, 1024, 1024, "pattern", 0},
            {4, 1024, 1024, "random", 42},
        };

        const std::vector<std::string> kernels = {"naive", "contiguous", "tiled", "tiled_register", "tiled_fast", "narrow", "gemv"};

        int step = 0;
        int total = 0;
        for (const auto& cfg : configs)
            for (const auto& kernel : kernels)
                if (kernel != "gemv" || cfg.m == 1 || cfg.n == 1) ++total;

        size_t condition = 0;
        for (const auto& cfg : configs) {
            for (size_t variant = 0; variant < kernels.size(); ++variant) {
                const auto& kernel = kernels[(condition + variant) % kernels.size()];
                if (kernel == "gemv" && cfg.m != 1 && cfg.n != 1) continue;
                ++step;
                experiment::Selection selection{kernel, cfg.input, cfg.seed};
                std::string tag = kernel + "_" +
                                  std::to_string(cfg.m) + "x" +
                                  std::to_string(cfg.n) + "x" +
                                  std::to_string(cfg.k) + "_" +
                                  cfg.input + "_s" + std::to_string(cfg.seed);

                LOGI("[%d/%d] Running: %s", step, total, tag.c_str());

                auto res = matmul(runtime, mgr, cfg.m, cfg.n, cfg.k, options, selection);
                std::vector<experiment::CaseResult> single_case;
                single_case.push_back(std::move(res));
	std::filesystem::path json_path = out_dir / (tag + ".json");
experiment::write_json(json_path, runtime, selection, options, init_ms, validation, single_case);
}
++condition;
}
LOGI("=== ALL_DONE (%d files saved) ===", total);
} catch (const std::exception& e) {
LOGE("Error: %s", e.what());
}
// Завершаем Activity после выполнения всех тестов
ANativeActivity_finish(app->activity);
int events = 0;
struct android_poll_source* source = nullptr;
while (!app->destroyRequested) {
if (ALooper_pollOnce(-1, nullptr, &events, (void**)&source) >= 0) {
if (source) source->process(app, source);
}
}
}
