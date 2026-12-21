#include "experiment.hpp"
#include "kernel_config.hpp"

#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>

namespace experiment {
namespace {
// Driver strings and paths may contain quotes, backslashes or control characters.
void quote(std::ostream& out, const std::string& value) {
    constexpr const char* hex = "0123456789abcdef";
    out << '"';
    for (unsigned char c : value) {
        switch (c) {
        case '"':
            out << "\\\"";
            break;
        case '\\':
            out << "\\\\";
            break;
        case '\n':
            out << "\\n";
            break;
        case '\r':
            out << "\\r";
            break;
        case '\t':
            out << "\\t";
            break;
        default:
            if (c < 0x20) {
                out << "\\u00" << hex[c >> 4] << hex[c & 15];
            } else {
                out << static_cast<char>(c);
            }
        }
    }
    out << '"';
}
} // namespace

void fill_inputs(std::vector<float>& a, std::vector<float>& b, const Selection& selection) {
    if (selection.input == "pattern") {
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] = float(int(i % 17) - 8) / 8;
        }
        for (size_t i = 0; i < b.size(); ++i) {
            b[i] = float(int(i % 13) - 6) / 8;
        }
    } else {
        // Standardized mt19937 engine; explicit conversion avoids library-specific
        // uniform_real_distribution. Consume A first, then B, from one stream.
        std::mt19937 generator(selection.seed);
        auto next = [&]() { return float(int(generator() >> 8) - 8388608) / 8388608.0f; };
        for (auto& value : a) {
            value = next();
        }
        for (auto& value : b) {
            value = next();
        }
    }
}

std::string hash_floats(const std::vector<float>& values) {
    // FNV-1a over float32 bits serialized little-endian; used for identity, not security.
    static_assert(sizeof(float) == sizeof(uint32_t));
    uint64_t hash = 14695981039346656037ull;
    for (float value : values) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        for (unsigned shift = 0; shift < 32; shift += 8) {
            hash ^= (bits >> shift) & 0xff;
            hash *= 1099511628211ull;
        }
    }
    std::ostringstream text;
    text << std::hex << std::setfill('0') << std::setw(16) << hash;
    return text.str();
}

void write_json(const std::filesystem::path& path,
                const compute::Runtime& runtime,
                const Selection& selection,
                compute::DispatchOptions options,
                double initialization_ms,
                bool validation,
                const std::vector<CaseResult>& cases) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Cannot open JSON output: " + path.string());
    }
    out << std::setprecision(17);
    const auto& info = runtime.device_info();
    const auto& p = info.properties;
    out << "{\n  \"schema_version\": 1,\n  \"kernel\": ";
    quote(out, selection.kernel);
    out << ",\n  \"input\": {\"kind\": ";
    quote(out, selection.input);
    out << ", \"seed\": " << selection.seed << ", \"generator\": ";
    quote(out,
          selection.input == "pattern"
              ? "A=(i%17-8)/8;B=(i%13-6)/8"
              : "mt19937(seed); A then B; float(int(next_uint32>>8)-8388608)/8388608");
    out << "},\n  \"options\": {\"warmup\": " << options.warmup
        << ", \"iterations\": " << options.iterations
        << ", \"gpu_timing\": " << (options.gpu_timing ? "true" : "false")
        << ", \"validation\": " << (validation ? "true" : "false") << "},\n";
    out << "  \"device\": {\"name\": ";
    quote(out, p.deviceName);
    out << ", \"type\": " << p.deviceType << ", \"api_version\": " << p.apiVersion
        << ", \"driver_version_raw\": " << p.driverVersion << ", \"vendor_id\": " << p.vendorID
        << ", \"device_id\": " << p.deviceID << ", \"driver_name\": ";
    quote(out, info.driver.driverName);
    out << ", \"driver_info\": ";
    quote(out, info.driver.driverInfo);
    out << ", \"queue_family\": " << info.queue_family
        << ", \"timestamp_valid_bits\": " << info.timestamp_valid_bits
        << ", \"timestamp_period_ns\": " << p.limits.timestampPeriod
        << ", \"max_workgroup_invocations\": " << p.limits.maxComputeWorkGroupInvocations
        << ", \"max_shared_memory_bytes\": " << p.limits.maxComputeSharedMemorySize << "},\n";
    out << "  \"runtime_initialization_ms\": " << initialization_ms << ",\n  \"cases\": [\n";
    for (size_t index = 0; index < cases.size(); ++index) {
        const auto& c = cases[index];
        const auto& t = c.timing;
        const auto config = kernel_config(selection.kernel, c.m, c.n, c.k);
        out << "    {\"m\": " << c.m << ", \"n\": " << c.n << ", \"k\": " << c.k
            << ", \"dtype\": \"fp32\", \"groups\": [" << t.groups[0] << ',' << t.groups[1] << ','
            << t.groups[2] << "], \"local_size\": [" << config.local[0] << ',' << config.local[1]
            << ',' << config.local[2] << "], \"output_tile\": [" << config.rows << ',' << config.cols
            << "], \"shared_memory_bytes\": " << config.shared_bytes << ", \"shader_variant\": ";
        quote(out, config.shader);
        out << ", \"a_fnv1a64\": ";
        quote(out, c.a_hash);
        out << ", \"b_fnv1a64\": ";
        quote(out, c.b_hash);
        out << ", \"c_fnv1a64\": ";
        quote(out, c.c_hash);
        out << ", \"correctness\": {\"passed\": true, \"max_abs_error\": " << c.max_error
            << ", \"rule\": \"abs(error)<=1e-4*max(1,abs(reference))\","
               " \"reference\": \"CPU double accumulation on actual FP32 inputs\"},\n";
        out << "     \"memory\": {\"buffer_bytes\": " << t.buffer_bytes
            << ", \"allocation_bytes\": " << t.allocation_bytes
            << ", \"input_bytes\": " << t.input_bytes << ", \"output_bytes\": " << t.output_bytes
            << ", \"zeroed_bytes\": " << t.zeroed_bytes
            << ", \"coherent_buffers\": " << t.coherent_buffers << "},\n";
        out << "     \"host_ms\": {\"prepare\": " << c.prepare_ms
            << ", \"validation\": " << t.validation_ms << ", \"shader_read\": " << t.shader_read_ms
            << ", \"buffer_setup\": " << t.buffer_setup_ms << ", \"upload\": " << t.upload_ms
            << ", \"pipeline\": " << t.pipeline_ms << ", \"descriptors\": " << t.descriptors_ms
            << ", \"command_setup\": " << t.command_setup_ms << ", \"warmup\": " << t.warmup_ms
            << ", \"measured_runs\": " << t.measured_runs_ms
            << ", \"query_read\": " << t.query_read_ms << ", \"readback\": " << t.readback_ms
            << ", \"cleanup\": " << t.cleanup_ms << ", \"dispatch_total\": " << t.total_ms
            << ", \"reference\": " << c.reference_ms << ", \"case_total\": " << c.case_ms << "},\n";
        out << "     \"samples\": [";
        for (size_t i = 0; i < t.samples.size(); ++i) {
            if (i) {
                out << ',';
            }
            const auto& sample = t.samples[i];
            out << "{\"index\": " << i << ", \"gpu_ms\": ";
            if (sample.gpu_ms) {
                out << *sample.gpu_ms;
            } else {
                out << "null";
            }
            out << ", \"submit_ms\": " << sample.submit_ms << ", \"wait_ms\": " << sample.wait_ms
                << ", \"submit_wait_ms\": " << sample.submit_wait_ms << '}';
        }
        out << "]}" << (index + 1 == cases.size() ? "\n" : ",\n");
    }
    out << "  ]\n}\n";
    out.close();
    if (!out) {
        throw std::runtime_error("Failed writing JSON output: " + path.string());
    }
}
} // namespace experiment
