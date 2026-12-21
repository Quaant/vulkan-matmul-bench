#pragma once

#include "compute_runtime.hpp"

#include <string>
#include <vector>

namespace experiment {
struct Selection {
    std::string kernel = "naive";
    std::string input = "pattern";
    uint32_t seed = 0;
};

struct CaseResult {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    compute::DispatchStats timing;
    std::string a_hash;
    std::string b_hash;
    std::string c_hash;
    double max_error;
    double prepare_ms;
    double reference_ms;
    double case_ms;
};

void fill_inputs(std::vector<float>& a, std::vector<float>& b, const Selection& selection);
std::string hash_floats(const std::vector<float>& values);
void write_json(const std::filesystem::path& path,
                const compute::Runtime& runtime,
                const Selection& selection,
                compute::DispatchOptions options,
                double initialization_ms,
                bool validation,
                const std::vector<CaseResult>& cases);
} // namespace experiment
