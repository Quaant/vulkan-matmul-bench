cmake_minimum_required(VERSION 3.20)

project(vulkan_compute_example LANGUAGES CXX)

find_package(Vulkan 1.2 REQUIRED)
find_program(SLANGC slangc REQUIRED)
set(SHADER_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(SHADER_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")

add_library(compute_runtime compute_runtime.cpp)
target_compile_features(compute_runtime PUBLIC cxx_std_17)
target_include_directories(compute_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(compute_runtime PUBLIC Vulkan::Vulkan)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(compute_runtime PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Wno-missing-field-initializers
    )
endif()

# Keep all kernel variants available for direct comparisons.
function(compile_compute_shader name)
    set(source "${SHADER_SOURCE_DIR}/${name}.slang")
    set(output "${SHADER_BINARY_DIR}/${name}.spv")
    add_custom_command(
        OUTPUT "${output}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${SHADER_BINARY_DIR}"
        COMMAND "${SLANGC}"
            "${source}"
            -target spirv
            -profile spirv_1_5
            -entry computeMain
            -stage compute
            -fvk-use-entrypoint-name
            -o "${output}"
        DEPENDS "${source}" "${SHADER_SOURCE_DIR}/matmul_register_impl.slangh"
        VERBATIM
    )
    add_custom_target(${name}_shader DEPENDS "${output}")
endfunction()

compile_compute_shader(matmul)
compile_compute_shader(matmul_contiguous)
compile_compute_shader(matmul_tiled)
compile_compute_shader(matmul_tiled_register)
compile_compute_shader(matmul_tiled_full)
compile_compute_shader(matmul_narrow)
compile_compute_shader(gemv)
compile_compute_shader(gemv_column)

add_executable(matmul main.cpp experiment.cpp)
add_dependencies(matmul matmul_shader matmul_contiguous_shader matmul_tiled_shader
    matmul_tiled_register_shader matmul_tiled_full_shader matmul_narrow_shader gemv_shader gemv_column_shader)

target_link_libraries(matmul PRIVATE compute_runtime)
target_compile_definitions(matmul PRIVATE
    MATMUL_SHADER_DIR="${SHADER_BINARY_DIR}"
)

include(CTest)

if(BUILD_TESTING)
    add_test(NAME matmul_correctness COMMAND matmul --self-test)
    add_test(NAME contiguous_correctness
        COMMAND matmul --kernel contiguous --self-test --warmup 1 --iterations 2)
    add_test(NAME tiled_correctness
        COMMAND matmul --kernel tiled --self-test --input random --seed 42 --warmup 1 --iterations 2)
    add_test(NAME rejects_zero_dimension COMMAND matmul 0 16 16)

    set_tests_properties(rejects_zero_dimension PROPERTIES WILL_FAIL TRUE)

    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(
            NAME timing_report
            COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_timing.py"
                "$<TARGET_FILE:matmul>"
        )
        set_tests_properties(timing_report PROPERTIES TIMEOUT 120)
        add_test(NAME kernel_export
            COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_kernel_export.py"
                "$<TARGET_FILE:matmul>"
        )
        set_tests_properties(kernel_export PROPERTIES TIMEOUT 120)
        add_test(NAME tiled_boundaries
            COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_tiled.py"
                "$<TARGET_FILE:matmul>"
        )
        set_tests_properties(tiled_boundaries PROPERTIES TIMEOUT 120)
        add_test(NAME gemv_correctness
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gemv.py"
                "$<TARGET_FILE:matmul>" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/compare_kernels.py")
        set_tests_properties(gemv_correctness PROPERTIES TIMEOUT 180)
        add_test(NAME optimized_boundaries
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_optimized.py"
                "$<TARGET_FILE:matmul>")
        set_tests_properties(optimized_boundaries PROPERTIES TIMEOUT 240)
        add_test(NAME comparison_archive
            COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_comparison_archive.py"
                "$<TARGET_FILE:matmul>"
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/compare_kernels.py"
        )
        set_tests_properties(comparison_archive PROPERTIES TIMEOUT 120)
    endif()
endif()
