cmake_minimum_required(VERSION 3.22)
project(matmul_android LANGUAGES CXX C)

find_library(vulkan-lib vulkan REQUIRED)
find_library(log-lib log REQUIRED)
find_library(android-lib android REQUIRED)

# Подключаем стандартную библиотеку native_app_glue из NDK
set(NATIVE_APP_GLUE_DIR "${ANDROID_NDK}/sources/android/native_app_glue")
add_library(native_app_glue STATIC "${NATIVE_APP_GLUE_DIR}/android_native_app_glue.c")
target_include_directories(native_app_glue PUBLIC "${NATIVE_APP_GLUE_DIR}")

# Экспортируем символ ANativeActivity_onCreate, чтобы Android мог запустить приложение
set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -u ANativeActivity_onCreate")

add_library(matmul_android SHARED
    main.cpp
    compute_runtime.cpp
    experiment.cpp
)

target_compile_features(matmul_android PRIVATE cxx_std_17)
target_include_directories(matmul_android PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")

target_link_libraries(matmul_android
    native_app_glue
    ${vulkan-lib}
    ${log-lib}
    ${android-lib}
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(matmul_android PRIVATE
        -O3 # Benchmark the native code even in a debuggable APK.
        -Wall
        -Wextra
        -Wpedantic
        -Wno-missing-field-initializers
    )
endif()
