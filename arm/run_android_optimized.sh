#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MATMUL_SDK_DIR="${ANDROID_HOME:-${ANDROID_SDK_ROOT:?Set ANDROID_HOME to the Android SDK path}}"
export ANDROID_HOME="$MATMUL_SDK_DIR"
MATMUL_ADB="${MATMUL_ADB:-$MATMUL_SDK_DIR/platform-tools/adb}"
PKG="com.example.matmulbench"
STAMP="$(date +%Y%m%d-%H%M%S)"
if [[ $# -eq 0 ]]; then
    mkdir -p "$SCRIPT_DIR/../results"
fi
OUT_DIR="${1:-$SCRIPT_DIR/../results/mali-optimized-$STAMP}"
# mkdir without -p prevents overwriting an existing local experiment.
mkdir "$OUT_DIR"
OUT_DIR="$(cd -- "$OUT_DIR" && pwd)"
cd "$SCRIPT_DIR"
./gradlew assembleDebug
"$MATMUL_ADB" install -r app/build/outputs/apk/debug/app-debug.apk
"$MATMUL_ADB" shell am force-stop "$PKG"
"$MATMUL_ADB" shell am start -n "$PKG/android.app.NativeActivity"
# -T 1 follows only new messages without clearing the user's device logs.
while IFS= read -r line; do
    printf '%s\n' "$line"
    if [[ "$line" == *"E MatMul"* ]]; then
        exit 1
    fi
    if [[ "$line" == *"ALL_DONE"* ]]; then
        break
    fi
done < <("$MATMUL_ADB" logcat -T 1 -s MatMul:V)
"$MATMUL_ADB" exec-out run-as "$PKG" tar -cf - -C files mali_optimized_results \
    | tar -xf - -C "$OUT_DIR" --strip-components=1
# Save the shaders actually packaged in this APK and their source snapshots.
mkdir "$OUT_DIR/artifacts"
cp app/build/outputs/apk/debug/app-debug.apk "$OUT_DIR/artifacts/"
cp -r app/build/generated/matmulAssets/shaders "$OUT_DIR/artifacts/"
mkdir "$OUT_DIR/artifacts/source"
cp -r ../shaders "$OUT_DIR/artifacts/source/"
cp app/src/main/cpp/kernel_config.hpp app/src/main/cpp/main.cpp \
    app/src/main/cpp/experiment.cpp app/src/main/cpp/experiment.hpp \
    app/src/main/cpp/compute_runtime.cpp app/src/main/cpp/compute_runtime.hpp \
    app/src/main/cpp/CMakeLists.txt app/build.gradle "$OUT_DIR/artifacts/source/"
(cd "$OUT_DIR/artifacts" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
printf 'Results: %s\n' "$OUT_DIR"
