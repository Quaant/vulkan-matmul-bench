# Vulkan GEMM Bench

Программа для проверки корректности и сравнения FP32-ядер GEMM и GEMV через Vulkan.

## Сборка и запуск

Для Linux и macOS требуются CMake ≥ 3.20, компилятор C++17, заголовки и загрузчик Vulkan, драйвер с поддержкой Vulkan 1.2 и компилятор Slang (`slangc`). На macOS для работы с Vulkan используется MoltenVK. Для тестов и серийных запусков нужен Python ≥ 3.9.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

./build/matmul 257 259 263 --kernel tiled_register --input random --seed 42
./build/matmul 1 1024 1024 --kernel gemv --warmup 3 --iterations 15 --samples
```

Размеры указываются в порядке `M N K`. Доступные варианты ядра: `naive`, `contiguous`, `tiled`, `tiled_register`, `tiled_fast`, `narrow` и `gemv`. Для `gemv` требуется `M = 1` или `N = 1`. При некратных 16 размерностях `tiled_fast` использует шейдер `tiled_register`. Параметр `--json PATH` сохраняет результат проверки, сведения об устройстве и измерения.

## Серийные измерения

```sh
python3 scripts/compare_kernels.py --binary build/matmul \
    --output results/gemm-example --shape 256,256,256 \
    --kernels naive contiguous tiled tiled_register tiled_fast \
    --require-gpu --timing gpu
```

Каталог вывода для запуска должен быть новым. Скрипт сохраняет условия запуска в `manifest.json`, отдельные измерения в `samples.csv` и статистику в `runs.csv` и `summary.csv`. В архив также входят исходники, бинарные артефакты и контрольные суммы.

## Android

Для сборки нужны JDK 17, Android SDK 34, Android NDK, CMake ≥ 3.22 и `slangc`. Gradle собирает приложение для `arm64-v8a` и включает скомпилированные шейдеры в APK. Если `slangc` лежит вне `PATH`, задайте его путь через переменную `SLANGC`.

```sh
cd arm
./gradlew assembleDebug
```

Скрипт `arm/run_android_optimized.sh` устанавливает приложение на подключённое устройство через ADB, запускает измерения и выгружает результаты. Для него задайте путь к Android SDK через `ANDROID_HOME` или `ANDROID_SDK_ROOT`.

## Структура

- `shaders/` — общие ядра Slang для настольной и Android-версии. CMake пишет модули SPIR-V в `build/shaders/`, а Android загружает их из `assets/shaders/` внутри APK. В блочных ядрах настольная сборка использует массивы разделяемой памяти 16 × 17, а Android задаёт `MATMUL_TILE_STRIDE=16` и использует массивы 16 × 16.
- `main.cpp`, `kernel_config.hpp` — параметры запуска, выбор шейдера и расчёт числа рабочих групп.
- `compute_runtime.*`, `experiment.*` — Vulkan runtime, подготовка данных и экспорт результатов.
- `arm/` — Android-приложение и скрипт запуска на устройстве.
- `scripts/`, `tests/` — серийные эксперименты и автоматические проверки.
