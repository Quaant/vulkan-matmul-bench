#!/usr/bin/env python3
"""Reproducible MatMul kernel comparison; no third-party Python packages needed."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
from zoneinfo import ZoneInfo

KERNELS = {"naive": "matmul.spv", "contiguous": "matmul_contiguous.spv", "tiled": "matmul_tiled.spv",
           "tiled_register": "matmul_tiled_register.spv", "tiled_fast": "matmul_tiled_full.spv",
           "narrow": "matmul_narrow.spv", "gemv": "gemv.spv"}

SHAPES = [(64, 64, 64), (128, 128, 128), (256, 256, 256), (512, 512, 512),
          (128, 512, 256), (257, 259, 263), (1, 1024, 1024), (4, 1024, 1024)]
SOURCES = [
    *[f"shaders/{name}" for name in (
        "gemv.slang", "gemv_column.slang", "matmul.slang", "matmul_contiguous.slang",
        "matmul_tiled.slang", "matmul_tiled_register.slang", "matmul_tiled_full.slang",
        "matmul_narrow.slang", "matmul_register_impl.slangh",
    )],
    "main.cpp", "kernel_config.hpp", "experiment.hpp", "experiment.cpp",
    "compute_runtime.hpp", "compute_runtime.cpp", "CMakeLists.txt",
    ".clang-format", "scripts/compare_kernels.py", "tests/test_gemv.py",
    "tests/test_optimized.py", "tests/test_tiled.py",
]


def now():
    return datetime.now(ZoneInfo("Europe/Moscow")).isoformat(timespec="seconds")


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tool_version(command):
    try:
        p = subprocess.run(command, text=True, capture_output=True, timeout=10)
        return {"command": command, "exit_code": p.returncode,
                "output": (p.stdout + p.stderr).strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"command": command, "error": str(error)}


def stats(values):
    if not values or any(v is None for v in values):
        return dict.fromkeys(["min_ms", "median_ms", "mean_ms", "max_ms", "p95_ms", "stddev_ms"])
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Invalid timing sample")
    ordered = sorted(values)
    return {"min_ms": min(values), "median_ms": statistics.median(values),
            "mean_ms": statistics.mean(values), "max_ms": max(values),
            "p95_ms": ordered[math.ceil(0.95 * len(values)) - 1],
            "stddev_ms": statistics.pstdev(values)}


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def shape(text):
    try:
        values = tuple(int(v) for v in text.split(","))
        if len(values) != 3 or min(values) <= 0:
            raise ValueError()
        return values
    except ValueError:
        raise argparse.ArgumentTypeError("Expected positive M,N,K, for example 128,512,256")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path(__file__).resolve().parents[1] / "build/matmul")
    parser.add_argument("--output", type=Path, required=True, help="New directory; existing data is never overwritten")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--shape", type=shape, action="append", help="Repeat to replace the default shape suite")
    parser.add_argument("--kernels", nargs="+", choices=list(KERNELS), default=["naive", "contiguous"])
    parser.add_argument("--timing", choices=["auto", "gpu", "host"], default="auto",
                        help="auto: GPU timestamps when available, otherwise host submit+wait")
    parser.add_argument("--require-gpu", action="store_true", help="Reject software CPU devices")
    args = parser.parse_args()
    if "naive" not in args.kernels or len(set(args.kernels)) != len(args.kernels):
        parser.error("Select distinct kernels, including naive as the reference")
    if (args.warmup < 0 or args.iterations < 1 or args.rounds < 1 or
            args.iterations + args.warmup > 100000 or not 0 <= args.random_seed <= 0xffffffff):
        parser.error("Invalid warmup, iterations, rounds or seed")
    if "gemv" in args.kernels and any(m != 1 and n != 1 for m,n,k in args.shape or SHAPES):
        parser.error("gemv requires M=1 or N=1 in every --shape; provide vector shapes explicitly")
    binary = args.binary.resolve()
    if not binary.is_file():
        parser.error(f"Build the executable first: {binary}")
    cache_path = binary.parent / "CMakeCache.txt"
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            if "=" in line and not line.startswith(("//", "#")):
                name, value = line.split("=", 1)
                cache[name.split(":")[0]] = value
    if cache.get("CMAKE_BUILD_TYPE") != "Release":
        parser.error("Use a CMake Release build; CMakeCache.txt must be next to the executable")
    root = Path(cache.get("CMAKE_HOME_DIRECTORY", Path(__file__).resolve().parents[1]))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "runs").mkdir()
    (output / "artifacts").mkdir()
    shader_files = {KERNELS[name] for name in args.kernels}
    if "gemv" in args.kernels:
        shader_files.add("gemv_column.spv")
    if "tiled_fast" in args.kernels:
        shader_files.add("matmul_tiled_register.spv") # Required for non-multiple shapes.
    shader_dir = binary.parent / "shaders"
    build_artifacts = [binary] + [shader_dir / name for name in sorted(shader_files)]
    snapshots = {}
    for relative in SOURCES:
        path = root / relative
        if path.is_file():
            target = output / "artifacts/source" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            snapshots[relative] = {"sha256": digest(path), "snapshot": str(target.relative_to(output))}
    for path in build_artifacts:
        if not path.is_file():
            raise FileNotFoundError(f"Missing build artifact: {path}")
        target = output / "artifacts" / path.name
        shutil.copy2(path, target)
        snapshots[str(path)] = {"sha256": digest(path), "snapshot": str(target.relative_to(output))}
    shaders = {name: digest(shader_dir / name) for name in sorted(shader_files)}
    manifest = {"schema_version": 2, "started_at": now(), "status": "running",
                "binary": str(binary), "source_root": str(root), "build_type": "Release",
                "warmup": args.warmup, "iterations": args.iterations, "rounds": args.rounds,
                "shapes": args.shape or SHAPES, "datasets": [("pattern", 0), ("random", args.random_seed)],
                "order": "Rotate kernel order by (condition index + round) modulo number of kernels",
                "kernels": args.kernels, "require_gpu": args.require_gpu,
                "validation": False, "dtype": "fp32", "kernel_layouts": {},
                "memory_mode": "host-visible; resources reused within each invocation",
                "measurement_requested": args.timing, "measurement": None,
                "host": {"system": platform.system(), "release": platform.release(),
                         "machine": platform.machine(), "processor": platform.processor(),
                         "logical_cpus": os.cpu_count(), "python": sys.version},
                "environment": {key: os.environ.get(key) for key in
                                ["VK_ICD_FILENAMES", "VK_DRIVER_FILES", "VK_LAYER_ENABLES",
                                 "MESA_VK_DEVICE_SELECT", "LP_NUM_THREADS"]},
                "tools": [tool_version(["slangc", "-version"]), tool_version(["cmake", "--version"]),
                          tool_version([cache.get("CMAKE_CXX_COMPILER", "c++"), "--version"])],
                "git": tool_version(["git", "-C", str(root), "rev-parse", "HEAD"]),
                "snapshots": snapshots, "shader_sha256": shaders, "runs": []}
    dump(output / "manifest.json", manifest)
    run_rows, raw_rows, grouped, inputs, device = [], [], {}, {}, None
    metric = None
    try:
        condition = 0
        for m, n, k in args.shape or SHAPES:
            for data, seed in [("pattern", 0), ("random", args.random_seed)]:
                for round_index in range(args.rounds):
                    offset = (condition + round_index) % len(args.kernels)
                    order = args.kernels[offset:] + args.kernels[:offset]
                    for kernel in order:
                        run_id = len(manifest["runs"])
                        base = f"{run_id:03d}_{m}x{n}x{k}_{data}_{kernel}"
                        json_path = output / "runs" / (base + ".json")
                        command = [str(binary), str(m), str(n), str(k), "--kernel", kernel,
                                   "--input", data, "--seed", str(seed), "--warmup", str(args.warmup),
                                   "--iterations", str(args.iterations), "--json", str(json_path)]
                        record = {"id": run_id, "round": round_index, "command": command,
                                  "json": str(json_path.relative_to(output)), "started_at": now()}
                        manifest["runs"].append(record)
                        dump(output / "manifest.json", manifest)
                        with (output / "runs" / (base + ".log")).open("w") as log:
                            p = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=180)
                        record["exit_code"] = p.returncode
                        record["finished_at"] = now()
                        if p.returncode:
                            raise RuntimeError(f"Run failed; see runs/{base}.log")
                        result = json.loads(json_path.read_text())
                        if device is None:
                            device = result["device"]
                            manifest["device"] = device
                            manifest["software_device"] = device["type"] == 4
                        if args.require_gpu and device["type"] not in (1, 2, 3):
                            raise RuntimeError("Hardware experiment requires a GPU; CPU/software device rejected")
                        if result["device"] != device:
                            raise RuntimeError("Device/driver changed during experiment")
                        c = result["cases"][0]
                        if metric is None:
                            gpu_available = all(sample["gpu_ms"] is not None for sample in c["samples"])
                            if args.timing == "gpu" and not gpu_available:
                                raise RuntimeError("GPU timestamps unavailable; select --timing host or auto")
                            metric = "gpu_ms" if args.timing != "host" and gpu_available else "submit_wait_ms"
                            manifest["measurement"] = metric
                        if any(sample[metric] is None for sample in c["samples"]):
                            raise RuntimeError("Selected timing metric unavailable in a subsequent run")
                        layout = {key: c[key] for key in ["local_size", "output_tile", "shared_memory_bytes"]}
                        layout_key = kernel + "/" + c["shader_variant"] if kernel == "gemv" else kernel
                        if manifest["kernel_layouts"].setdefault(layout_key, layout) != layout:
                            raise RuntimeError("Kernel layout changed during experiment")
                        record["shader_variant"] = c["shader_variant"]
                        assert c["correctness"]["passed"]
                        assert (c["m"], c["n"], c["k"]) == (m, n, k)
                        assert len(c["samples"]) == args.iterations
                        identity = (m, n, k, data, seed)
                        hashes = (c["a_fnv1a64"], c["b_fnv1a64"])
                        if inputs.setdefault(identity, hashes) != hashes:
                            raise RuntimeError("Input mismatch between runs")
                        key = (*identity, kernel)
                        grouped.setdefault(key, []).append(c)
                        common = {"run_id": run_id, "round": round_index, "m": m, "n": n, "k": k,
                                  "input": data, "seed": seed, "kernel": kernel,
                                  "a_fnv1a64": hashes[0], "b_fnv1a64": hashes[1],
                                  "c_fnv1a64": c["c_fnv1a64"]}
                        for sample in c["samples"]:
                            raw_rows.append({**common, **sample})
                        summary = stats([s[metric] for s in c["samples"]])
                        run_rows.append({**common, **summary, "max_abs_error": c["correctness"]["max_abs_error"],
                                         "dispatch_total_ms": c["host_ms"]["dispatch_total"],
                                         "pipeline_ms": c["host_ms"]["pipeline"]})
                        median = summary["median_ms"]
                        print(f"{run_id + 1:3d}: {m}x{n}x{k} {data} round={round_index + 1} "
                              f"{kernel}: median={median} ms", flush=True)
                        dump(output / "manifest.json", manifest)
                condition += 1
        summary_rows = []
        for key, cases in grouped.items():
            m, n, k, data, seed, kernel = key
            values = [s[metric] for c in cases for s in c["samples"]]
            summary = stats(values)
            base_cases = grouped[(*key[:-1], "naive")]
            base = stats([s[metric] for c in base_cases for s in c["samples"]])["median_ms"]
            median = summary["median_ms"]
            ratio = base / median if base is not None and median is not None and base > 0 and median > 0 else None
            round_medians = [stats([s[metric] for s in c["samples"]])["median_ms"] for c in cases]
            contig_cases = grouped.get((*key[:-1], "contiguous"), [])
            contig = stats([s[metric] for c in contig_cases for s in c["samples"]])["median_ms"]
            contig_ratio = contig / median if contig and median and median > 0 else None
            contig_rounds = [stats([s[metric] for s in c["samples"]])["median_ms"] for c in contig_cases]
            paired_ratios = [a / b if a and b and b > 0 else None
                             for a, b in zip(contig_rounds, round_medians)]
            tiled_cases = grouped.get((*key[:-1], "tiled"), [])
            tiled = stats([s[metric] for c in tiled_cases for s in c["samples"]])["median_ms"]
            tiled_ratio = tiled / median if tiled and median and median > 0 else None
            summary_rows.append({"m": m, "n": n, "k": k, "input": data, "seed": seed, "kernel": kernel,
                                 "device": device["name"], "software_device": device["type"] == 4,
                                 "runs": len(cases), "samples": len(values), **summary,
                                 "gflops": 2 * m * n * k / (median * 1e6) if median and median > 0 else None,
                                 "speedup_vs_naive": ratio, "speedup_vs_tiled": tiled_ratio, "timing_metric": metric,
                                 "speedup_vs_contiguous": contig_ratio,
                                 "round_speedup_vs_contiguous": json.dumps(paired_ratios),
                                 "round_medians_ms": json.dumps(round_medians),
                                 "max_abs_error": max(c["correctness"]["max_abs_error"] for c in cases)})
        write_csv(output / "samples.csv", raw_rows)
        write_csv(output / "runs.csv", run_rows)
        write_csv(output / "summary.csv", summary_rows)
        notes = ["# Сравнение реализаций MatMul", "", f"Дата начала: {manifest['started_at']}",
                 f"Устройство: {device['name']}; драйвер: {device['driver_name']} / {device['driver_info']}.", ""]
        if device["type"] == 4:
            notes += ["Это пилотные измерения на программном Vulkan (CPU). Они не подтверждают ускорение на физическом GPU.", ""]
        notes += [f"Release; validation выключен; прогрев {args.warmup}; измерений {args.iterations} в каждом из {args.rounds} раундов.",
                  "Порядок вариантов циклически меняется между раундами и условиями; значения A/B проверены по хешам.",
                  "naive: X соответствует строкам; contiguous: X соответствует столбцам; tiled: та же адресация и shared-memory блоки 16×16×16.",
                  f"FP32, формула и runtime одинаковые. Метрика: {metric}; размеры групп и блоков: {manifest['kernel_layouts']}.",
                  "tiled_register: 2×2 результата на поток; tiled_fast: без проверок границ на полных блоках, иначе tiled_register; narrow: блок 4×64 без shared memory и барьеров; gemv: M=1 — один столбец на поток, N=1 — редукция K внутри группы.",
                  "Медианы ниже рассчитаны по всем measured samples всех раундов одной конфигурации.",
                  "Отношения больше 1 означают меньший интервал у варианта в знаменателе.",
                  "Это описательные результаты: статистическая значимость и аппаратная причина различий не установлены.", ""]
        columns = ["M", "N", "K", "Данные"] + [name + ", мс" for name in args.kernels]
        if "contiguous" in args.kernels:
            columns.append("naive/contiguous")
        if "tiled" in args.kernels and "contiguous" in args.kernels:
            columns.append("contiguous/tiled")
        optimized = [name for name in args.kernels if name not in ("naive", "contiguous", "tiled")]
        if "tiled" in args.kernels:
            columns += ["tiled/" + name for name in optimized]
        notes += ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
        seen = set()
        fmt = lambda x: "n/a" if x is None else f"{x:.6f}"
        for row in summary_rows:
            key = tuple(row[x] for x in ["m", "n", "k", "input", "seed"])
            if key in seen:
                continue
            seen.add(key)
            matching = {r["kernel"]: r for r in summary_rows
                        if tuple(r[x] for x in ["m", "n", "k", "input", "seed"]) == key}
            cells = [str(row["m"]), str(row["n"]), str(row["k"]), f"{row['input']} seed={row['seed']}"]
            cells += [fmt(matching[name]["median_ms"]) for name in args.kernels]
            if "contiguous" in matching:
                cells.append(fmt(matching["contiguous"]["speedup_vs_naive"]))
            if "tiled" in matching and "contiguous" in matching:
                cells.append(fmt(matching["tiled"]["speedup_vs_contiguous"]))
            if "tiled" in matching:
                cells += [fmt(matching[name]["speedup_vs_tiled"]) for name in optimized]
            notes.append("| " + " | ".join(cells) + " |")
        notes += ["", "## Сохранённые материалы", "",
                  "- `samples.csv`: каждый измеренный запуск с GPU и CPU временами; прогрев исключён.",
                  "- `runs.csv`: статистика каждого независимого запуска программы.",
                  "- `summary.csv`: сводка по форме, данным и шейдеру, включая разброс и GFLOP/s.",
                  "- `runs/`: исходные JSON и журналы, CPU-этапы и проверка корректности.",
                  "- `manifest.json`: команды, порядок, устройство, окружение, версии и SHA-256.",
                  "- `artifacts/`: копии исходников, SPIR-V и исполняемого файла; при переносе каталога требуется пересборка, поскольку пути к шейдерам встроены в executable.", "",
                  f"Метрика: {metric}. gpu_ms — timestamp-интервал вокруг dispatch; submit_wait_ms — CPU-интервал отправки и ожидания. Метрики не смешиваются в одной серии.",
                  "Данные находятся в host-visible memory. Буферы и pipeline переиспользуются внутри одного запуска программы; между раундами создаются заново.",
                  "Объёмы матриц и значения меняются отдельно; входные данные не отражают автоматически реальные формы конкретной модели.",
                  "Для будущего отчёта сохранять также проигрыши, различия между раундами и тип устройства."]
        (output / "OBSERVATIONS.md").write_text("\n".join(notes) + "\n")
        # Detect edits or binary/shader changes while measurements were running.
        for relative in SOURCES:
            if relative in snapshots and digest(root / relative) != snapshots[relative]["sha256"]:
                raise RuntimeError(f"Source changed during experiment: {relative}")
        for path in build_artifacts:
            if digest(path) != snapshots[str(path)]["sha256"]:
                raise RuntimeError(f"Build artifact changed during experiment: {path}")
        manifest["status"] = "complete"
        manifest["finished_at"] = now()
        manifest["completed_runs"] = len(run_rows)
        manifest["measured_samples"] = len(raw_rows)
        dump(output / "manifest.json", manifest)
        print(f"Saved {len(raw_rows)} samples to {output}", flush=True)
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = str(error)
        manifest["finished_at"] = now()
        dump(output / "manifest.json", manifest)
        raise


if __name__ == "__main__":
    main()
