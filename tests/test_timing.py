"""Check real CLI reports against raw samples, including warmup exclusion and fallback."""
import math
import re
import statistics
import subprocess
import sys

binary = sys.argv[1]


def run(*args, success=True):
    result = subprocess.run([binary, *args], text=True, capture_output=True, timeout=60)
    assert (result.returncode == 0) == success, (args, result.stdout, result.stderr)
    assert "Validation Error" not in result.stderr, result.stderr
    return result.stdout


def row(output, label):
    match = re.search(r"^  " + re.escape(label) + r"\s+([\d.]+(?:\s+[\d.]+){5})$", output, re.M)
    assert match, (label, output)
    return [float(value) for value in match.group(1).split()]


def check_summary(output, label, samples):
    actual = row(output, label)
    samples = sorted(samples)
    expected = [samples[0], statistics.median(samples), statistics.mean(samples), samples[-1],
                samples[math.ceil(0.95 * len(samples)) - 1], statistics.pstdev(samples)]
    for a, e in zip(actual, expected):
        # Raw samples and aggregate results are independently rounded to six decimals.
        assert math.isfinite(a) and a >= 0, (label, actual)
        assert abs(a - e) <= 0.000002, (label, actual, expected)


output = run("17", "19", "7", "--warmup", "2", "--iterations", "4", "--samples")
assert "PASS 17x7 * 7x19" in output
assert "Warmup: 2, measured iterations: 4" in output
assert "Input/zero-filled/output: 1024 / 1292 / 1292 bytes" in output
assert "launched invocations: 1024, useful outputs: 323" in output
samples = re.findall(r"^  \[(\d+)\] gpu=(\S+) submit=(\S+) wait=(\S+) submit\+wait=(\S+)$",
                     output, re.M)
assert [int(s[0]) for s in samples] == [0, 1, 2, 3], output
for _, _, submit, wait, total in samples:
    assert abs(float(total) - float(submit) - float(wait)) <= 0.000002
check_summary(output, "CPU queue submit", [float(s[2]) for s in samples])
check_summary(output, "CPU fence wait", [float(s[3]) for s in samples])
check_summary(output, "CPU submit + wait", [float(s[4]) for s in samples])
support = re.search(r"Timestamp valid bits: (\d+), period: ([\d.]+)", output)
assert support, output
supported = int(support.group(1)) > 0 and float(support.group(2)) > 0
assert all((s[1] != "n/a") == supported for s in samples), output
if all(s[1] != "n/a" for s in samples):
    check_summary(output, "GPU dispatch", [float(s[1]) for s in samples])
else:
    assert all(s[1] == "n/a" for s in samples)
    assert "GPU dispatch: n/a (queue timestamps unsupported)" in output

stage_names = ["Argument validation", "SPIR-V file read", "Buffer allocation + mapping",
               "Mapped writes + zero + flush", "Shader + layouts + pipeline", "Descriptor setup",
               "Commands + queries + fence", "Warmup loop (total)", "Measured loop (total)",
               "Mapped readback + invalidate", "Vulkan cleanup"]
stages = []
for name in stage_names + ["Dispatch call total"]:
    match = re.search(r"^  " + re.escape(name) + r"\s+([\d.]+) ms$", output, re.M)
    assert match, (name, output)
    stages.append(float(match.group(1)))
assert stages[-1] + 0.00002 >= sum(stages[:-1]), stages

fallback = run("2", "3", "4", "--warmup", "0", "--iterations", "1", "--samples", "--no-gpu-timing")
assert "PASS 2x4 * 4x3" in fallback
assert "GPU dispatch: n/a (disabled)" in fallback
assert "GFLOP/s" not in fallback
assert len(re.findall(r"^  \[\d+\]", fallback, re.M)) == 1
assert "gpu=n/a" in fallback
# A single sample must produce zero population standard deviation.
assert row(fallback, "CPU submit + wait")[-1] == 0

for args in [("--iterations", "0"), ("--warmup",), ("--iterations", "-1"),
             ("--warmup", "100000", "--iterations", "1"), ("--unknown",)]:
    run(*args, success=False)
print("Timing statistics, raw samples, fallback and argument checks passed")
