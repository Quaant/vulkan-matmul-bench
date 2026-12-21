"""End-to-end check of archive counts, pooled medians and comparison ratios."""
import csv
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

binary, script = sys.argv[1:]
with tempfile.TemporaryDirectory(prefix='matmul-archive-') as tmp:
    output = Path(tmp) / 'experiment'
    command = [sys.executable, script, '--binary', binary, '--output', str(output),
               '--kernels', 'naive', 'contiguous', 'tiled', '--shape', '17,35,7', '--warmup', '1', '--iterations', '2', '--rounds', '1']
    result = subprocess.run(command, text=True, capture_output=True, timeout=90)
    assert result.returncode == 0, (result.stdout, result.stderr)
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['status'] == 'complete'
    assert manifest['completed_runs'] == 6 and manifest['measured_samples'] == 12
    with (output / 'samples.csv').open() as file:
        samples = list(csv.DictReader(file))
    with (output / 'summary.csv').open() as file:
        summary = list(csv.DictReader(file))
    assert len(samples) == 12 and len(summary) == 6
    for data in ['pattern', 'random']:
        group = [r for r in summary if r['input'] == data]
        for row in group:
            values = [float(s['gpu_ms']) for s in samples
                      if s['input'] == data and s['kernel'] == row['kernel'] and s['gpu_ms']]
            if values:
                assert float(row['median_ms']) == statistics.median(values)
        baseline = next(r for r in group if r['kernel'] == 'naive')
        optimized = next(r for r in group if r['kernel'] == 'contiguous')
        if baseline['median_ms'] and optimized['median_ms'] and float(optimized['median_ms']) > 0:
            assert abs(float(optimized['speedup_vs_naive']) -
                       float(baseline['median_ms']) / float(optimized['median_ms'])) < 1e-12
        tiled = next(r for r in group if r['kernel'] == 'tiled')
        if optimized['median_ms'] and tiled['median_ms'] and float(tiled['median_ms']) > 0:
            assert abs(float(tiled['speedup_vs_contiguous']) -
                       float(optimized['median_ms']) / float(tiled['median_ms'])) < 1e-12
    assert (output / 'OBSERVATIONS.md').is_file()
    assert (output / 'artifacts/matmul.spv').is_file()
    assert (output / 'artifacts/matmul_contiguous.spv').is_file()
    assert (output / 'artifacts/matmul_tiled.spv').is_file()
    # Existing archives must be preserved rather than overwritten.
    before = (output / 'manifest.json').read_bytes()
    assert subprocess.run(command, capture_output=True, timeout=10).returncode != 0
    assert (output / 'manifest.json').read_bytes() == before
print('Comparison archive, statistics, input pairing and overwrite protection passed')
