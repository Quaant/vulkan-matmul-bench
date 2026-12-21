"""Check shader axis selection, deterministic inputs and unrounded JSON samples."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

binary = sys.argv[1]
with tempfile.TemporaryDirectory(prefix='matmul-export-') as tmp:
    def run(kernel, data='pattern', seed=0, shape=(17, 35, 7), extra=()):
        path = Path(tmp) / f'{kernel}-{data}-{seed}-{len(list(Path(tmp).iterdir()))}.json'
        p = subprocess.run([binary, *map(str, shape), '--kernel', kernel, '--input', data,
                            '--seed', str(seed), '--warmup', '1', '--iterations', '2',
                            '--json', str(path), *extra], text=True, capture_output=True, timeout=60)
        assert p.returncode == 0, (p.stdout, p.stderr)
        result = json.loads(path.read_text())
        assert result['schema_version'] == 1 and result['kernel'] == kernel
        c = result['cases'][0]
        assert c['correctness']['passed']
        assert len(c['samples']) == 2
        assert [s['index'] for s in c['samples']] == [0, 1]
        assert c['local_size'] == [16, 16, 1]
        assert all(len(c[name]) == 16 for name in ['a_fnv1a64', 'b_fnv1a64', 'c_fnv1a64'])
        assert result['options']['warmup'] == 1 and result['options']['iterations'] == 2
        return result

    for data, seed in [('pattern', 0), ('random', 42)]:
        naive = run('naive', data, seed)['cases'][0]
        contiguous = run('contiguous', data, seed)['cases'][0]
        assert naive['groups'] == [2, 3, 1]
        assert contiguous['groups'] == [3, 2, 1]
        assert naive['a_fnv1a64'] == contiguous['a_fnv1a64']
        assert naive['b_fnv1a64'] == contiguous['b_fnv1a64']
    first = run('contiguous', 'random', 42)['cases'][0]
    repeat = run('contiguous', 'random', 42)['cases'][0]
    changed = run('contiguous', 'random', 43)['cases'][0]
    for name in ['a_fnv1a64', 'b_fnv1a64', 'c_fnv1a64']:
        assert first[name] == repeat[name]
    assert first['a_fnv1a64'] != changed['a_fnv1a64']
    fallback = run('contiguous', extra=['--no-gpu-timing'])
    assert all(s['gpu_ms'] is None for s in fallback['cases'][0]['samples'])
    # One row: ensure swapped dispatch dimensions still cover all N columns.
    run('contiguous', 'random', 7, shape=(1, 65, 31))
    for args in [('--kernel', 'bad'), ('--input', 'bad'), ('--input', 'pattern', '--seed', '42')]:
        assert subprocess.run([binary, *args], capture_output=True).returncode != 0
print('Kernel selection, rectangular/tail shapes, data identity and JSON checks passed')
