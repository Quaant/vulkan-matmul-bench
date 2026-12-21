"""Exercise every tile edge and multi-tile K with deterministic nontrivial values."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

binary = sys.argv[1]
shapes = [(1, 1, 1), (1, 65, 31), (15, 17, 15), (16, 16, 16),
          (17, 35, 17), (31, 33, 32), (32, 17, 33), (65, 33, 63)]
with tempfile.TemporaryDirectory(prefix='tiled-check-') as tmp:
    for shape in shapes:
        reports = []
        for kernel in ['contiguous', 'tiled']:
            path = Path(tmp) / f'{kernel}-{shape[0]}-{shape[1]}-{shape[2]}.json'
            p = subprocess.run([binary, *map(str, shape), '--kernel', kernel, '--input', 'random',
                                '--seed', '42', '--warmup', '1', '--iterations', '2',
                                '--json', str(path)], text=True, capture_output=True, timeout=20)
            assert p.returncode == 0, (shape, kernel, p.stdout, p.stderr)
            r = json.loads(path.read_text())
            c = r['cases'][0]
            assert r['kernel'] == kernel and c['correctness']['passed']
            assert c['groups'] == [(shape[1] + 15) // 16, (shape[0] + 15) // 16, 1]
            assert len(c['samples']) == 2
            reports.append(c)
        assert reports[0]['a_fnv1a64'] == reports[1]['a_fnv1a64']
        assert reports[0]['b_fnv1a64'] == reports[1]['b_fnv1a64']
print('Tiled correctness: below/on/above tile boundaries, partial rows and multi-tile K passed')
