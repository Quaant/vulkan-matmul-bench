"""Check optimized addressing, unchecked-path selection and all matrix edges on Vulkan."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

binary = sys.argv[1]
shapes = [(1,1,1), (1,65,31), (2,63,17), (3,64,16), (4,1024,65),
          (5,67,33), (7,9,15), (8,8,16), (9,17,17), (15,17,15),
          (16,16,16), (16,32,32), (17,35,17), (31,33,32),
          (32,16,48), (32,17,33), (65,33,63), (127,259,513), (512,512,512)]
with tempfile.TemporaryDirectory(prefix='matmul-optimized-') as tmp:
    for i, shape in enumerate(shapes):
        inputs = set()
        for kernel in ['tiled', 'tiled_register', 'tiled_fast', 'narrow']:
            path = Path(tmp) / f'{i}-{kernel}.json'
            args = [binary, *map(str,shape), '--kernel',kernel, '--input','random',
                    '--seed',str(42 if i % 2 == 0 else 2026), '--json',str(path)]
            if i < 6: args.append('--validation')
            p = subprocess.run(args,capture_output=True,text=True,timeout=40)
            assert p.returncode == 0,(args,p.stdout,p.stderr)
            # Runtime enables the Khronos validation layer when requested.
            assert 'Validation Error' not in p.stderr,(args,p.stderr)
            r=json.loads(path.read_text());c=r['cases'][0]
            assert r['kernel']==kernel and c['correctness']['passed']
            inputs.add((c['a_fnv1a64'],c['b_fnv1a64']))
            rows,cols=(4,64) if kernel=='narrow' else (16,16)
            assert c['groups']==[(shape[1]+cols-1)//cols,(shape[0]+rows-1)//rows,1]
            assert c['output_tile']==[rows,cols]
            assert c['local_size']==({'tiled':[16,16,1],'narrow':[64,1,1]}.get(kernel,[8,8,1]))
            if kernel=='tiled_fast':
                full=all(x%16==0 for x in shape)
                assert c['shader_variant']==('matmul_tiled_full' if full else 'matmul_tiled_register')
        assert len(inputs)==1
print(f'Optimized kernels: {len(shapes)*4} cases passed CPU FP64 reference, dispatch/metadata and edge checks')
