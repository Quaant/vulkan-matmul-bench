"""Check both GEMV orientations, partial groups, reduction tails and archive metadata."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

binary, archive_script = sys.argv[1:]
shapes = [(1,1,1), (1,1,65), (1,63,7), (1,64,64), (1,65,65),
          (1,2048,1024), (1,127,513), (7,1,1), (63,1,7), (64,1,64),
          (65,1,65), (127,1,513), (32,1,4097), (3,1,16385)]
with tempfile.TemporaryDirectory(prefix='gemv-check-') as tmp:
    tmp = Path(tmp)
    for shape in shapes:
        for kind, seed in [('pattern',0),('random',42),('random',2026)]:
            report = tmp/'gemv.json'
            args = [binary,*map(str,shape),'--kernel','gemv','--input',kind,
                    '--seed',str(seed),'--validation','--warmup','1','--iterations','2',
                    '--json',str(report)]
            p = subprocess.run(args,capture_output=True,text=True,timeout=25)
            assert p.returncode==0,(args,p.stdout,p.stderr)
            assert 'Validation Error' not in p.stderr,p.stderr
            r = json.loads(report.read_text());c=r['cases'][0]
            assert r['kernel']=='gemv' and c['correctness']['passed']
            assert c['local_size']==[64,1,1] and len(c['samples'])==2
            row_vector=shape[0]==1
            assert c['shader_variant']==('gemv' if row_vector else 'gemv_column')
            assert c['groups']==([(shape[1]+63)//64,1,1] if row_vector else [1,shape[0],1])
            assert c['output_tile']==([1,64] if row_vector else [1,1])
            assert c['shared_memory_bytes']==(0 if row_vector else 256)
            # Compare exactly the same inputs with the existing contiguous kernel.
            args[args.index('gemv')]='contiguous'
            p=subprocess.run(args,capture_output=True,text=True,timeout=25)
            assert p.returncode==0,(args,p.stdout,p.stderr)
            baseline=json.loads(report.read_text())['cases'][0]
            assert (c['a_fnv1a64'],c['b_fnv1a64'])==(baseline['a_fnv1a64'],baseline['b_fnv1a64'])
    for shape in [(2,2,7),(4,1024,1024)]:
        p=subprocess.run([binary,*map(str,shape),'--kernel','gemv'],capture_output=True,text=True,timeout=10)
        assert p.returncode!=0 and 'requires M=1 or N=1' in p.stderr
    p=subprocess.run([binary,'--kernel','gemv','--self-test','--input','random','--seed','42'],capture_output=True,text=True,timeout=25)
    assert p.returncode==0,(p.stdout,p.stderr)
    output=tmp/'archive'
    p=subprocess.run([sys.executable,archive_script,'--binary',binary,'--output',str(output),
                      '--kernels','naive','tiled','gemv','--shape','1,65,31','--shape','65,1,31',
                      '--timing','host','--warmup','1','--iterations','2','--rounds','1'],capture_output=True,text=True,timeout=60)
    assert p.returncode==0,(p.stdout,p.stderr)
    manifest=json.loads((output/'manifest.json').read_text())
    assert manifest['status']=='complete' and manifest['completed_runs']==12
    assert manifest['measurement']=='submit_wait_ms'
    assert 'gemv/gemv' in manifest['kernel_layouts'] and 'gemv/gemv_column' in manifest['kernel_layouts']
    for name in ['gemv.spv','gemv_column.spv']:
        artifact=output/'artifacts'/name
        assert hashlib.sha256(artifact.read_bytes()).hexdigest()==manifest['shader_sha256'][name]
    rows=list(csv.DictReader((output/'summary.csv').open()))
    for row in rows:
        if row['kernel']!='gemv': continue
        baseline=next(r for r in rows if r['kernel']=='tiled' and all(r[k]==row[k] for k in ['m','n','k','input','seed']))
        assert abs(float(row['speedup_vs_tiled'])-float(baseline['median_ms'])/float(row['median_ms']))<1e-10
print('GEMV: 42 vector cases, matching contiguous inputs, invalid shapes, self-test and mixed-orientation archive passed')
