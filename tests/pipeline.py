"""Small offline integration test of the runner; not a scientific experiment."""
import csv, hashlib, random, shutil, subprocess, sys, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as temp:
    p=Path(temp);scripts=p/'benchmark';scripts.mkdir();dataset=p/'dataset';dataset.mkdir()
    for f in (ROOT/'benchmark').glob('*.py'):shutil.copy2(f,scripts/f.name)
    rng=random.Random(44);rows=[]
    for name,n in [('fixture_short',2500),('fixture_main',100001)]:
        data=bytes(rng.choice(b'ACGT') for _ in range(n));(dataset/f'{name}.seq').write_bytes(data)
        rows.append(dict(sequence=name,accession='fixture',kind='DNA',symbols=n,sha256=hashlib.sha256(data).hexdigest()))
    with (scripts/'dataset.tsv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],delimiter='\t');writer.writeheader();writer.writerows(rows)
    base=[sys.executable,str(scripts/'run.py'),'compression','--exe',str(ROOT/'CODIX'),'--work',str(p/'work'),'--dataset-dir',str(dataset)]
    for phase in ('main','short','main'):
        subprocess.run(base+['--subset',phase],check=True)
    for mix in ('conventional','neural'):
        result=list(csv.DictReader((p/'work'/mix/'AllResults.tsv').open(),delimiter='\t'))
        assert len(result)==10 and {r['phase'] for r in result}=={'main','short'} and all(r['lossless']=='PASS' for r in result)
        assert len({(r['sequence'],r['configuration']) for r in result})==10
print('PASS: local-input runner, both phases, both mixers, provenance, restart and output tables.')
