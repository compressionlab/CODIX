"""Check that every archived command uses the declared fixed paper configuration."""
import csv, shlex, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'benchmark'))
from configurations import command_options, NAMES
manifest={r['sequence']:r for r in csv.DictReader((ROOT/'benchmark/dataset.tsv').open(),delimiter='\t')}
for mixing in ('conventional','neural'):
    seen=set()
    with (ROOT/f'benchmark/reference/{mixing}.tsv').open() as f:
        for row in csv.DictReader(f,delimiter='\t'):
            name=row['configuration'].removesuffix('NN')
            record=manifest[row['sequence']]
            phase='main' if int(record['symbols'])>=100000 else 'short'
            assert row['phase']==phase and int(row['input_bytes'])==int(record['symbols'])
            assert row['lossless']=='PASS'
            cmd=shlex.split(row['command'])
            assert cmd[1:cmd.index('-o')]==command_options(mixing,name,phase)
            assert (row['sequence'],name) not in seen
            seen.add((row['sequence'],name))
    assert seen=={(sequence,name) for sequence in manifest for name in NAMES}
print('PASS: all 570 archived commands, modes, lengths and phase-specific configurations.')
