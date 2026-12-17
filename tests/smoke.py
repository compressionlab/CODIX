from pathlib import Path
import tempfile,random,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'benchmark'))
from experiments import Runner,MODES
from configurations import COMMON,NAMES,model_options
with tempfile.TemporaryDirectory() as d:
 p=Path(d);src=p/'fixture.seq';rng=random.Random(44);src.write_bytes(bytes(rng.choice(b'ACGT') for _ in range(2500)))
 for mix in ('conventional','neural'):
  r=Runner(ROOT/'CODIX',p/mix);r.common=COMMON[mix].copy()
  for phase in ('main','short'):
   for n in NAMES:r.measure(src,model_options(mix,n,phase),1,f'{phase}:{n}')
  r.measure(src,model_options(mix,'CMDISCR'),1,'resume')
 # Local characterization uses original conventional parameters, not the main benchmark ones.
 r=Runner(ROOT/'CODIX',p/'local');r.profile(src,'CMDIS',MODES['CMDIS'],100)
 print('PASS: 20 configuration round trips, cache reuse, original local profile.')
