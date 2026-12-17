#!/usr/bin/env python3
"""Reproduce only the compression and local-profile experiments in the CODIX paper."""
import argparse,csv,platform,sys,subprocess,fcntl,os
from pathlib import Path
import datasets,experiments
from datasets import download_record,real_annotations,write_tsv,write_json,sha256
from experiments import Runner,MODES
HERE=Path(__file__).resolve().parent
from configurations import COMMON, NEURAL, NAMES, model_options

def provenance(runner, path, extra):
 import json
 cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'unknown')
 ram=next((x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemTotal:')),'unknown')
 build=HERE.parent/'build-info.txt'
 stamp=dict(binary_sha256=runner.binary_sha,common=runner.common,platform=platform.platform(),cpu=cpu,ram=ram,python=sys.version,build=build.read_text() if build.exists() and Path(runner.exe)==HERE.parent/'CODIX' else None,script_sha256={f:sha256(HERE/f) for f in ('dataset.tsv','datasets.py','experiments.py','patterns.py','run.py','configurations.py')},**extra)
 if path.exists() and json.loads(path.read_text())!=stamp:raise RuntimeError('Machine or settings changed; use a different --work')
 write_json(path,stamp)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('task',choices=['compression','profiles','all','download','synthetic']);p.add_argument('--work',type=Path,default=HERE.parent/'work');p.add_argument('--exe',type=Path,default=HERE.parent/'CODIX');p.add_argument('--subset',choices=['all','main','short'],default='all');p.add_argument('--mixing',choices=['both','conventional','neural'],default='both');p.add_argument('--dataset-dir',type=Path,help='Use local normalized .seq files for compression instead of downloading; manifest hashes are still mandatory');a=p.parse_args()
 root=a.work.resolve();root.mkdir(parents=True,exist_ok=True);lock=(root/'.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 ds=root/'dataset';datasets.MAX_BASES=experiments.MAX_BASES=30_000_000
 records=list(csv.DictReader((HERE/'dataset.tsv').open(),delimiter='\t'));records=[r for r in records if a.subset=='all' or (int(r['symbols'])>=100000)==(a.subset=='main')]
 if a.task!='download' and not a.exe.is_file():p.error('Run make first')
 if a.task in ('compression','all','download'):
  for x in records:
   if a.dataset_dir:
    path=(a.dataset_dir/(x['sequence']+'.seq')).resolve()
    m=dict(name=x['sequence'],label=x['sequence'],accession=x['accession'],canonical_bases=path.stat().st_size,path=str(path))
   else:
    m=download_record(ds,(x['sequence'],x['sequence'],x['accession'],'paper'));m['path']=str(ds/(x['sequence']+'.seq'))
   if int(m['canonical_bases'])!=int(x['symbols']) or sha256(m['path'])!=x['sha256']:raise RuntimeError('Reference mismatch: '+x['sequence'])
   if a.task=='download':continue
   for mixing in (['conventional','neural'] if a.mixing=='both' else [a.mixing]):
    out=root/mixing;runner=Runner(a.exe,out,128)
    runner.common=COMMON[mixing].copy()
    phase='main' if int(x['symbols'])>=100000 else 'short'
    provenance(runner,out/'provenance.json',{'models':{p:{n:model_options(mixing,n,p) for n in NAMES} for p in ('main','short')}})
    f=out/'AllResults.tsv';rows=list(csv.DictReader(f.open(),delimiter='\t')) if f.exists() else []
    for name in NAMES:
     mode=name+('NN' if mixing=='neural' else '');r=runner.aggregate(m,mode,model_options(mixing,name,phase),1);r['kind']=x['kind'];r['phase']=phase;rows=[v for v in rows if (v['sequence'],v['configuration'])!=(r['sequence'],r['configuration'])]+[r];write_tsv(f,rows)
 if a.task in ('profiles','all','synthetic'):
  from patterns import run_patterns,TUNE_SEEDS,TEST_SEEDS
  from profile_figure import pattern_figures
  m=ann=None
  if a.task!='synthetic':
   m=download_record(ds,('Yeast_chrIV','S. cerevisiae chr. IV','NC_001136.10','profiles'));m['path']=str(ds/'Yeast_chrIV.seq');ann=real_annotations(ds,[m])
  out=root/('synthetic-only' if a.task=='synthetic' else 'local');runner=Runner(a.exe,out,128)
  provenance(runner,out/'provenance.json',{'models':{n:MODES[n] for n in ('CM','DM1','DM2','DM3','DIS','CMDIS')},'tune_seeds':TUNE_SEEDS,'test_seeds':TEST_SEEDS,'window':100,'real_input_sha256':m['sha256'] if m else None,'annotation_sha256':sha256(ann) if ann else None})
  metrics,samples,curves=run_patterns(runner,root/'synthetic',out,m,ann)
  pattern_figures(samples,curves,metrics,out,out,False)
  print((out/'PatternMetrics.tsv').read_text(),end='')
if __name__=='__main__':main()
