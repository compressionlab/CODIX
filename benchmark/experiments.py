#!/usr/bin/env python3
"""Controlled experiments, actual encoded streams, resumable per repetition."""
from __future__ import annotations
import csv, filecmp, hashlib, json, os, shlex, statistics, subprocess, tempfile, time
from pathlib import Path
from datasets import sha256, write_json, write_tsv, MAX_BASES

CM = shlex.split('-cm 1:4:0.90 -cm 4:12:0.93 -cm 8:32:0.96 -tcm 4:12:0.90:1 -tcm 8:32:0.92:2')
BASE = dict(D=256,alpha=0.10,eta=0.95,gamma=0.90)

def distance(order=None,**params):
 cfg={**BASE,**params};spec=':'.join(str(cfg[k]) for k in ('D','alpha','eta','gamma'))
 return [x for q in ([order] if order else [1,2,3]) for x in (f'-dm{q}',spec)]

DIS=distance()
MODES={'CM':CM,'DM1':distance(1),'DM2':distance(2),'DM3':distance(3),'DIS':DIS,'CMDM1':CM+distance(1),'CMDM1CR':CM+distance(1)+['--dm-specialists','4'],'CMDIS':CM+DIS,'CMDISCR':CM+DIS+['--dm-specialists','4']}

def digest_obj(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()

class Runner:
 def __init__(self, exe, root, cache_mb=128):
  self.exe=str(Path(exe).resolve());self.binary_sha=sha256(self.exe);self.root=Path(root)
  self.common=['-lr','0','--hash-cache-mb',str(cache_mb),'--hash-cache-ways','4']
  for name in ('Cache','Logs','Profiles','Work'):(self.root/name).mkdir(parents=True,exist_ok=True)
  self.digests={};self.bases={}
 def source(self,src):
  src=Path(src).resolve();n=src.stat().st_size
  if not 0<n<MAX_BASES:raise ValueError(f'Input must be nonempty and below 200 MB; no truncation: {src}')
  stamp=(str(src),n,src.stat().st_mtime_ns)
  if stamp not in self.digests:self.digests[stamp]=sha256(src)
  return src,n,self.digests[stamp]
 def command(self,args,log,timing=None):
  cmd=[self.exe,*map(str,args)]
  if timing is not None:cmd=['/usr/bin/time','-f','%M','-o',str(timing),*cmd]
  start=time.perf_counter()
  with log.open('wb') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
  elapsed=time.perf_counter()-start
  if r.returncode:raise RuntimeError(f'Command failed ({r.returncode}): {shlex.join(cmd)}; see {log}\n{log.read_text(errors="replace")[-1600:]}')
  return elapsed, (int(timing.read_text().strip())/1024 if timing is not None else None)
 def measure(self,src,opts,rep,tag):
  src,n,sha=self.source(src);key=digest_obj(['roundtrip-v2',self.binary_sha,sha,self.common,opts,rep])
  cache=self.root/'Cache'/f'{key}.json'
  if cache.exists():
   try:
    r=json.loads(cache.read_text())
    if r['verified'] and r['input_sha256']==sha and r['options']==opts:
     print(f'  RESUME verified | {tag} | {src.name} | repetition {rep}',flush=True)
     return r
   except (ValueError,KeyError,OSError):pass
  t=self.root/'Work'/key;t.mkdir(exist_ok=True)
  arc=t/'compressed.cd';dec=t/'decoded.seq';tm=t/'rss.txt';base=self.root/'Logs'/key
  checkpoint=t/'encoded.json';decoded=t/'decoded.json'
  def load_stage(path,artifact):
   try:
    r=json.loads(path.read_text())
    if artifact.stat().st_size==r['size'] and sha256(artifact)==r['sha256']:return r
   except (ValueError,KeyError,OSError):pass
   return None
  encstage=load_stage(checkpoint,arc)
  if encstage is None:
   for f in (arc,dec,checkpoint,decoded):f.unlink(missing_ok=True)
   print(f'  {tag} | {src.name} | repetition {rep}',flush=True)
   enc,rss=self.command([*self.common,*opts,'-o',arc,src],base.with_suffix('.enc.log'),tm)
   encstage=dict(size=arc.stat().st_size,sha256=sha256(arc),seconds=enc,rss=rss)
   write_json(checkpoint,encstage)
  else:print(f'  RESUME encoded | {tag} | {src.name} | repetition {rep}',flush=True)
  decstage=load_stage(decoded,dec)
  if decstage is None:
   dec.unlink(missing_ok=True);decoded.unlink(missing_ok=True)
   dt,drss=self.command(['-d','-o',dec,arc],base.with_suffix('.dec.log'),tm)
   decstage=dict(size=dec.stat().st_size,sha256=sha256(dec),seconds=dt,rss=drss)
   write_json(decoded,decstage)
  if decstage['sha256']!=sha or not filecmp.cmp(src,dec,shallow=False):
   import shutil
   shutil.rmtree(t)
   raise RuntimeError(f'Lossless verification failed: {src}, {tag}')
  result=dict(input_bytes=n,input_sha256=sha,compressed_bytes=encstage['size'],compressed_sha256=encstage['sha256'],compression_s=encstage['seconds'],decompression_s=decstage['seconds'],compression_peak_RSS_MiB=encstage['rss'],decompression_peak_RSS_MiB=decstage['rss'],verified=True,options=opts,command=shlex.join([self.exe,*self.common,*opts,'-o','<archive>',str(src)]))
  write_json(cache,result)
  import shutil
  shutil.rmtree(t)
  return result
 def aggregate(self,rec,name,opts,repeat):
  runs=[self.measure(rec['path'],opts,i+1,name) for i in range(repeat)]
  if len({(r['compressed_bytes'],r['compressed_sha256']) for r in runs})!=1:raise RuntimeError(f'Non-deterministic compressed stream: {rec["name"]} {name}')
  r=runs[0];return dict(sequence=rec['name'],label=rec['label'],accession=rec['accession'],configuration=name,input_bytes=r['input_bytes'],compressed_bytes=r['compressed_bytes'],bits_per_base=8*r['compressed_bytes']/r['input_bytes'],compression_s_median=statistics.median(v['compression_s'] for v in runs),decompression_s_median=statistics.median(v['decompression_s'] for v in runs),compression_peak_RSS_MiB_max=max(v['compression_peak_RSS_MiB'] for v in runs),decompression_peak_RSS_MiB_max=max(v['decompression_peak_RSS_MiB'] for v in runs),repetitions=repeat,sha256=r['input_sha256'],compressed_sha256=r['compressed_sha256'],lossless='PASS',command=r['command'])
 def profile(self,src,name,opts,window):
  src,n,sha=self.source(src);key=digest_obj(['profile-v2',self.binary_sha,sha,self.common,opts,window])
  out=self.root/'Profiles'/f'{src.stem}.{name}.tsv';meta=out.with_suffix('.json')
  if out.exists() and meta.exists():
   m=json.loads(meta.read_text())
   if m['key']==key and m['sha256']==sha256(out):return out
  print(f'  PROFILE | {src.name} | {name}',flush=True)
  with tempfile.TemporaryDirectory(prefix='profile-',dir=self.root/'Work') as d:
   d=Path(d);tsv=d/'profile.tsv';arc=d/'profile.cd';decoded=d/'decoded.seq'
   self.command([*self.common,*opts,'--profile',tsv,'--profile-window',str(window),'-o',arc,src],self.root/'Logs'/f'{key}.profile.log')
   self.command(['-d','-o',decoded,arc],self.root/'Logs'/f'{key}.profile.dec.log')
   if not filecmp.cmp(src,decoded,shallow=False):raise RuntimeError('Profile run failed lossless check')
   # Validate continuous, exact 0-based half-open coordinates and finite ALL.
   import math
   stop=0
   with tsv.open() as f:
    for r in csv.DictReader(f,delimiter='\t'):
     a,b=int(r['start']),int(r['end']);v=float(r['ALL'])
     if a!=stop or b!=min(a+window,n) or not math.isfinite(v):raise RuntimeError(f'Invalid profile: {src} {a}:{b}')
     stop=b
   if stop!=n:raise RuntimeError('Incomplete profile')
   tsv.replace(out)
  write_json(meta,{'key':key,'sha256':sha256(out),'command':shlex.join([self.exe,*self.common,*opts,'--profile-window',str(window),str(src)])});return out
