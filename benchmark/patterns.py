#!/usr/bin/env python3
"""Synthetic recurrence benchmark and held-out window-level localization."""
from __future__ import annotations
import bisect,csv,math,random,statistics
from collections import Counter,defaultdict
from pathlib import Path
from datasets import write_tsv
from experiments import MODES

CASES=[('A_regular',b'A',12,'regular'),('CG_regular',b'CG',20,'regular'),('ATG_regular',b'ATG',30,'regular'),('CG_drift',b'CG',24,'drift'),('ATG_bimodal',b'ATG',30,'bimodal'),('CG_jitter',b'CG',20,'jitter'),('ATG_break',b'ATG',24,'break')]
TUNE_SEEDS=[41,42,43];TEST_SEEDS=[101,102,103,104,105]

def read_tsv(p):
 with Path(p).open() as f:return list(csv.DictReader(f,delimiter='\t'))

def kmer_counts(s,k):return Counter(s[i:i+k] for i in range(len(s)-k+1))
def shuffle_matched(s,k,rng):
 if k==1:
  a=list(s);rng.shuffle(a);t=bytes(a)
 else:
  # Random Eulerian trail in the original (k-1)-mer multigraph.
  edges=defaultdict(list)
  for i in range(len(s)-k+1):edges[s[i:i+k-1]].append(s[i+1:i+k])
  for v in edges.values():rng.shuffle(v)
  stack=[s[:k-1]];trail=[]
  while stack:
   v=stack[-1]
   if edges[v]:stack.append(edges[v].pop())
   else:trail.append(stack.pop())
  trail.reverse();t=trail[0]+bytes(v[-1] for v in trail[1:])
 assert len(t)==len(s)
 for q in range(1,k+1):assert kmer_counts(s,q)==kmer_counts(t,q),('unmatched k-mer counts',k,q)
 return t

def background(n,motif,rng):
 s=bytearray();k=len(motif)
 for _ in range(n):
  eligible=[a for a in b'ACGT' if not (a==motif[-1] and (k==1 or (len(s)>=k-1 and s[-k+1:]==motif[:-1])))]
  s.append(rng.choice(eligible))
 return s

def recurrent(n,motif,period,kind,rng):
 s=background(n,motif,rng);q=len(motif);p=period//2;starts=[];i=0
 while p+q<=n:
  starts.append(p)
  if kind=='drift':gap=round(period*(0.6+0.9*p/n))
  elif kind=='bimodal':gap=rng.choice([period//2,period*2])
  elif kind=='jitter':gap=period+rng.randint(-period//4,period//4)
  else:gap=period
  p+=max(q+2,gap);i+=1
 anomaly=(-1,-1)
 if kind=='break':
  a,b=n*2//5,n*3//5;anomaly=(a,b)
  inside=[p for p in starts if a<=p<b]
  # Relocate the same number of implants within the interval, without overlap.
  outside=[p for p in starts if p<a or p>=b];candidates=list(range(a+q,b-q));rng.shuffle(candidates);relocated=[]
  for p in candidates:
   if all(abs(p-x)>=q for x in relocated) and all(abs(p-x)>=q for x in outside):relocated.append(p)
   if len(relocated)==len(inside):break
  assert len(relocated)==len(inside)
  starts=sorted(outside+relocated)
 for p in starts:s[p:p+q]=motif
 return bytes(s),set(starts),anomaly

def generate(root,seed,n=6000):
 root=Path(root);root.mkdir(parents=True,exist_ok=True);rng=random.Random(seed)
 blocks=[]
 for name,motif,period,kind in CASES:
  s,implanted,anomaly=recurrent(n,motif,period,kind,rng)
  blocks.append((name,'structured',motif,s,implanted,anomaly))
  blocks.append((name+'_matched','matched',motif,shuffle_matched(s,len(motif),rng),set(),(-1,-1)))
 for name,weights in [('uniform',[1,1,1,1]),('GC_rich',[1,4,4,1])]:
  s=bytes(rng.choices(b'ACGT',weights=weights,k=n));blocks.append((name,'background',b'',s,set(),(-1,-1)))
 s=bytearray([rng.choice(b'ACGT')]);
 for _ in range(n-1):s.append(s[-1] if rng.random()<0.7 else rng.choice(b'ACGT'))
 blocks.append(('Markov','background',b'',bytes(s),set(),(-1,-1)))
 rng.shuffle(blocks);seq=bytearray();regions=[];occ=[]
 for name,kind,motif,s,implanted,anomaly in blocks:
  start=len(seq);seq.extend(s);a,b=anomaly
  regions.append(dict(region=name,kind=kind,motif=motif.decode(),start=start,end=len(seq),anomaly_start=start+a if a>=0 else -1,anomaly_end=start+b if b>=0 else -1))
  prev=None
  if motif:
   for pos in range(len(s)-len(motif)+1):
    if s[pos:pos+len(motif)]==motif:
     occ.append(dict(region=name,motif=motif.decode(),start=start+pos,end=start+pos+len(motif),recurrence_distance='' if prev is None else pos-prev,implanted=int(pos in implanted)))
     prev=pos
 path=root/f'Synthetic_{seed}.seq';payload=bytes(seq)
 if not path.exists() or path.read_bytes()!=payload:path.write_bytes(payload)
 write_tsv(root/f'Synthetic_{seed}.regions.tsv',regions);write_tsv(root/f'Synthetic_{seed}.occurrences.tsv',occ)
 return path,regions

def profiles(runner,src,window):
 # Independent causal family-only profiles: do not infer them from mixed subrows.
 names=['CM','DM1','DM2','DM3','DIS','CMDIS'];tables={}
 for name in names:tables[name]=read_tsv(runner.profile(src,name,MODES[name],window))
 if len({len(v) for v in tables.values()})!=1:raise RuntimeError('Profile lengths differ')
 rows=[]
 for i,base in enumerate(tables['CM']):
  a,b=int(base['start']),int(base['end']);row={'start':a,'end':b}
  for name in names:
   r=tables[name][i]
   if (int(r['start']),int(r['end']))!=(a,b):raise RuntimeError('Unaligned profiles')
   row[name]=float(r['ALL'])
  for name in names[1:]:row['delta_'+name]=row['CM']-row[name]
  rows.append(row)
 write_tsv(runner.root/'Profiles'/f'{src.stem}.combined.tsv',rows);return rows

def labeled_synthetic(rows,regions,window,seed,split):
 labeled=[];anomaly=[];starts=[r['start'] for r in regions]
 for row in rows:
  a,b=row['start'],row['end'];r=regions[bisect.bisect_right(starts,a)-1]
  # Exclude two windows of causal adaptation at the beginning of each block.
  if a<r['start']+2*window or b>r['end'] or b-a!=window:continue
  aa,ab=r['anomaly_start'],r['anomaly_end'];inter=aa>=0 and a<ab and b>aa
  sample=dict(seed=seed,split=split,region=r['region'],kind=r['kind'],**row)
  # Primary recurrence task: structured versus its composition/word-matched controls.
  if r['kind'] in ('structured','matched') and not inter:
   labeled.append(dict(**sample,label=int(r['kind']=='structured')))
  if aa>=0 and (not inter or (a>=aa and b<=ab)):
   anomaly.append(dict(**sample,label=int(inter)))
 return labeled,anomaly

def merge_intervals(v):
 out=[]
 for a,b in sorted(v):
  if not out or a>out[-1][1]:out.append([a,b])
  else:out[-1][1]=max(out[-1][1],b)
 return out

def labeled_real(rows,regions,window):
 regions=merge_intervals(regions);out=[];j=0
 for row in rows:
  a,b=row['start'],row['end']
  if a<2*window or b-a!=window:continue
  while j<len(regions) and regions[j][1]<=a:j+=1
  k=j;overlap=0
  while k<len(regions) and regions[k][0]<b:
   overlap+=max(0,min(b,regions[k][1])-max(a,regions[k][0]));k+=1
  # A positive contains >=50% annotated repeat bases; partial (<50%) excluded.
  if 0<2*overlap<b-a:continue
  out.append(dict(**row,label=int(overlap>0),overlap_bases=overlap))
 return out

def curve(rows,score):
 data=sorted(((float(r[score]),int(r['label'])) for r in rows),reverse=True)
 p=sum(y for x,y in data);n=len(data)-p
 if not p or not n:return [],p,n
 out=[];tp=fp=0;i=0
 while i<len(data):
  x=data[i][0]
  while i<len(data) and data[i][0]==x:
   if data[i][1]:tp+=1
   else:fp+=1
   i+=1
  pr=tp/(tp+fp);rec=tp/p;fpr=fp/n;f1=2*tp/(p+tp+fp)
  out.append(dict(threshold=x,precision=pr,recall=rec,fpr=fpr,F1=f1))
 return out,p,n

def choose_threshold(rows,score):
 c,p,n=curve(rows,score)
 if not c:raise RuntimeError(f'Tuning labels lack both classes for {score}')
 return max(c,key=lambda x:(x['F1'],x['threshold']))['threshold']

def metrics(rows,score,threshold):
 c,p,n=curve(rows,score);ap=auc=math.nan
 if c:
  ap=auc=0.;last_r=last_f=0.
  for r in c:
   ap+=(r['recall']-last_r)*r['precision']
   auc+=(r['fpr']-last_f)*(r['recall']+last_r)/2
   last_r,last_f=r['recall'],r['fpr']
 tp=fp=fn=tn=0;intersection=union=0
 for r in rows:
  truth=int(r['label']);pred=int(r[score]>=threshold);size=int(r['end'])-int(r['start'])
  tp+=truth*pred;fp+=(1-truth)*pred;fn+=truth*(1-pred);tn+=(1-truth)*(1-pred)
  intersection+=size*truth*pred;union+=size*max(truth,pred)
 return dict(score=score,threshold=threshold,n_windows=len(rows),positives=p,negatives=n,average_precision=ap,AUROC=auc,precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/p if p else math.nan,F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else math.nan,IoU=intersection/union if union else math.nan,TP=tp,FP=fp,FN=fn,TN=tn)

def run_patterns(runner,dataset,root,real_record=None,annotation=None):
 """Published local experiments, using only the reported scores and fixed seeds."""
 tune=[];test=[];atune=[];atest=[];samples={}
 window=100
 seeds=[(s,'tune') for s in TUNE_SEEDS]+[(s,'test') for s in TEST_SEEDS]
 for seed,split in seeds:
  src,regions=generate(dataset,seed,6000);rows=profiles(runner,src,window)
  l,an=labeled_synthetic(rows,regions,window,seed,split)
  (tune if split=='tune' else test).extend(l);(atune if split=='tune' else atest).extend(an)
  if seed==TEST_SEEDS[0]:samples['synthetic']=(rows,regions)
 write_tsv(root/'Synthetic_windows.tsv',tune+test);write_tsv(root/'Anomaly_windows.tsv',atune+atest)
 # Tune on the original synthetic split; evaluate independently.
 score='delta_CMDIS';th=choose_threshold(tune,score)
 tasks=[('synthetic_test',test,score,th)]
 if real_record is not None:
  realrows=profiles(runner,Path(real_record['path']),window)
  regs=[(int(r['start']),int(r['end'])) for r in read_tsv(annotation)]
  real=labeled_real(realrows,regs,window);write_tsv(root/'Real_windows.tsv',real)
  samples['real']=(realrows,regs)
  tasks.append(('annotated_yeast',real,score,th))
 tasks.append(('anomaly_test',atest,'DIS',choose_threshold(atune,'DIS')))
 results=[];curves={}
 for split,data,score,th in tasks:
  m=metrics(data,score,th);m.update(dataset=split);results.append(m)
  curves[(split,score)]=curve(data,score)[0]
 write_tsv(root/'PatternMetrics.tsv',results)
 return results,samples,curves
