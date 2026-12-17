#!/usr/bin/env python3
"""Recompute the paper's main gains and separate short-record header analysis."""
import argparse, json, subprocess, sys
from pathlib import Path
import pandas as pd
from configurations import NAMES
HERE=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--work',type=Path,help='New runs; omit to use archived measurements')
 p.add_argument('--out',type=Path,default=HERE.parent/'work'/'report')
 p.add_argument('--subset',choices=['all','main','short'],default='all')
 a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
 ref=HERE/'reference';manifest=pd.read_csv(HERE/'dataset.tsv',sep='\t').set_index('sequence')
 order=pd.read_csv(ref/'Gains_matched.tsv',sep='\t').sequence.tolist()
 selected=manifest if a.subset=='all' else manifest[(manifest.symbols>=100000)==(a.subset=='main')]
 tables={};checks=[]
 for mix in ('conventional','neural'):
  expected=pd.read_csv(ref/f'{mix}.tsv',sep='\t')
  raw=pd.read_csv(a.work/mix/'AllResults.tsv',sep='\t') if a.work else expected.copy()
  raw=raw[raw.sequence.isin(selected.index)].copy()
  names={n+('NN' if mix=='neural' else '') for n in NAMES}
  if set(raw.lossless)!={'PASS'} or raw.duplicated(['sequence','configuration']).any():raise ValueError(f'{mix}: lossless failure or duplicate measurement')
  if set(raw.sequence)!=set(selected.index) or any(set(g.configuration)!=names for _,g in raw.groupby('sequence')):raise ValueError(f'{mix}: selected subset is incomplete')
  if not (raw.input_bytes==raw.sequence.map(selected.symbols)).all():raise ValueError('Input size differs from manifest')
  if 'sha256' in raw:
   h=raw.dropna(subset=['sha256']);assert (h.sha256==h.sequence.map(selected.sha256)).all()
  if not (raw.phase==raw.input_bytes.map(lambda n:'main' if n>=100000 else 'short')).all():raise ValueError('Incorrect benchmark phase')
  if a.work:
   exp=expected[['sequence','configuration','compressed_bytes']].copy()
   if 'compressed_sha256' in expected:exp['reference_stream_sha256']=expected.compressed_sha256
   check=raw.merge(exp,on=['sequence','configuration'],suffixes=('_new','_reference'),validate='one_to_one')
   check['size_matches']=check.compressed_bytes_new==check.compressed_bytes_reference
   if 'reference_stream_sha256' in check and 'compressed_sha256' in check:
    check['hash_matches']=(check.compressed_sha256==check.reference_stream_sha256).where(check.reference_stream_sha256.notna())
   check['mixing']=mix
   checks.append(check[[x for x in ('mixing','sequence','configuration','compressed_bytes_new','compressed_bytes_reference','size_matches','hash_matches') if x in check]])
  tables[mix]=raw
 if checks:pd.concat(checks,ignore_index=True).to_csv(out/'Reference_check.tsv',sep='\t',index=False)
 C=tables['conventional'].pivot(index='sequence',columns='configuration',values='compressed_bytes')
 N=tables['neural'].pivot(index='sequence',columns='configuration',values='compressed_bytes')
 cm=C.pop('CM');nn=N.pop('CMNN');cols=list(NAMES[1:]);ncols=[x+'NN' for x in cols]
 G=pd.concat([100*(1-C.div(cm,axis=0)),100*(1-N.div(nn,axis=0))],axis=1)[cols+ncols]
 B=100*(1-pd.concat([nn.rename('CMNN'),N],axis=1).div(cm,axis=0));B=B[['CMNN']+ncols]
 sizes=selected.symbols.reindex(G.index);large=sizes>=100000;short=~large
 summary={};measurements=[];main_stats=[]
 for mix,frame,baseline,cs in [('conventional',C,cm,cols),('neural',N,nn,ncols)]:
  raw=tables[mix];base_name='CM' if mix=='conventional' else 'CMNN';idx=raw.set_index(['sequence','configuration']);s={}
  if large.any():
   z=G.loc[large,cs];agg=100*(1-frame.loc[large,cs].sum()/baseline[large].sum())
   s.update(positive_comparisons=int((z>0).sum().sum()),positive_records=int((z>0).any(axis=1).sum()),comparisons=int(z.size),positive_by_mode=(z>0).sum().to_dict(),aggregate_gain_pct=agg.to_dict())
   for mode in [base_name]+cs:
    v=raw[(raw.phase=='main')&(raw.configuration==mode)];b=int(baseline[large].sum());total=int(v.compressed_bytes.sum());gain=G.loc[large,mode] if mode!=base_name else baseline[large]*0
    main_stats.append(dict(mixing=mix,configuration=mode,sequences=len(v),compressed_bytes=total,bytes_saved=b-total,aggregate_gain_pct=100*(b-total)/b,mean_gain_pct=gain.mean(),worst_gain_pct=gain.min(),positive=int((gain>0).sum()),encoding_s=v.compression_s_median.sum(),decoding_s=v.decompression_s_median.sum()))
  if short.any():
   # Initial parameters for BOTH mixers: DM1 adds 29 bytes; three DMs add 87.
   payload=frame.loc[short,cs]-pd.Series([29,29,87,87],index=cs)
   s.update(short_records_with_net_gain=int((G.loc[short,cs]>0).any(axis=1).sum()),short_records_with_header_adjusted_gain=int(payload.lt(baseline[short],axis=0).any(axis=1).sum()))
  summary[mix]=s
  for name in selected.index:
   for mode in [base_name]+cs:
    size=int(baseline[name] if mode==base_name else frame.loc[name,mode]);r=idx.loc[(name,mode)];br=idx.loc[(name,base_name)]
    row=dict(sequence=name,accession=selected.loc[name,'accession'],symbols=int(sizes[name]),phase=r.phase,mixing=mix,configuration=mode,compressed_bytes=size,bpb=8*size/int(sizes[name]),matched_baseline=base_name,matched_gain_pct=100*(1-size/baseline[name]),bytes_saved=int(baseline[name]-size),common_CM_gain_pct=100*(1-size/cm[name]))
    for field,metric in [('encoding_overhead_pct','compression_s_median'),('decoding_overhead_pct','decompression_s_median'),('RAM_overhead_pct','compression_peak_RSS_MiB_max')]:
     row[field]=0.0 if mode==base_name else (100*(float(r[metric])/float(br[metric])-1) if pd.notna(r.get(metric)) and pd.notna(br.get(metric)) and float(br[metric])>0 else r.get(field))
    measurements.append(row)
 pd.DataFrame(measurements).to_csv(out/'Measurements.tsv',sep='\t',index=False)
 if large.any():
  summary['union_positive_main']=int((G.loc[large]>0).any(axis=1).sum());summary['main_symbols']=int(sizes[large].sum())
  G.loc[order].to_csv(out/'Gains_matched.tsv',sep='\t');B.loc[order].to_csv(out/'Gains_common_CM.tsv',sep='\t')
  pd.DataFrame(main_stats).to_csv(out/'Main_summary.tsv',sep='\t',index=False)
  subprocess.run([sys.executable,str(HERE/'plot_gains.py')],cwd=out,check=True)
 (out/'Summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
