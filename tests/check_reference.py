"""Check numerical reconstruction against the final manuscript."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
ref=ROOT/'benchmark'/'reference';out=ROOT/'work'/'report'
for name in ('Gains_matched.tsv','Gains_common_CM.tsv'):
    a=pd.read_csv(ref/name,sep='\t',index_col=0);b=pd.read_csv(out/name,sep='\t',index_col=0)
    assert a.index.equals(b.index) and a.columns.equals(b.columns)
    err=np.max(np.abs(a.to_numpy()-b.to_numpy()));assert err<1e-8,err
    print(f'{name}: max discrepancy {err:.3g} percentage points')
s=json.loads((out/'Summary.json').read_text())
assert s['conventional']['positive_comparisons']==57 and s['neural']['positive_comparisons']==45
assert s['conventional']['positive_records']==20 and s['neural']['positive_records']==15
assert s['conventional']['short_records_with_net_gain']==1 and s['neural']['short_records_with_net_gain']==0
assert s['conventional']['short_records_with_header_adjusted_gain']==20 and s['neural']['short_records_with_header_adjusted_gain']==21
assert s['union_positive_main']==21 and s['main_symbols']==167908646
m=pd.read_csv(out/'Main_summary.tsv',sep='\t').set_index('configuration')
assert m.loc['CMDIS','bytes_saved']==121013 and m.loc['CMDISNN','bytes_saved']==58536
assert m.loc['CMDISNN','compressed_bytes']==38160702
print('PASS: final manuscript matrices, main counts, byte totals and short-record analysis.')
