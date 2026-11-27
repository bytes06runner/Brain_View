"""Join real published AP saturation intervals to actual validation windows."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from clean import CACHE,HERE
def main():
    aggregate=CACHE/'trials.pqt'
    assert hashlib.md5(aggregate.read_bytes()).hexdigest()=='067fb0e3d242ebeface361c42bdcf8c8'
    flags=pd.read_parquet(aggregate,columns=['eid','firstMovement_times','saturation_move_minus02'])
    flag='saturation_move_minus02'
    summary={'table_rows':len(flags),'sessions':flags.eid.nunique(),'flagged_trials':int(flags[flag].sum()),'sessions_with_flags':int(flags.groupby('eid')[flag].any().sum()),'sessions_audited':[]}
    for p in sorted(HERE.glob('*/qc_sources.json')):
        meta=json.loads(p.read_text()); folder=CACHE/'qc'/p.parent.name
        pred=pd.read_csv(p.parent/'predictions.csv').query("method=='selected'").copy()
        session_flags=flags[flags.eid==p.parent.name].dropna(subset=['firstMovement_times']).sort_values('firstMovement_times')
        matched=pd.merge_asof(pred.sort_values('movement_onset'),session_flags,left_on='movement_onset',right_on='firstMovement_times',direction='nearest',tolerance=.001)
        overlaps=np.zeros(len(matched),bool)
        details=[]
        for item in meta:
            if 'SaturationAP.samples' not in item['file']:continue
            prefix=item['url'].rsplit('/',1)[0]+'/'
            files=[r['file'] for r in meta if r['url'].rsplit('/',1)[0]+'/'==prefix]
            sync=np.load(folder/next(n for n in files if '.sync.' in n))
            raw=(folder/next(n for n in files if n.endswith('.meta'))).read_text().splitlines()
            hz=float(next(l.split('=')[1] for l in raw if l.startswith('imSampRate=')))
            d=pd.read_parquet(folder/item['file'])
            assert set(['start_sample','stop_sample'])<=set(d.columns) and np.all(np.diff(sync,axis=0)>0)
            intervals=d[['start_sample','stop_sample']].to_numpy()/hz
            ok=(intervals[:,0]>=sync[0,0])&(intervals[:,1]<=sync[-1,0])
            a,b=np.interp(intervals[ok],sync[:,0],sync[:,1]).T
            assert np.all(b>=a) and np.all(np.diff(a)>=0)
            for i,(lo,hi) in enumerate(zip(matched.start,matched.movement_onset)):
                if lo<sync[0,1] or hi>sync[-1,1]:raise ValueError('window outside clock support')
                overlaps[i]|=np.any(b[:np.searchsorted(a,hi)]>lo)
            details.append(dict(source=item['url'],intervals=len(d),within_sync=int(ok.sum()),schema=d.columns.tolist()))
        matched['any_probe_saturation_in_1s']=overlaps if details else pd.NA
        matched['wrong']=(matched.p1>=.5)!=matched.choice
        matched.to_csv(p.parent/'observed_qc.csv',index=False)
        summary['sessions_audited'].append(dict(eid=p.parent.name,raw=details,validation=len(matched),aggregate_matches=int(matched[flag].notna().sum()),aggregate_flags=int(matched[flag].sum()),validation_overlap=int(overlaps.sum()) if details else None,errors_overlapping=int(matched.loc[overlaps,'wrong'].sum()) if details else None))
    (HERE/'event_audit.json').write_text(json.dumps(summary,indent=2,default=int))
if __name__=='__main__':main()
