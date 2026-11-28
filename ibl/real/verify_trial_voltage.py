"""Verify complete trial and displayed ADC samples using zlib and a second behavioral release."""
import json
import zlib
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from clean import HERE, CACHE

def verify():
    report=json.loads((HERE/'trial_voltage.json').read_text())
    aggregate=CACHE/'trials.pqt'
    assert hashlib.md5(aggregate.read_bytes()).hexdigest()=='067fb0e3d242ebeface361c42bdcf8c8'
    trials=pd.read_parquet(aggregate,columns=['eid','firstMovement_times'])
    out=[]
    for r in report:
        folder=CACHE/'candidates'/r['probe']
        h=json.loads((folder/Path(r['sidecars']['.ch']['key']).name).read_text())
        assert (h['algorithm'],h['do_time_diff'],h['do_spatial_diff'],h['dtype'],h['chunk_order'])==('zlib',True,False,'int16','F')
        sync=np.load(folder/Path(r['sync_key']).name)
        clock=trials.loc[trials.eid==r['session'],'firstMovement_times'].reset_index(drop=True)
        sites=np.array([s['raw_site'] for s in r['physical_sites']])
        for t in r['trials']:
            movement_gap=abs(clock.iloc[t['trial']]-t['movement_onset_s'])
            assert movement_gap<.001
            parts=[]
            for i in t['chunk_indices']:
                q=next(s for s in r['chunks'] if s['chunk']==i)
                raw=(folder/f'trial-ap-{i}.chunk').read_bytes()
                assert hashlib.sha256(raw).hexdigest()==q['sha256']
                assert q['bytes']==h['chunk_offsets'][i:i+2]
                a,b=h['chunk_bounds'][i:i+2]
                delta=np.frombuffer(zlib.decompress(raw),'<i2').reshape((b-a,h['n_channels']),order='F')
                x=np.cumsum(delta,axis=0,dtype='int16')
                times=np.interp(np.arange(a,b)/h['sample_rate'],sync[:,0],sync[:,1])
                keep=(times>=t['start_s'])&(times<t['movement_onset_s'])
                parts.append(x[keep,:-1])
            x=np.concatenate(parts)
            assert len(x)==t['total_samples']
            for ix,site in enumerate(sites):
                values=x[:,site];mad=np.median(abs(values-np.median(values)))
                assert mad==t['site_mad_adc'][ix]
                changes=np.where(values[:-1]!=values[1:])[0]+1
                span=np.max(np.diff(np.concatenate(([0],changes,[len(values)]))))
                assert t['site_longest_flat_samples'][ix]==span
            trace=t['trace']
            a=trace['first_sample']-t['first_sample']
            np.testing.assert_array_equal(x[a:a+len(trace['adc_counts']),trace['raw_site']],trace['adc_counts'])
            out.append(dict(subject=r['subject'],trial=t['trial'],samples=len(x),movement_release_difference_ms=movement_gap*1000))
    return out

if __name__=='__main__':
    print(json.dumps(verify(),indent=2))
