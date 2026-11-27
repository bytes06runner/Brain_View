"""Screen observed QC amplitude for sustained, spatially localized attenuation."""
import json
import numpy as np
from clean import CACHE,HERE
from numpy.lib.stride_tricks import sliding_window_view
def main():
    probes=json.loads((HERE/'candidate_probes.json').read_text())['flagged']
    out=[]
    for probe in probes:
        root=CACHE/'candidates'/probe['probe']
        n=np.load(next(root.glob('*Channels.labels.*'))).size
        for band in ['AP','LF']:
            paths=list(root.glob(f'*TimeRms{band}.rms.*'))
            if not paths:continue
            x=np.load(paths[0])[:,:n].astype(float)
            ts=np.load(next(root.glob(f'*TimeRms{band}.timestamps.*'))).ravel()
            assert x.shape==(len(ts),n) and np.all(np.diff(ts)>0) and np.isfinite(x).all()
            base=np.median(x,axis=0)
            assert (base>0).all()
            ratio=x/base
            # A run must affect every site in the group across both adjacent measured windows.
            worst=sliding_window_view(np.maximum(ratio[:-1],ratio[1:]),32,axis=1).max(-1)
            global_ratio=np.median(ratio,axis=1)
            valid=np.minimum(global_ratio[:-1],global_ratio[1:])>.5
            worst[~valid]=np.inf
            i,j=np.unravel_index(np.argmin(worst),worst.shape)
            out.append(dict(subject=probe['subject'],session=probe['session'],probe=probe['probe'],band=band,n_windows=len(ts),time_spacing_s=float(np.median(np.diff(ts))),start_file_time_s=float(ts[i]),next_file_time_s=float(ts[i+1]),first_site=int(j),group_size=32,maximum_ratio_in_strongest_group=float(worst[i,j]),qualifying_window_pairs=int(np.any(worst<.2,axis=1).sum())))
    (HERE/'rms_screen.json').write_text(json.dumps(out,indent=2))
    print([(r['subject'],r['band'],r['qualifying_window_pairs'],round(r['maximum_ratio_in_strongest_group'],3)) for r in out])
if __name__=='__main__':main()
