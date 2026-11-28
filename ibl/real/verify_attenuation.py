"""Independently count 32-site threshold crossings using binary prefix sums."""
import json
from pathlib import Path
import hashlib
import numpy as np
from clean import CACHE,HERE

def verify():
    rows=json.loads((HERE/'eval_attenuation.json').read_text())
    nprobes=0
    for record in rows:
        if record['status']!='screened':continue
        folder=CACHE/'eval_ap_qc'/record['probe']
        for item in record['sources']:
            path=folder/Path(item['key']).name
            assert hashlib.md5(path.read_bytes()).hexdigest()==item['etag'].strip('"')
        x=np.load(next(folder.glob('*TimeRmsAP.rms.*')))[:,:record['n_sites']].astype(float)
        median=np.median(x,axis=0)
        good=(median>0)&np.isfinite(median)
        severe=(x<.2*median)&good
        eligible=np.nanmedian(x[:,good]/median[good],axis=1)>.5
        flags=(severe[1:]&severe[:-1]) & (eligible[1:]&eligible[:-1])[:,None]
        acc=np.pad(np.cumsum(flags,axis=1),((0,0),(1,0)))
        matches=np.argwhere((acc[:,32:]-acc[:,:-32])==32)
        assert len(matches)==len(record['candidates'])
        nprobes+=1
    print(nprobes,'screened probes independently reproduced.')
if __name__=='__main__':verify()
