from clean import CACHE,HERE,INVENTORY,Path,run
import json,sys,pandas as pd
sys.path.insert(0,str(HERE.parent))
from fetch import session_file
def choose():
    qc=pd.read_csv(CACHE/'upstream/ibl_brain_wide_bench_2026/data/bwm_qc.csv')
    subjects=qc.drop_duplicates('eid').set_index('eid').subject_id.to_dict()
    prior={subjects[Path(k).stem] for _,k,_ in sorted(INVENTORY)[:3]}
    prior.update(x['subject'] for x in json.loads((HERE/'candidate_probes.json').read_text())['flagged'])
    return next(e for e in sorted(INVENTORY) if subjects[Path(e[1]).stem] not in prior)
if __name__=='__main__':
    e=choose()
    print(e,flush=True)
    session_file(*e)
    run(e)
