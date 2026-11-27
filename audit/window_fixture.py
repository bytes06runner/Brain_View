"""Exact synthetic NWB-like fixture for the production ingest and scoring entry points."""
from contextlib import ExitStack,contextmanager
from pathlib import Path
import sys,tempfile
from unittest.mock import patch
import h5py
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import ingest

def main():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for folder in ["runs","audit","data"]: (root/folder).mkdir()
        (root/"audit/sessions.csv").write_text("id,specimen_id\n1,2\n")
        path=root/"fixture.h5"
        with h5py.File(path,"w") as f:
            for k,v in dict(frame=[0,1,-1],id=[20,21,22],start_time=[1.,2.,3.],stop_time=[1.25,2.25,3.25]).items():
                f["intervals/natural_scenes_presentations/"+k]=v
            f["intervals/invalid_times/start_time"]=[2.1]
            f["intervals/invalid_times/stop_time"]=[2.15]
            f["general/subject/subject_id"]="fixture"
            f["general/extracellular_ephys/electrodes/id"]=[1]
            f["general/extracellular_ephys/electrodes/location"]=[b"VISp"]
            lo=1.+.03
            hi=1.+.23
            spikes=[np.nextafter(lo,0),lo,np.nextafter(hi,0),hi]
            for k,v in dict(id=[7],peak_channel_id=[1],quality=[b"good"],presence_ratio=[1.],amplitude_cutoff=[.01],isi_violations=[.02],spike_times=spikes,spike_times_index=[4]).items():
                f["units/"+k]=v
        with patch.object(ingest,"ROOT",root),patch.object(ingest,"session",lambda _:h5py.File(path,"r")): ingest.ingest(1)
        ev=np.load(root/"data/1-counts.npz")
        assert ev["y"].tolist()==[[2]] and ev["pid"].tolist()==[20]
        print("Fixture passed: onset inclusion, endpoint exclusion, invalid interval and blank handling")
if __name__=="__main__": main()
