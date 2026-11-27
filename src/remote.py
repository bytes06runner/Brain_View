"""Read-only, ETag-pinned, disk-cached HTTP ranges for large public NWB objects."""
from pathlib import Path
import hashlib
import io
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import h5py
from download import BASE, objects, ROOT

class RangeFile(io.RawIOBase):
    def __init__(self, key):
        obj = objects[key]
        self.etag = obj.find("{*}ETag").text
        self.size = int(obj.find("{*}Size").text)
        self.url = BASE + key
        self.root = ROOT / "data/ranges" / self.etag.strip('"')
        self.root.mkdir(parents=True, exist_ok=True)
        self.pos = 0
        self.http = requests.Session()
        self.http.mount("https://", HTTPAdapter(max_retries=Retry(total=5, backoff_factor=0.5, status_forcelist=[429,500,502,503,504])))
    def seek(self, offset, whence=0):
        self.pos = (0,self.pos,self.size)[whence]+offset
        return self.pos
    def tell(self):
        return self.pos
    def readinto(self, dest):
        n = min(len(dest), self.size - self.pos)
        end = self.pos + n
        cursor = 0
        while self.pos < end:
            # Cache small metadata reads by page and contiguous array reads by extent.
            start = self.pos // 65536 * 65536
            stop = min(self.size, ((end+65535)//65536)*65536)
            path = self.root / f"{start}-{stop}"
            if not path.exists():
                r = self.http.get(self.url, headers={"Range":f"bytes={start}-{stop-1}", "If-Match":self.etag}, timeout=90)
                r.raise_for_status()
                if r.status_code != 206 or len(r.content) != stop-start or r.headers.get("ETag") != self.etag:
                    raise IOError("Range/version mismatch")
                tmp = path.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.replace(path)
            with path.open("rb") as f:
                f.seek(self.pos-start)
                data = f.read(end-self.pos)
            dest[cursor:cursor+len(data)] = data
            self.pos += len(data)
            cursor += len(data)
        return n

def session(sid):
    key = next(k for k in objects if k.endswith(f"/session_{sid}.nwb"))
    path = ROOT / "data" / f"{sid}.nwb"
    if path.exists() and path.stat().st_size == int(objects[key].find("{*}Size").text):
        return h5py.File(path)
    return h5py.File(RangeFile(key),"r")
if __name__ == "__main__":
    with session(715093703) as f:
        for path in ["intervals","units","general/extracellular_ephys/electrodes","general/subject","processing"]:
            print(path,list(f[path]),flush=True)
        for k in f["intervals"]:
            if "natural_scene" in k or "invalid" in k: print(k,list(f["intervals"][k]),flush=True)
