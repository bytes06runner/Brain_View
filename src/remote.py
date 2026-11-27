"""Read-only, ETag-pinned, disk-cached HTTP ranges for large public NWB objects."""
from pathlib import Path
import hashlib
import io
import os
import tempfile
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
            stamp = path.with_suffix(".sha256")
            data = path.read_bytes() if path.exists() and stamp.exists() else b""
            if len(data) != stop-start or hashlib.sha256(data).hexdigest() != stamp.read_text().strip():
                r = self.http.get(self.url, headers={"Range":f"bytes={start}-{stop-1}", "If-Match":self.etag}, timeout=90)
                r.raise_for_status()
                expected_range = f"bytes {start}-{stop-1}/{self.size}"
                if (r.status_code != 206 or len(r.content) != stop-start or
                    r.headers.get("ETag") != self.etag or r.headers.get("Content-Range") != expected_range):
                    raise IOError("Range/version mismatch")
                data = r.content
                for target, content in [(path, data), (stamp, hashlib.sha256(data).hexdigest().encode())]:
                    with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as tmp:
                        tmp.write(content)
                    os.replace(tmp.name, target)
            data = data[self.pos-start:end-start]
            dest[cursor:cursor+len(data)] = data
            self.pos += len(data)
            cursor += len(data)
        return n

def session(sid):
    key = next(k for k in objects if k.endswith(f"/session_{sid}.nwb"))
    return h5py.File(RangeFile(key),"r")
if __name__ == "__main__":
    with session(715093703) as f:
        for path in ["intervals","units","general/extracellular_ephys/electrodes","general/subject","processing"]:
            print(path,list(f[path]),flush=True)
        for k in f["intervals"]:
            if "natural_scene" in k or "invalid" in k: print(k,list(f["intervals"][k]),flush=True)
