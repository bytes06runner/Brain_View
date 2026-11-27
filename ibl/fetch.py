"""Fetch version-pinned pilot inputs with independent publisher digest checks."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import subprocess
from start import HERE,CACHE,URL,ETAG,SIZE,KEY,PIN,MODEL,json,Path
CHUNK=8*1024**2

def session_file(size=SIZE,key=KEY,etag=ETAG):
    url="https://brain-wide-bench.s3.amazonaws.com/"+key
    dest=CACHE/Path(key).name
    parts=CACHE/"ranges"/etag.strip('"')
    parts.mkdir(parents=True,exist_ok=True)
    def part(i):
        lo=i*CHUNK
        hi=min(size,lo+CHUNK)
        path=parts/str(i)
        if not path.exists() or path.stat().st_size!=hi-lo:
            tmp=path.with_suffix(".partial")
            subprocess.run(["curl","-fsSL","--retry","4","--max-time","120","-H","If-Match: "+etag,"-r",f"{lo}-{hi-1}",url,"-o",str(tmp)],check=True)
            if tmp.stat().st_size!=hi-lo: raise IOError(f"Range length mismatch at {lo}")
            tmp.replace(path)
        return path
    n=(size+CHUNK-1)//CHUNK
    with ThreadPoolExecutor(10) as pool: files=list(pool.map(part,range(n)))
    md5s=[]
    tmp=dest.with_suffix(".part")
    with tmp.open("wb") as f:
        for path in files:
            data=path.read_bytes()
            md5s.append(hashlib.md5(data).digest())
            f.write(data)
    tag=f"{hashlib.md5(b''.join(md5s)).hexdigest()}-{n}"
    if tag!=etag.strip('"'):raise IOError("Multipart object checksum mismatch")
    tmp.replace(dest)
    return dest

def verify_model():
    item=next(x for x in json.loads((HERE/"checkpoint.json").read_text())["siblings"] if x["rfilename"]=="ndt_stitch.pt")
    path=CACHE/item["rfilename"]
    if not path.exists():
        part=path.with_suffix(".pt.partial")
        subprocess.run(["curl","-fsSL","--retry","3","-C","-",f"https://huggingface.co/{MODEL}/resolve/{PIN}/{path.name}","-o",str(part)],check=True)
        target=part
    else: target=path
    with target.open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
    assert digest==item["lfs"]["sha256"]
    if target!=path: target.replace(path)
    return digest
if __name__=="__main__":
    import sys
    print(session_file() if sys.argv[1]=="session" else verify_model())
