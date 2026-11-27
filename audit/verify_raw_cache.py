"""Compare every locally cached NWB range in a snapshot with a fresh version-conditional S3 response."""
import concurrent.futures
import hashlib
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
import requests
root=Path(sys.argv[1]).resolve()
objects={c.find("{*}ETag").text.strip('"'):c.find("{*}Key").text for c in ET.parse(root/"audit/bucket.xml").findall(".//{*}Contents")}
paths=[p for p in (root/"data/ranges").glob("*/*") if re.fullmatch(r"\d+-\d+",p.name)]
def compare(path):
    lo,hi=map(int,path.name.split("-"))
    etag=path.parent.name
    url="https://allen-brain-observatory.s3.us-west-2.amazonaws.com/"+objects[etag]
    r=requests.get(url,headers={"If-Match":f'"{etag}"',"Range":f"bytes={lo}-{hi-1}"},timeout=90)
    r.raise_for_status()
    assert r.status_code==206 and len(r.content)==hi-lo and r.content==path.read_bytes()
    return f"{hashlib.sha256(r.content).hexdigest()}  {path.relative_to(root)}"
with concurrent.futures.ThreadPoolExecutor(12) as pool:
    for row in pool.map(compare,sorted(paths)): print(row,flush=True)
