"""Retrieve official objects, verify templates against the release inventory."""
import concurrent.futures
import hashlib
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://allen-brain-observatory.s3.us-west-2.amazonaws.com/"
objects = {entry.find("{*}Key").text: entry for entry in ET.parse(ROOT / "audit/bucket.xml").findall(".//{*}Contents")}
def template(key):
    dst = ROOT / "data" / Path(key).name
    expected = objects[key].find("{*}ETag").text.strip('"')
    if dst.exists() and hashlib.md5(dst.read_bytes()).hexdigest() == expected:
        return
    temp = dst.with_suffix(".part")
    subprocess.run(["curl", "-fsSL", "--retry", "4", BASE + key, "-o", str(temp)], check=True)
    if hashlib.md5(temp.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: {key}")
    temp.replace(dst)

if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        list(pool.map(template, [key for key in objects if key.endswith(".tiff")]))
