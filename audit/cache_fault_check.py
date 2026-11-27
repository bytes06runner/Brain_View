"""Fault injection for an independent disposable checkout. Restore all changed test files."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
checkout=Path(sys.argv[1]).resolve()
if checkout==Path(__file__).resolve().parents[1] and "reviewer" not in checkout.parts: raise ValueError("Use a review checkout")
def reject(path, command):
    original=path.read_bytes()
    try:
        path.write_bytes(original+b"review-fault")
        p=subprocess.run(["./pilot",*command],cwd=checkout,capture_output=True,text=True)
        if p.returncode==0: raise AssertionError(f"Corrupted {path.name} was accepted")
        print(path.name,p.stderr.strip().splitlines()[-1])
    finally: path.write_bytes(original)
reject(checkout/"runs/715093703/fit.npz",["replay","715093703"])
reject(checkout/"runs/715093703/scores.csv.gz",["report"])
reject(checkout/"src/ingest.py",["replay","715093703"])
sys.path.insert(0,str(checkout/"src"))
import remote
with tempfile.TemporaryDirectory(dir=checkout/"data") as d:
    remote.ROOT=Path(d)
    key=next(k for k in remote.objects if k.endswith("/session_715093703.nwb"))
    f=remote.RangeFile(key)
    data=bytearray(8)
    f.readinto(data)
    assert bytes(data)==b"\x89HDF\r\n\x1a\n"
    page=f.root/"0-65536"
    correct=page.read_bytes()
    page.write_bytes(b"z"*len(correct))
    f.seek(0)
    f.readinto(data)
    assert page.read_bytes()==correct
    print("Damaged cached NWB header page refetched and repaired")
