"""Download FALCON datasets from DANDI and verify each file against the archive's SHA-256 digest.

Usage: .venv/bin/python trust/fetch.py h1 m1
Writes data/falcon/<name>/<dandi path> and trust/manifest_<name>.json (dandiset, version, asset id, size, sha256).
"""
import hashlib, json, sys, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATASETS = {'h1': ('000954', 'draft'), 'm1': ('000941', '0.241029.1405'), 'm2': ('000953', None), 'h2': ('000950', '0.241029.1403')}
API = 'https://api.dandiarchive.org/api'

def get(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.load(r)

def fetch(name):
    ds, ver = DATASETS[name]
    if ver is None:
        info = get(f'{API}/dandisets/{ds}/')
        ver = (info.get('most_recent_published_version') or info['draft_version'])['version']
    url = f'{API}/dandisets/{ds}/versions/{ver}/assets/?page_size=200'
    assets = []
    while url:
        page = get(url); assets += page['results']; url = page['next']
    out = ROOT / 'data/falcon' / name
    manifest = []
    for a in sorted(assets, key=lambda a: a['path']):
        meta = get(f"{API}/dandisets/{ds}/versions/{ver}/assets/{a['asset_id']}/")
        sha = meta['digest']['dandi:sha2-256']
        dest = out / a['path']; dest.parent.mkdir(parents=True, exist_ok=True)
        ok = dest.exists() and dest.stat().st_size == a['size'] and hashlib.sha256(dest.read_bytes()).hexdigest() == sha
        if not ok:
            tmp = dest.with_suffix('.partial')
            urllib.request.urlretrieve(f"{API}/assets/{a['asset_id']}/download/", tmp)
            got = hashlib.sha256(tmp.read_bytes()).hexdigest()
            if got != sha or tmp.stat().st_size != a['size']:
                raise IOError(f'digest mismatch for {a["path"]}')
            tmp.replace(dest)
        manifest.append(dict(path=a['path'], asset_id=a['asset_id'], size=a['size'], sha256=sha))
        print(name, a['path'], 'ok', flush=True)
    (ROOT / f'trust/manifest_{name}.json').write_text(json.dumps(dict(dandiset=ds, version=ver, license='CC-BY-4.0', assets=manifest), indent=1))

if __name__ == '__main__':
    for n in sys.argv[1:]: fetch(n)
