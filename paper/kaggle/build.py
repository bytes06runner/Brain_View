"""Generate a Kaggle kernel folder from template.py.  Usage: python build.py <probe|train> <batches> <amp list e.g. 0,1>"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
mode, batches, amps = sys.argv[1], int(sys.argv[2]), [bool(int(x)) for x in sys.argv[3].split(',')]
src = (HERE / 'template.py').read_text()
src = (src.replace('__MODE__', mode).replace('__BATCHES__', str(batches)).replace('__AMP__', repr(amps))
          .replace('__MANIFEST__', (HERE.parent / 't15_hdf5.sha256').read_text().strip()))
out = HERE / f'kernel_{mode}'
out.mkdir(exist_ok=True)
(out / 't15_chrono.py').write_text(src)
slug = f't15-chrono-gru-{mode}'
(out / 'kernel-metadata.json').write_text(json.dumps({
    'id': f'srijeetbanerjee/{slug}', 'title': slug, 'code_file': 't15_chrono.py', 'language': 'python',
    'kernel_type': 'script', 'is_private': True, 'enable_gpu': True, 'enable_internet': True,
    'dataset_sources': ['paulnkamau/brain-to-text-25-data'], 'competition_sources': [], 'kernel_sources': []}, indent=1))
print('built', out)
