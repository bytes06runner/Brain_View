"""Generate the Colab notebook that trains the chronological T15 decoder (calibration period, sessions 0-14).

Same recipe as the official repository (commit 980a5b7) except: session list; run length scaled to keep the official
number of epochs (120,000 batches x 3,436/8,072 sentences = 51,000 batches); mixed precision in the dtype the GPU
supports (bf16 on Ampere+, as official; fp16 with loss scaling on T4); and the tested patch in patch_trainer.py
(resume support + one official bug fix + the fp16 scaler, which is a no-op under bf16).
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = (HERE.parent / 't15_hdf5.sha256').read_text().strip()
PATCH_SRC = (HERE / 'patch_trainer.py').read_text()
assert "'''" not in PATCH_SRC


def code(src):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=src.strip('\n'))


def md(src):
    return dict(cell_type='markdown', metadata={}, source=src.strip('\n'))


SETUP = """
import subprocess, torch, json, time, os
print(subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader', shell=True, capture_output=True, text=True).stdout)
cap = torch.cuda.get_device_capability()
USE_AMP = True                                   # mixed precision, as in the official recipe
AMP_DTYPE = 'bf16' if cap[0] >= 8 else 'fp16'    # bf16 natively on Ampere+ (official); fp16 + loss scaling on T4
print('torch', torch.__version__, 'capability', cap, 'mixed precision:', AMP_DTYPE)
"""

DRIVE = """
from google.colab import drive
drive.mount('/content/drive')
SAVE = '/content/drive/MyDrive/vision_neuro_t15_chrono_amp'
os.makedirs(SAVE, exist_ok=True)
print('outputs go to', SAVE)
"""

REPO = """
# Official code, pinned commit, plus the tested patch (paper/colab/patch_trainer.py, embedded verbatim)
COMMIT = '980a5b7e96392210edf976d76bdb5d15d2e0e62b'
!rm -rf /content/repo && git clone -q https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text.git /content/repo && cd /content/repo && git checkout -q $COMMIT
!pip install -q omegaconf==2.3.0
PATCH_SRC = r'''""" + PATCH_SRC + """'''
open('/content/patch_trainer.py', 'w').write(PATCH_SRC)
import importlib.util
spec = importlib.util.spec_from_file_location('patch_trainer', '/content/patch_trainer.py')
pt = importlib.util.module_from_spec(spec); spec.loader.exec_module(pt)
pt.patch('/content/repo/model_training/rnn_trainer.py')
!cd /content/repo && git diff --stat && git diff
"""

DATA = """
# Data: download, check against Dryad's published SHA-256, unzip, check every HDF5 against the project manifest
import hashlib, zipfile
DRYAD_ZIP_SHA256 = 'fb828fa7ef937aca405d6912addc876f6747f75a8a1711f6d2052aacf34ec5b5'
MANIFEST = '''""" + MANIFEST + """'''
URL = 'https://huggingface.co/datasets/yw784/brain-to-text-25-competition/resolve/main/t15_copyTask_neuralData.zip'
Z = '/content/t15_copyTask_neuralData.zip'
if not os.path.exists('/content/data/hdf5_data_final'):
    !curl -fsSL --retry 5 -C - -o $Z $URL
    h = hashlib.sha256()
    with open(Z, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''): h.update(chunk)
    assert h.hexdigest() == DRYAD_ZIP_SHA256, 'zip does not match Dryad'
    print('zip matches Dryad SHA-256')
    with zipfile.ZipFile(Z) as zf:
        for n in zf.namelist(): assert '..' not in n and not n.startswith('/')
        zf.extractall('/content/data')
    os.remove(Z)
ROOT = '/content/data/hdf5_data_final'
bad = []
for line in MANIFEST.splitlines():
    digest, rel = line.split('  ', 1)
    h = hashlib.sha256()
    with open(os.path.join(ROOT, rel), 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''): h.update(chunk)
    if h.hexdigest() != digest: bad.append(rel)
print('verified', len(MANIFEST.splitlines()) - len(bad), 'files; mismatched:', bad)
assert not bad
"""

CONFIG = """
# Configuration: official args, calibration-period sessions only, official epochs, resume if Drive has a checkpoint
from omegaconf import OmegaConf
N_SESSIONS, BATCHES = 15, 51000
a = OmegaConf.load('/content/repo/model_training/rnn_args.yaml')
a.dataset.sessions = list(a.dataset.sessions)[:N_SESSIONS]
a.dataset.dataset_probability_val = list(a.dataset.dataset_probability_val)[:N_SESSIONS]
a.dataset.dataset_dir = ROOT
a.dataset.num_dataloader_workers = 2
a.gpu_number = '0'; a.use_amp = USE_AMP; a.amp_dtype = AMP_DTYPE
a.num_training_batches = BATCHES; a.lr_decay_steps = BATCHES; a.lr_decay_steps_day = BATCHES
a.save_all_val_steps = True
state = os.path.join(SAVE, 'latest_batch.txt')
start = int(open(state).read()) + 1 if os.path.exists(state) else 0
run_id = f'run_from_{start}'
a.output_dir = f'/content/out/{run_id}'; a.checkpoint_dir = f'/content/out/{run_id}/checkpoint'
if start:
    a.init_from_checkpoint = True; a.init_checkpoint_path = os.path.join(SAVE, 'latest_checkpoint'); a.start_batch = start
    print('RESUMING at batch', start)
OmegaConf.save(a, '/content/repo/model_training/rnn_args.yaml')
print('sessions', a.dataset.sessions[0], '...', a.dataset.sessions[-1], '| batches', BATCHES, '| precision', AMP_DTYPE)
"""

TRAIN = r"""
# Train. Every validation step (2,000 batches) the newest checkpoint is copied to Drive and older local ones removed.
import glob, shutil, re
proc = subprocess.Popen('cd /content/repo/model_training && python train_model.py', shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
ckdir = a.checkpoint_dir; t0 = time.time(); tail = []
def sync():
    cks = sorted(glob.glob(f'{ckdir}/checkpoint_batch_*'), key=lambda p: int(p.rsplit('_', 1)[1]))
    if cks:
        n = int(cks[-1].rsplit('_', 1)[1])
        shutil.copy(cks[-1], os.path.join(SAVE, 'latest_checkpoint.tmp')); os.replace(os.path.join(SAVE, 'latest_checkpoint.tmp'), os.path.join(SAVE, 'latest_checkpoint'))
        open(os.path.join(SAVE, 'latest_batch.txt'), 'w').write(str(n))
        for p in cks[:-1]: os.remove(p)
    for f in ('best_checkpoint', 'args.yaml'):
        p = os.path.join(ckdir, f)
        if os.path.exists(p): shutil.copy(p, os.path.join(SAVE, f))
    lg = os.path.join(a.output_dir, 'training_log')
    if os.path.exists(lg): shutil.copy(lg, os.path.join(SAVE, f'training_log_{run_id}'))
for line in proc.stdout:
    tail = (tail + [line])[-60:]
    m = re.search(r'Train batch (\d+)', line)
    if m:
        b = int(m.group(1)); el = time.time() - t0
        print(line.strip()[:110], f'| {el/3600:.2f} h elapsed, ETA {el/(b-start+1)*(BATCHES-b)/3600:.1f} h', flush=True)
    if 'Saved model to checkpoint' in line or ('Val batch' in line):
        if 'Val batch' in line: print(line.strip()[:160], flush=True)
        sync()
proc.wait(); sync()
print('exit code', proc.returncode, '| total hours', round((time.time() - t0) / 3600, 2))
if proc.returncode != 0:
    print('TRAINING FAILED, last output:'); print(''.join(tail))
"""

RECORD = """
# Record what was run, for provenance
info = dict(gpu=subprocess.run('nvidia-smi --query-gpu=name --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip(),
            torch=torch.__version__, commit=COMMIT, use_amp=USE_AMP, amp_dtype=AMP_DTYPE, batches=BATCHES, sessions=list(a.dataset.sessions),
            resumed_from=start, exit_code=proc.returncode, finished=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
json.dump(info, open(os.path.join(SAVE, f'run_info_{run_id}.json'), 'w'), indent=1)
print(json.dumps(info, indent=1))
"""

cells = [
    md("""# Vision Neuro · chronological speech decoder (T15)
Trains the official Card et al. (NEJM 2024) GRU on the **first 65 days only** (sessions 0–14). The model is later deployed, frozen, on the following 546 days.

**How to run:** Runtime → Change runtime type → GPU → Run all. Allow Google Drive access when asked. If Colab disconnects, run all again: it resumes from the last checkpoint saved in Drive (`vision_neuro_t15_chrono_amp`).

Data: Dryad doi:10.5061/dryad.dncjsxm85 (CC0), fetched from a byte-identical Hugging Face mirror. It is verified against Dryad's SHA-256, then every HDF5 file against the project manifest. Mixed precision is bf16 on A100/L4 (as in the official run) and fp16 with loss scaling on T4. Protocol: `paper/chrono_protocol.md`, locked 2026-11-28T09:37:07Z."""),
    code(SETUP), code(DRIVE), code(REPO), code(DATA), code(CONFIG), code(TRAIN), code(RECORD),
]
nb = dict(nbformat=4, nbformat_minor=5, cells=cells,
          metadata=dict(accelerator='GPU', colab=dict(provenance=[], gpuType='T4'),
                        kernelspec=dict(name='python3', display_name='Python 3'), language_info=dict(name='python')))
(HERE / 't15_chrono_colab.ipynb').write_text(json.dumps(nb, indent=1))
print('wrote', HERE / 't15_chrono_colab.ipynb')
