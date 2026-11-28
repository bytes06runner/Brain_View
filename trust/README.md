# Decoder trust study (human + monkey)

Real FALCON intracortical recordings. One human participant (H1) and one monkey (M1). The preregistered question: can a decoder predict its own accuracy on a later day from unlabeled neural data? Start with [results.md](results.md). The design is in [protocol.md](protocol.md), [amendments.md](amendments.md) records the binning fix, and [prior-work.md](prior-work.md) covers the literature. The viewer page is [ibl/viewer/trust.html](../ibl/viewer/trust.html).

## Reproduce (MacBook, CPU, about 15 minutes total)

From the project root, using the project's Python 3.12 environment. No extra packages are needed beyond `requirements.lock` (h5py, numpy, scipy, scikit-learn).

```bash
.venv/bin/python trust/fetch.py h1 m1
```

```bash
OPENBLAS_NUM_THREADS=8 .venv/bin/python trust/develop.py
```

```bash
OPENBLAS_NUM_THREADS=8 .venv/bin/python trust/evaluate.py
```

```bash
OPENBLAS_NUM_THREADS=8 .venv/bin/python trust/verify.py
```

```bash
.venv/bin/python trust/viewer_build.py
```

`fetch.py` downloads about 0.4 GB into `data/falcon/` and checks every file against its DANDI SHA-256. `develop.py` opens held-in files only and rewrites `frozen.json` and `development.json`. Re-running it reproduces the frozen file byte for byte. `evaluate.py` refuses to run if any hash in `preregistration_amendment1.sha256` has changed. `verify.py` is a separate implementation (np.histogram binning, sklearn Ridge) of the headline numbers. It writes `verification.json`.

## Files

| File | Contents |
|---|---|
| `manifest_h1.json`, `manifest_m1.json` | DANDI dandiset, version, asset IDs, sizes, SHA-256 |
| `data.py`, `core.py` | Loader (FALCON binning) · decoder, trust scores, channel triage |
| `development.json` | Every held-in forward-chaining pair, all candidate scores, triage grid |
| `frozen.json`, `preregistration*.sha256` | Frozen choices and hash locks with UTC times |
| `results.json`, `blocks.csv`, `viz.json` | Held-out endpoints, one row per block, viewer traces and channel shifts |
| `*_pre_amendment1.*` | Outputs before the M1 spike-sorting fix, kept for audit |
