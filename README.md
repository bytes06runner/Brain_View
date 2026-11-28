# Brain View · Vision Neuro

**When can a scientist trust a brain decoder?** Vision Neuro is an open, real-data research workspace. It replays measured neural recordings from **mice, a monkey and a human participant**, fits decoders to them, and tests when those decoders can and cannot be trusted. Every number comes from public recordings. Every headline is re-derived by a second, independent implementation. Negative results are reported as plainly as positive ones.

It ships with an offline interactive viewer:

| Recording atlas (mouse, IBL) | Synapse explorer (mouse, MICrONS) | Decoder trust (human + monkey, FALCON) |
|---|---|---|
| ![Recording atlas](ibl/viewer/atlas-preview.png) | ![Synapse explorer](ibl/viewer/cell-preview.png) | ![Decoder trust](ibl/viewer/trust-preview.png) |
| Six mice, 4,716 sorted units on a rotatable Allen CCF brain. Replays measured spikes before each choice. | Two reconstructed visual-cortex neurons and the 11 synapses matched between them, from electron microscopy. | Preregistered test of whether a decoder can predict its own accuracy on later days. |

---

## Contents

- [Findings at a glance](#findings-at-a-glance)
- [Quick start](#quick-start)
- [The three studies](#the-three-studies)
- [Repository layout](#repository-layout)
- [Reproducing the results](#reproducing-the-results)
- [How results are kept honest](#how-results-are-kept-honest)
- [Data sources and licences](#data-sources-and-licences)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [References](#references)

---

## Findings at a glance

| Study | Species / data | Question | Result |
|---|---|---|---|
| **1. Active stimulus selection** | Mouse visual cortex, Allen Visual Coding Neuropixels, 3 mice, 153 units | Can choosing which natural images to show next help pick the better encoding model? | **No useful headroom.** A perfect choice could improve on the training-only pick by 0.00427 nats/unit/presentation, below the 0.01 threshold set in advance. The project pivoted. |
| **2. Choice-decoder reliability** | Mouse, IBL Brain-Wide Map / BrainWideBench, 6 mice, 4,716 units, 718 held-out trials | Can a decoder of the mouse's left/right choice flag its own mistakes? | Decoding varied from 51% to 93% balanced accuracy across mice. In two previously unused mice, the experimenter's block prior ranked errors far better than decoder confidence (mean AUROC **0.808 vs 0.524**). No real electrode outage could be corroborated in the public data, so the hardware question stays open. |
| **3. Decoder trust under real drift** | **Human** participant (FALCON H1, 176 ch) and **monkey** (FALCON M1, 64 ch), chronic Utah arrays | Can a decoder tell, from unlabeled neural data alone, how far to trust itself on a later day? | **The preregistered prediction failed in the human:** ρ = −0.015 (p = 0.48) despite ρ = −0.88 in development. **Label-free re-normalisation was a large, replicated win:** R² 0.033 → 0.176 (human, 14/14 blocks, p = 0.00012) and −1.81 → 0.42 (monkey, 3/3). Removing drifted channels was no better than removing random ones. |

Full write-ups: [Allen pilot](research/results.md) · [IBL study](ibl/real/handoff.md) · [Decoder trust](trust/results.md) · [Project review and rating](research/claude-review.md)

---

## Quick start

### View the interactive atlas (no install beyond Python)

```bash
git clone https://github.com/bytes06runner/Brain_View.git
```

```bash
cd Brain_View
```

```bash
python3 -m http.server 8765 --bind 127.0.0.1 --directory ibl/viewer
```

Open <http://127.0.0.1:8765/> for the recording atlas, `/cell.html` for the synapse explorer and `/trust.html` for decoder trust. All data the viewer needs is bundled (`*-data.js`), so no network access or account is required.

### Set up the analysis environment

The validated environment is **Python 3.12** with the pinned packages in [`requirements.lock`](requirements.lock) (NumPy, SciPy, scikit-learn, h5py, pandas, PyTorch, matplotlib). With [uv](https://github.com/astral-sh/uv):

```bash
uv venv --python 3.12 .venv
```

```bash
uv pip install --python .venv/bin/python -r requirements.lock
```

Everything here runs on a laptop CPU; a MacBook Air M5 with 16 GB was used. Raw recordings are downloaded into `data/`, which is git-ignored.

---

## The three studies

### 1 · Allen visual-cortex pilot (`src/`, `pilot`, `runs/`, `research/`)

Two encoding models for VISp neurons were fitted on natural scenes: a local orientation model and one with surround context. The pilot then replayed real recorded presentations to test whether disagreement-driven image selection beats uniform sampling at choosing between them. Split-half ranking agreement averaged 79%. Most units had near-tied models, and the measured headroom fell below the declared practical threshold. Per the protocol, the project pivoted before confirmation. [Results](research/results.md) · [Prior-art decision](research/decision.md) · [Independent audit](audit/independent.md)

### 2 · IBL mouse choice decoding and error warnings (`ibl/`)

One balanced L2-logistic decoder per session predicts the mouse's choice from population spikes before movement onset. Features and penalty were chosen inside the official training split with chronological folds. The official test labels stay sealed. Error-warning scores were preregistered and compared on two unused animals. A separate hardware audit decoded raw 30 kHz AP voltage around candidate low-spiking windows (4.8 M channel samples) and screened 31 probes for sustained attenuation. It found no corroborated outage. [Protocol](ibl/real/plan.md) · [Methods](ibl/real/methods.md) · [Warning results](ibl/reliability/results.md) · [Hardware audit](ibl/real/hardware_audit.md)

### 3 · Decoder trust in human and monkey motor cortex (`trust/`)

This study moves the reliability question to chronic implants, where recording drift between days is routine and measurable.

- **Decoder:** ridge regression on 600 ms of causal spike-count history, the length of FALCON's Wiener-filter baseline.
- **Development:** held-in days only, by forward chaining. All choices were frozen and SHA-256 locked before any later day was opened.
- **Candidate label-free scores:** Gaussian KL in PCA space (MINDFUL-inspired), median channel rate shift, manifold residual, output power, ensemble disagreement, and two re-normalisation self-consistency scores.
- **Controls:** days since calibration; a constant predictor; random removal of the same number of channels (200 draws); a labelled refit on new-day data.

| Endpoint | Human H1 (14 blocks, 7 days) | Monkey M1 (3 blocks, 3 days) |
|---|---|---|
| Trust score vs accuracy, Spearman ρ | **−0.015** (p = 0.48), failed | +0.50 (n = 3, descriptive) |
| Days elapsed vs accuracy | −0.035 | −1.0 |
| Mean R², frozen → label-free deployed | 0.033 → **0.176** (14/14) | −1.81 → **0.39** (3/3) |
| Re-normalisation only | 0.174 | **0.420** |
| Drifted vs random channel removal | +0.004 (p = 0.057) | −0.016 |

Why the trust score failed: in development, fitting on more calibration days both lowered the drift score and raised accuracy, which inflated the correlation. With the training set held fixed, the link was weak. [Results](trust/results.md) · [Protocol](trust/protocol.md) · [Amendment](trust/amendments.md) · [Prior work](trust/prior-work.md)

---

## Repository layout

```
.
├── README.md                     ← you are here
├── CLAUDE_HANDOFF.md             research log and next steps for continuing sessions
├── Vision_Research_Desktop_Brief.md   original project brief (design history)
├── requirements.lock             pinned Python environment
├── pilot                         stage runner for the Allen pilot
├── src/                          Allen pipeline: download, ingest, features, fit, replay, score, verify
├── runs/<session>/               frozen Allen fits, ledgers and scores per session
├── research/                     Allen results, decisions, figures; project review and rating
├── audit/                        independent checks, provenance, search logs, run logs
├── ibl/
│   ├── fetch.py, start.py, ...   pinned BrainWideBench download with multipart-ETag checks
│   ├── real/                     choice decoders, replication, raw-voltage hardware audit, figures
│   ├── reliability/              preregistered error-warning study and independent verifier
│   └── viewer/                   offline viewer: atlas, synapse explorer, decoder trust, build scripts
└── trust/                        human + monkey decoder-trust study
    ├── fetch.py                  DANDI download with SHA-256 checks
    ├── data.py, core.py          FALCON-compatible loader · decoder, trust scores, triage
    ├── develop.py                held-in development, writes frozen.json
    ├── evaluate.py               held-out scoring; refuses to run if locked files changed
    ├── verify.py                 independent re-implementation of headline numbers
    ├── viewer_build.py           packages results for ibl/viewer/trust.html
    └── protocol.md, results.md, amendments.md, prior-work.md, *.json, blocks.csv
```

---

## Reproducing the results

### Decoder trust (about 15 minutes on CPU, 0.4 GB download)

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

Re-running `develop.py` reproduces `frozen.json` byte for byte. `evaluate.py` checks every hash in `trust/preregistration_amendment1.sha256` first.

### IBL mouse studies

Sessions are pinned in `ibl/eval_inventory.json` and fetched with `ibl/fetch.py`, which checks byte size and multipart ETag. The upstream benchmark code is expected at `data/ibl/upstream`, revision `a60f41fb`. Main entry points:

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python ibl/reliability/run.py
```

```bash
.venv/bin/python ibl/real/verify.py
```

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python ibl/reliability/verify.py
```

```bash
.venv/bin/python ibl/reliability/operating_point.py
```

Raw-voltage, atlas and browser checks need extra tools. They are listed in [ibl/real/README.md](ibl/real/README.md) and [ibl/viewer/README.md](ibl/viewer/README.md).

### Allen pilot

```bash
./pilot setup
```

Then, for each session ID `715093703`, `719161530` and `721123822`, run `./pilot download ID`. Run `./pilot features` once. Then, per session in order, run `fit`, `replay`, `score`, `diagnostics` and `verify`, and finish with `./pilot report`. Each stage records code, configuration, input and output SHA-256 values under `audit/provenance`. A changed hash forces the downstream stages to rebuild.

---

## How results are kept honest

- **Real data only.** No synthetic neural responses, injected faults or fabricated labels appear in any reported result.
- **Freeze, then look.** Protocols and parameters are written before evaluation data are opened, and the decoder-trust study is SHA-256 locked with UTC timestamps. Amendments are logged with what changed and why, and pre-amendment outputs are kept.
- **Independent verification.** Every study has a second implementation that recomputes headline numbers from raw events. In the trust study, it caught a real binning bug (unsorted spike times in the monkey files) before the results were published. [Amendment 1](trust/amendments.md)
- **Sealed test sets.** Official IBL TS1 test labels and FALCON's blinded evaluation split were not used.
- **Animal and person as the unit.** Results are reported per animal or participant, with denominators, and failures are kept in the tables.

---

## Data sources and licences

| Source | Used for | Terms |
|---|---|---|
| [FALCON H1, DANDI 000954](https://dandiarchive.org/dandiset/000954) · University of Pittsburgh RNEL | Human intracortical recordings | CC-BY-4.0 tag **plus a data-use agreement on the DANDI page that prohibits redistribution and re-identification**. This repo therefore publishes only aggregate H1 results; sample-level H1 signals stay in git-ignored local files. |
| [FALCON M1, DANDI 000941](https://dandiarchive.org/dandiset/000941) | Monkey M1 + EMG | CC-BY-4.0 |
| [IBL BrainWideBench](https://registry.opendata.aws/ibl-brain-wide-bench/) / [Brain-Wide Map](https://docs.internationalbrainlab.org/notebooks_external/2025_data_release_brainwidemap.html) | Mouse Neuropixels, behaviour, raw AP | IBL open data terms |
| [Allen Brain Observatory Visual Coding Neuropixels](https://allensdk.readthedocs.io/en/v2.16.2/_static/examples/nb/ecephys_data_access.html), [Allen CCF 2017 meshes](https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/) | Allen pilot; atlas meshes | Allen Institute terms of use |
| [MICrONS cubic millimetre, v661](https://www.microns-explorer.org/cortical-mm3) | Synapse explorer | CC-BY-4.0 |

The natural-scene images used in the Allen pilot come from third-party collections whose redistribution rights were not established. They stay in the local `data/` cache and are **not** in this repository. Raw recordings are downloaded on demand and are not redistributed here.

This repository has no licence file yet, so default copyright applies until one is chosen.

---

## Limitations

- The trust study has one human participant and one monkey. Human blocks are short (about 47 s), and the H1 task is open-loop attempted movement, not closed-loop BCI control.
- The decoders are deliberately simple and linear. Pretrained neural foundation models (NDT2/3, POYO, NEDS) have not yet been tested.
- The IBL decoders are trained and scored within each animal, aligned to a known movement onset. The six mice are a convenience sample.
- No acquisition-verified electrode outage exists in the analysed mouse data, so hardware-failure warnings remain untested.
- The MICrONS viewer is anatomical reference material from a different animal. It contributes no observations to the IBL analyses.

---

## Roadmap

1. **Scale decoder trust:** add FALCON H2 (human handwriting, many more days) and M2. Train pretrained neural models on Kaggle GPU and test whether model uncertainty succeeds where rate statistics failed.
2. **Stronger label-free adaptation:** compare NoMAD-style latent alignment and HMM recalibration, and submit to FALCON's blinded EvalAI split.
3. **Human vision:** decode image categories from human medial-temporal single neurons (DANDI 000004 and 000469) inside the same trust framework.
4. **Paper:** build a claims-to-evidence table and regenerable figures, and get an external reproduction of one headline from raw data.

---

## References

- Karpowicz et al. *Few-shot Algorithms for Consistent Neural Decoding (FALCON) Benchmark.* NeurIPS 2024 Datasets & Benchmarks. [link](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8c2e6bb15be1894b8fb4e0f9bcad1739-Abstract.html)
- Pun et al. *Measuring instability in chronic human intracortical neural recordings towards stable, long-term brain-computer interfaces.* Communications Biology 2024. [link](https://pubmed.ncbi.nlm.nih.gov/39433844/)
- International Brain Laboratory. *A brain-wide map of neural activity during complex behaviour.* Nature 2025. [link](https://doi.org/10.1038/s41586-025-09235-0)
- Zhang et al. *Neural Encoding and Decoding at Scale (NEDS).* ICML 2025. [link](https://arxiv.org/abs/2504.08201)
- DiMattina & Zhang. *Adaptive stimulus optimization for sensory systems neuroscience.* 2013. [link](https://pmc.ncbi.nlm.nih.gov/articles/PMC3674314/)
- MICrONS Consortium. *Functional connectomics spanning multiple areas of mouse visual cortex.* [data](https://www.microns-explorer.org/cortical-mm3)

More sources, with notes on how each relates to this work: [trust/prior-work.md](trust/prior-work.md), [research/decision.md](research/decision.md), [ibl/prior-work.md](ibl/prior-work.md).
