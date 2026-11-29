# Brain View · Vision Neuro

**Can a speech brain–computer interface keep itself working, and know when to ask for help?**

People with paralysis can now speak through an implant: electrode arrays in motor cortex record attempted speech, and a neural network turns it into text. But brain signals drift from day to day, so decoders lose accuracy unless the user regularly reads out labelled sentences to recalibrate them. Vision Neuro studies how a decoder can **maintain itself from everyday use alone, never make things worse, and detect when it can no longer fix itself and must request a short recalibration.**

Everything here uses real, public recordings from people with implants. Results are preregistered, re-derived by independent code, and negative results are reported as plainly as positive ones.

> **Status (29 Nov 2026): work in progress, no breakthrough claimed.** Over 20 months a never-recalibrated decoder goes from 10.8% to 57.5% phoneme error. With a properly tuned update recipe, labelled recalibration brings the later sessions from 61.5% to 30.0%, and **20 labelled sentences per session recover about half of the loss**. **Label-free self-maintenance recovered nothing** (E14, E15). Unguarded self-training made 22 of 24 sessions worse, and our safety gates avoided harm only by refusing to update. **A preregistered replication on a second participant (T5, handwriting) confirmed the pattern**: 21.5× drift, labelled recalibration halves the error, label-free self-calibration does nothing, and unguarded self-training does harm. The current focus is the **label budget**: how few labelled sentences, how rarely.
[![Speech BCI viewer](ibl/viewer/speech-preview.png)](ibl/viewer/speech.html)

*The interactive viewer's Speech BCI page: every session over 611 days, each maintenance arm, the confidence failure and the "ask for help" monitor. It runs offline; see [Interactive viewer](#interactive-viewer).*

## Interactive viewer

The viewer needs only Python, and all its data is bundled:

```bash
git clone https://github.com/bytes06runner/Brain_View.git
```

```bash
cd Brain_View
```

```bash
python3 -m http.server 8765 --bind 127.0.0.1 --directory ibl/viewer
```

Open <http://127.0.0.1:8765/speech.html>. The same site holds the earlier studies:

| Speech BCI (human, T15) | Recording atlas (mouse, IBL) | Synapse explorer (mouse, MICrONS) | Decoder trust (human + monkey, FALCON) |
|---|---|---|---|
| [![Speech BCI](ibl/viewer/speech-preview.png)](ibl/viewer/speech.html) | [![Recording atlas](ibl/viewer/atlas-preview.png)](ibl/viewer/index.html) | [![Synapse explorer](ibl/viewer/cell-preview.png)](ibl/viewer/cell.html) | [![Decoder trust](ibl/viewer/trust-preview.png)](ibl/viewer/trust.html) |
| 45 sessions over 611 days. Decoder decay, the maintenance arms, the confidence failure and the recalibration monitor. | Six mice, 4,716 sorted units on a rotatable Allen CCF brain. Replays measured spikes before each choice. | Two reconstructed visual-cortex neurons and the 11 synapses matched between them, from electron microscopy. | Preregistered test of whether a decoder can predict its own accuracy on later days. |

## Figure 1

![Frozen decoder decay and confidence failure](paper/figures/fig1_drift.png)

*Figure 1. A decoder trained on the first 65 days and never updated, applied to the next 20 months (participant T15). **a:** phoneme error rises from 10.8% to 57.5%. **b:** a confidence threshold set on early days to admit sentences with ≤10% error admits sentences with 41% error later on, so the decoder becomes confidently wrong. Regenerate with `paper/fig_drift.py`.*

![Maintenance arms on both participants](paper/figures/fig2_arms.png)

*Figure 2. Maintenance arms chained through deployment on two participants, with the update recipe tuned on T15 sessions 15–17 and applied unchanged to H2. Labelled recalibration (blue, orange) keeps error far below the frozen decoder (gray). Label-free arms do not: the gated arm (green) tracks frozen, and unguarded self-training (yellow) is worse than frozen on most sessions. In panel b the gated arm kept no update, so it lies exactly on top of frozen. H2 has no 20-label arm because each session holds only about 7 labelled sentences. Regenerate with `paper/fig_arms.py`.*

---

## Contents

- [Interactive viewer](#interactive-viewer)
- [Findings so far](#findings-so-far)
- [The method](#the-method)
- [Progress and what is left](#progress-and-what-is-left)
- [Reproducing the results](#reproducing-the-results)
- [How results are kept honest](#how-results-are-kept-honest)
- [Repository layout](#repository-layout)
- [Earlier studies](#earlier-studies)
- [Data sources and licences](#data-sources-and-licences)
- [Limitations](#limitations)
- [References](#references)

---

## Findings so far

**Data.** Participant T15 (ALS, four Utah arrays in speech motor cortex), 45 sessions over 611 days, from the Brain-to-Text '25 release ([Card et al., NEJM 2024](https://www.nejm.org/doi/full/10.1056/NEJMoa2314132); Dryad, CC0). The official decoder recipe ([nejm-brain-to-text](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text), commit `980a5b7`) was retrained on **the first 15 sessions only** (days 0–65). The other 30 sessions (days 70–611) were never used for training. This split was fixed in a [hash-locked protocol](paper/chrono_protocol.md) before the model was trained. Official test splits are unused.

| # | Question | Result |
|---|---|---|
| E9 | What does drift cost without recalibration? | Phoneme error rate (PER) **0.108 → 0.575** (5.3×). By period: days 70–100 0.22, 107–140 0.53, 198–308 0.65, 343–611 0.71. Day-to-PER Spearman 0.91. |
| — | Is that number right? | An [independent re-implementation](paper/verify_frozen.py) (official network forward pass, raw HDF5 reads, separate greedy decoder and edit distance) gives identical edits on **1,426 / 1,426** sentences. |
| E10 | Can decoder confidence pick safe pseudo-labels? | **No guarantee under drift.** An entropy threshold calibrated for ≤10% error admits 94% of early sentences at 0.100, but 32% of later sentences at **0.410**. Confidence-gated self-training methods (e.g. CORP, ALIGN) implicitly assume this holds. |
| E11 | Does "every decoded word is a real word" help? | Somewhat, early on. In sessions 15–20, all-lexical sentences have PER 0.135 vs 0.196 for confidence-admitted ones. After day 100 it stops helping. |
| E12 | What kind of errors appear? | Mostly substitutions. Deletions grow from 2% to 33% of reference length. |
| E13 | Can the system tell when it is in trouble? | **Yes, at session level.** A monitor fitted on early sessions only ([monitor.py](paper/monitor.py)) flags 22 of 24 bad deployment sessions (PER > 0.2) with **0 false alarms**. It underestimates how bad they are (0.36 vs 0.55), so it is a recalibration trigger, not an error meter. |

| E14 | Does label-free self-maintenance recover the lost accuracy? | **Not as first configured.** Across 27 deployment sessions, frozen 0.575 → supervised 0.404. The label-free arms recovered **≤ 3%** of that gap (selfcal 2.7%, selflex 0.6%, naive −0.4%). The do-no-harm gate kept the lexicon variant from harming any session, but selfcal breached the 2-point margin twice and naive four times. With only 20 labels per session, 38% of the gap was recovered. The update recipe turned out to be far too weak (about 15 gradient steps per session), so a tuned re-run under [amendment A2](paper/chrono_amendments.md) is in progress. |

| E15 | Does it work with a properly tuned update? (amendment A2: recipe chosen on sessions 15–17, headline on 18–44) | **No.** Labelled updates now work well: frozen 0.615 → supervised **0.300**, and 20 labels per session → **0.459** (50% of the gap). Without labels: selfcal −1.2%, selflex +0.2%. Unguarded self-training (naive) made **22 of 24** sessions worse. A label-free "do-no-harm" gate is not a harm detector, because self-training lowers output entropy whether or not it helps. The "ask when the monitor fires" arm asked on 21 of 24 sessions: drift here is too fast for asking rarely to pay off. |

| E16 | **Does it replicate on a second participant?** FALCON H2: participant T5, handwriting, different lab setup. [Protocol](paper/h2_protocol.md) locked before any H2 model existed. | **Yes.** Q1 drift: CER 0.022 → 0.463 (**21.5×**). Q2 confidence: criterion met (admitted CER 0.17 > 0.10), but on only 3 of 150 sentences, because this decoder became *less* confident and mostly abstained. Q3 gated self-calibration: no harm, but ≈ 0% of the gap recovered. With the T15-tuned recipe: supervised 0.463 → **0.234**; naive harmed **9 of 11** sessions; one accepted wrong pseudo-label in selfcal worsened 7 of 11 later sessions. [Notebook E16](paper/NOTEBOOK.md) |

**What this means.** No single label-free signal we tested can rescue a badly drifted decoder (even an oracle's best 10% of sentences are 13% wrong once PER passes about 0.5). A useful BCI must therefore **track drift continuously while error is still low** (about 22% in the first month) and **ask for a short recalibration** when its monitor fires.

---

## The method

On each new day the decoder sees only the user's unlabelled attempts, and does the following ([selfcal.py](paper/selfcal.py)):

1. **Admit pseudo-labels with risk control.** It decodes everything and keeps sentences whose entropy is below a threshold tau, calibrated on early labelled data so admitted error is ≤ alpha = 0.10.
2. **Update.** It adapts the day-specific input layer (and lightly the GRU) on half of the admitted sentences, anchored to the previous state.
3. **Do-no-harm gate.** On the held-out half, it accepts the update only if entropy drops *and* the new outputs agree with the old ones (≥ 85%). Otherwise it **rolls back**.
4. **Recalibration request** (in progress). A session-level monitor decides when self-maintenance is no longer safe and a few labelled sentences are needed.

Arms compared over the deployment sessions, chained day after day:

| Arm | What it uses |
|---|---|
| frozen | nothing (lower reference) |
| naive | all its own outputs as labels, no gate |
| selfcal | risk-controlled pseudo-labels + do-no-harm gate |
| selflex | selfcal + every decoded word must be in the CMU dictionary (exploratory on T15, [amendment A1](paper/chrono_amendments.md)) |
| sup20 | 20 true labelled sentences per session (realistic short recalibration) |
| ask20 | selfcal, but uses 20 labels when the session monitor fires (exploratory; ran without its lexicon filter, a disclosed deviation) |
| supervised | all labelled sentences of the session (upper reference) |

The primary summary is the **share of the frozen→supervised gap recovered**, plus every session and the worst one. Any session where a method is worse than frozen by more than 0.02 is reported.

---

## Progress and what is left

| Step | Status |
|---|---|
| T15 data verified, official decoder reproduced, chronological model trained on Kaggle | ✅ done |
| Cost of drift, confidence failure, lexical and error analyses, session monitor (E9–E13) | ✅ done, independently verified |
| Figure 1; scoring scripts committed before the arm results existed | ✅ done |
| Self-maintenance arms on T15, first run (E14) | ✅ done: **negative**, ≤ 3% recovered; update recipe too weak |
| Tuned re-run under amendment A2 (E15) | ✅ done: labelled updates strong, label-free still ≈ 0% |
| **Label-budget study** ([amendment A3](paper/chrono_amendments.md), preregistered and built): 5–40 labelled sentences every 1, 2 or 4 sessions | ⏳ waiting for Kaggle's weekly GPU quota |
| Confirmatory replication on a second participant (T5 handwriting, FALCON H2, E16) | ✅ done: replicated |
| Interactive Speech BCI viewer page | ✅ done |
| [Paper draft](paper/draft.md): safety of self-training under drift, label budget, recalibration trigger; Figures 1–2 | ✏️ first full draft; label-budget section pending |
| Baselines and ablations reviewers expect; paper draft and figures | to do |
| Public results page and clean code release | to do |

Detailed records: [paper draft](paper/draft.md) · [lab notebook](paper/NOTEBOOK.md) · [plan](paper/PLAN.md) · [literature landscape](paper/landscape.md) · [research report on paper directions](reports/Human%20iBCI%20paper%20directions.md).

---

## Reproducing the results

The validated environment is **Python 3.12** with [`requirements.lock`](requirements.lock):

```bash
uv venv --python 3.12 .venv
```

```bash
uv pip install --python .venv/bin/python -r requirements.lock
```

**Data and code.** Download the T15 release (Dryad `doi:10.5061/dryad.dncjsxm85`) into `data/t15/` and check it against [`paper/manifest_t15.json`](paper/manifest_t15.json) and [`paper/t15_hdf5.sha256`](paper/t15_hdf5.sha256). Clone the official decoder repository at commit `980a5b7` into `data/nejm-brain-to-text/`. Other locations can be set with `T15_DATA` and `NEJM_REPO`.

**Training** the chronological model needs a GPU. It ran on Kaggle; the job is generated by [`paper/kaggle/build_resume.py`](paper/kaggle/build_resume.py), and its log is in [`paper/kaggle/train_resume8001.log`](paper/kaggle/train_resume8001.log). The self-calibration arms run with [`paper/kaggle/build_experiments.py`](paper/kaggle/build_experiments.py), and the H2 replication with [`paper/kaggle/build_h2.py`](paper/kaggle/build_h2.py).

**Analyses** run on a laptop CPU, given the checkpoint directory `CK`:

```bash
.venv/bin/python -I paper/chrono_eval.py CK cpu
```

```bash
.venv/bin/python -I paper/verify_frozen.py CK data/t15/hdf5_data_final data/nejm-brain-to-text
```

```bash
.venv/bin/python -I paper/monitor.py
```

```bash
.venv/bin/python -I paper/fig_drift.py
```

```bash
.venv/bin/python -I paper/analyse_arms.py <directory with selfcal_*.csv>
```

Per-sentence results are committed ([`chrono_frozen.csv`](paper/chrono_frozen.csv), [`lexcheck.csv`](paper/lexcheck.csv)), so the monitor, figure and summaries can be regenerated without a GPU.

---

## How results are kept honest

- **Real data only.** No synthetic neural data, injected faults or fabricated labels appear in any reported result.
- **Freeze, then look.** Protocols are SHA-256 locked with UTC timestamps before the data they govern are opened or the models trained ([T15](paper/chrono_protocol.md), [H2](paper/h2_protocol.md)). Changes are logged as amendments with what changed and why, and anything designed after seeing results is labelled exploratory.
- **Independent verification.** Headline numbers are recomputed by separately written code ([verify_frozen.py](paper/verify_frozen.py), [trust/verify.py](trust/verify.py)).
- **Scoring written before results.** The arm analysis was committed before the arm results existed.
- **Sealed test sets.** Official T15 test splits, FALCON's blinded evaluation split and IBL's test labels are not used.
- **Every session reported.** Worst-case sessions and sessions where a method does harm are reported, not only averages.

---

## Repository layout

```
.
├── README.md
├── CLAUDE_HANDOFF.md          running research log and next steps
├── paper/                     current study: self-maintaining speech BCI
│   ├── chrono_protocol.md     hash-locked T15 protocol (+ chrono_amendments.md)
│   ├── h2_protocol.md         hash-locked confirmatory H2 protocol
│   ├── NOTEBOOK.md, PLAN.md   lab notebook (E0–E13…) and plan
│   ├── t15.py, model_io.py    data loader, decoder wrapper around the official GRU
│   ├── chrono_eval.py         frozen deployment evaluation → chrono_frozen.csv
│   ├── verify_frozen.py       independent re-implementation of the frozen result
│   ├── selfcal.py             self-maintenance method and all arms
│   ├── lexcheck.py            CMU-dictionary lexical check
│   ├── monitor.py             session-level recalibration trigger (E13)
│   ├── analyse_arms.py        arm summary vs frozen and supervised
│   ├── h2_convert.py          FALCON H2 → T15 format
│   ├── fig_drift.py, figures/ paper figures
│   ├── speech_viewer_build.py packages results for ibl/viewer/speech.html
│   ├── results/               archived per-session results of each Kaggle run
│   └── kaggle/, colab/        GPU job builders, logs and run info
├── reports/, research_notes/  literature research on human iBCI directions
├── trust/                     earlier study: decoder trust under drift (FALCON H1/M1)
├── ibl/viewer/                offline interactive viewer (speech BCI, atlas, synapses, trust)
├── ibl/                       earlier study: mouse choice decoding
├── src/, pilot, runs/, research/, audit/   earlier Allen visual-cortex pilot
└── requirements.lock
```

---

## Earlier studies

The project began with mouse and monkey data and moved to human speech BCIs once the trust study showed what matters most. These studies are complete and kept as published.

| Study | Data | Result |
|---|---|---|
| Active stimulus selection | Mouse visual cortex, Allen Neuropixels, 3 mice | No useful headroom (0.00427 nats/unit vs a 0.01 threshold set in advance). [Results](research/results.md) |
| Choice-decoder reliability | Mouse, IBL Brain-Wide Map, 6 mice, 4,716 units | The experimenter's block prior ranked decoder errors far better than decoder confidence (AUROC 0.808 vs 0.524). [Results](ibl/reliability/results.md) |
| Decoder trust under drift | Human FALCON H1 and monkey M1, Utah arrays | The preregistered label-free trust score **failed** in the human (ρ = −0.015), but label-free re-normalisation was a large replicated win (R² 0.033 → 0.176 human, −1.81 → 0.42 monkey). [Results](trust/results.md) |

They can be explored in the [interactive viewer](#interactive-viewer).

Reproduction steps for these studies are in [trust/README.md](trust/README.md), [ibl/real/README.md](ibl/real/README.md) and [research/results.md](research/results.md).

---

## Data sources and licences

| Source | Used for | Terms |
|---|---|---|
| [Brain-to-Text '25 / T15, Dryad dncjsxm85](https://doi.org/10.5061/dryad.dncjsxm85) | Current study: speech BCI over 611 days | CC0-1.0 |
| [FALCON H2, DANDI 000950](https://dandiarchive.org/dandiset/000950) | Confirmatory replication: handwriting BCI (participant T5) | CC-BY-4.0 |
| [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict) (commit `0f8072f`) | Lexical check | BSD-2-Clause |
| [FALCON H1, DANDI 000954](https://dandiarchive.org/dandiset/000954) | Trust study, human | CC-BY-4.0 plus a **data-use agreement that prohibits redistribution**. Only aggregate H1 results are published here; sample-level signals stay in git-ignored local files. |
| [FALCON M1, DANDI 000941](https://dandiarchive.org/dandiset/000941) | Trust study, monkey | CC-BY-4.0 |
| [IBL Brain-Wide Map](https://registry.opendata.aws/ibl-brain-wide-bench/), [Allen Visual Coding](https://allensdk.readthedocs.io/), [MICrONS](https://www.microns-explorer.org/cortical-mm3) | Earlier mouse studies and viewer | Their respective open-data terms |

Raw recordings are downloaded on demand into `data/` (git-ignored) and are not redistributed. This repository has no licence file yet, so default copyright applies until one is chosen.

---

## Limitations

- **Two participants, one speech.** The replication participant performed handwriting, not speech, so it tests generality across tasks, not speech specifically. H2 deployment sessions are small (about 14 sentences each).
- Scoring uses greedy phoneme decoding without a language model. Word error with a language model, as used clinically, is not yet reported.
- The deployment data are the released sessions, recorded with periodic clinical recalibration. They show how signals drift, but they are not a closed-loop test of a self-maintaining BCI.
- `selflex` was designed after looking at later-day labels on T15, so on T15 it is exploratory; its confirmatory test is H2.

---

## References

- Card et al. *An accurate and rapidly calibrating speech neuroprosthesis.* NEJM 2024. [link](https://www.nejm.org/doi/full/10.1056/NEJMoa2314132)
- Willett et al. *A high-performance speech neuroprosthesis.* Nature 2023. [link](https://www.nature.com/articles/s41586-023-06377-x)
- Willett et al. *High-performance brain-to-text communication via handwriting.* Nature 2021. [link](https://www.nature.com/articles/s41586-021-03506-2)
- Fan et al. *Plug-and-play stability for intracortical BCIs* (CORP). NeurIPS 2023. [link](https://proceedings.neurips.cc/paper_files/paper/2023/file/83a14a36de4502bac5b580db36e81858-Paper-Conference.pdf)
- ALIGN, semi-supervised cross-session adaptation for speech BCIs. [arXiv 2603.18299](https://arxiv.org/abs/2603.18299)
- Wilson et al. Unsupervised recalibration by HMM target inference. Nature Biomedical Engineering 2025. [link](https://doi.org/10.1038/s41551-025-01536-z)
- Karpowicz et al. *FALCON benchmark.* NeurIPS 2024 Datasets & Benchmarks. [link](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8c2e6bb15be1894b8fb4e0f9bcad1739-Abstract.html)

More sources and how each relates to this work: [paper/landscape.md](paper/landscape.md), [reports](reports/Human%20iBCI%20paper%20directions.md).
