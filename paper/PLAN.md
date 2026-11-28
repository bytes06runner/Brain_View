# Paper plan — a speech BCI that keeps itself calibrated

**Working title.** *Calibration-free maintenance of an intracortical speech neuroprosthesis over 20 months.*

**Target.** NeurIPS 2027 main track (deadline about mid-May 2027), with ICML 2027 if results land earlier. Fallback: a NeurIPS workshop on neural data and BCIs. Evidence for the choice: [the research report](../reports/Human%20iBCI%20paper%20directions.md) and [the invention landscape](landscape.md). Running record of results: [NOTEBOOK.md](NOTEBOOK.md).

## Patient problem

Speech BCIs stay accurate only because the participant keeps reading prompted sentences to recalibrate. On T15's 20 months of data, skipping one recalibration makes the median session decode **1.61× worse** (IQR 1.19–2.31). Using a months-old input map makes it **4.1× worse** overall. Label-free statistics matching (mean/SD, covariance) recovers **0%** of that loss (NOTEBOOK E4). Every calibration minute is time an ALS patient isn't talking to their family.

## Why existing fixes fall short

- **Alignment methods.** NoMAD/CycleGAN underperform a frozen decoder on human FALCON data. Distribution matching compounds errors over years.
- **Self-training on own outputs.** CORP/ALIGN have no bound on how many wrong labels get in. We reproduced the failure: self-training hurt on T15 (E5).
- **Task-structure inference.** The HMM method (patent PCT/US2023/070758) needs on-screen targets, which speech doesn't have.
- **Bigger models.** NDT3's authors state scale won't fix sensor variability.
- **Second-order statistics.** They cannot identify mixing between channels, which is what drifts (E3).

## Claims to test (chronological protocol, hash-locked 2026-11-28T09:37:07Z)

1. **Cost of no recalibration on genuinely unseen days.** Decoder trained on days 0–65 only, frozen through day 611.
2. **Label-free maintenance.** Using only the participant's everyday attempts, a method recovers a stated share of the gap to supervised recalibration and is **never worse than frozen**, on every session and the worst session. Candidate ingredients, each justified by our measurements:
   - output-side confidence, which works in-distribution (AUROC 0.83, E2);
   - admission of self-generated labels only under a bounded error rate;
   - small frequent updates rather than large jumps;
   - a language prior;
   - a rollback rule.
3. **Mechanism.** What drifts, and how fast: day-map structure, the effect of the gap since last use, and signal ageing (E1, E3).

## Compute

The base model trains on Google Colab (Tesla T4, fp16 mixed precision, about 10 h, checkpointed to Drive). Evaluation and analysis run on the Mac CPU/MPS. Adaptation experiments run on Colab.

## Milestones

| # | Deliverable | Status |
|---|---|---|
| 1 | T15 verified; released decoder reproduced (PER 0.1019 vs 0.1010) | Done |
| 2 | Drift measurements: day maps, stale-map cost, failed simple fixes | Done (E1–E8) |
| 3 | Chronological protocol hash-locked | Done |
| 4 | Chronological base model trained | **Running** on Colab |
| 5 | Frozen deployment curve over 546 days (`chrono_eval.py`) | Script ready |
| 6 | Label-free maintenance method, chained across 30 sessions, against frozen and supervised | Next |
| 7 | Independent re-implementation of headline numbers | — |
| 8 | Replication on T5 handwriting (FALCON H2, 26 days over 509, downloaded) | — |
| 9 | Paper draft, figures from code, viewer page | — |

## Risks

- A single speech participant. Mitigation: replicate on T5 handwriting, and add T12 if its data can be downloaded.
- Offline replay. Mitigation: chained session-by-session simulation using only past information.
- The label-free method may not close much of the gap. That is still a publishable, well-measured negative, but the main-track pitch needs a positive method.
