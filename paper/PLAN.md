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

## What the held-out data now says (29 Nov, NOTEBOOK E9–E13)

- **The problem is big.** A decoder trained on days 0–65 and frozen goes from 10.8% to **57.5%** phoneme error over days 70–611. Error rises steadily with time (ρ = 0.91) and reaches about 70% after day 300.
- **Confidence-gated self-training has no safety guarantee under drift.** A threshold that admits pseudo-labels at ≤10% error in calibration admits them at **41%** error in deployment. This is the hidden assumption behind CORP/ALIGN, and it fails.
- **No per-sentence label-free signal rescues a badly drifted decoder.** We tested entropy, lexical validity (CMU dictionary) and emission rate. Above about 50% error, even an oracle's best 10% of sentences have 13% error.
- **Design consequence.** Track drift continuously while error is low (days 70–100: 22%), with decoder-independent admission evidence and a rollback gate. A session-level monitor (entropy, calibration-fitted) flags 22 of 24 bad sessions with no false alarms. It can tell the clinician when a short supervised recalibration is unavoidable.
- **Pitch.** *A BCI that knows when it can recalibrate itself and when it must ask.* It does label-free maintenance with bounded pseudo-label error, a do-no-harm gate, and an explicit request for a brief recalibration, which minimises patient calibration time subject to accuracy.

## Compute

- **Training.** The base model trained on Colab (to batch 8,000) and then on Kaggle (T4, fp16; 6.2 h).
- **Experiments.** Kaggle, 2 × T4, with the arms running concurrently. Kaggle is shared with the user's other projects, so jobs run one at a time.
- **Analysis.** Mac CPU: decoding all 1,426 val sentences takes about 1 minute.

## Milestones

| # | Deliverable | Status |
|---|---|---|
| 1 | T15 verified; released decoder reproduced (PER 0.1019 vs 0.1010) | Done |
| 2 | Drift measurements: day maps, stale-map cost, failed simple fixes | Done (E1–E8) |
| 3 | Chronological protocol hash-locked | Done |
| 4 | Chronological base model trained | Done (val PER 0.107; sha ffb61f3b) |
| 5 | Frozen deployment curve over 546 days (`chrono_eval.py`) | Done: 0.108 → 0.575; reproduced locally, sentence-for-sentence |
| 6 | Label-free maintenance method, chained across 30 sessions, against frozen and supervised | Queued on Kaggle: arms naive, selfcal, selflex (exploratory, A1), supervised, sup20 |
| 7 | Independent re-implementation of headline numbers | — |
| 8 | Replication on T5 handwriting (FALCON H2, 26 days over 509, downloaded) | Protocol locked (`h2_protocol.md`); job built and smoke-tested; queued after T15 |
| 9 | Paper draft, figures from code, viewer page | — |

## Risks

- A single speech participant. Mitigation: replicate on T5 handwriting, and add T12 if its data can be downloaded.
- Offline replay. Mitigation: chained session-by-session simulation using only past information.
- The label-free method may not close much of the gap. That is still a publishable, well-measured negative, but the main-track pitch needs a positive method.
