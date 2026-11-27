# First channel-loss run · 27 November 2026

The Allen pilot passed its repository integrity check, exact spike-window fixture, all three ledger verifications and report reconstruction after the apparent interruption. Its paired effect remained 0.0001636864584 nat per unit per presentation. The earlier independent review also reproduced the figure from raw spikes.

## IBL result

The released NDT Stitch encoder ran on one real mouse recording, 2d9bfc10-59fb-424a-b699-7c42f86c7871. Its 1,208 sorted units occupied 292 peak sites on a single probe. The full recording matched the publisher's multipart checksum and the model matched its published SHA-256. The short adaptation used 96 clean training trials. The three conditions below use the same 120 validation trials. Every block or random mask covers 32 sites. The block spans raw indices 279 through 310. Recorded axial coordinates were monotonic with site index.

| Condition | Units removed | Validation spikes removed | Wrong choices | Balanced accuracy | Confidence AUROC for detecting errors |
|---|---:|---:|---:|---:|---:|
| Clean | 0 | 0 | 58/120 | 0.508 | 0.694 |
| Contiguous | 99 | 26,571 | 58/120 | 0.508 | 0.679 |
| Random | 120 | 47,652 | 50/120 | 0.576 | 0.605 |

The classifier predicted the same choice on 119 of 120 clean trials, although the validation labels comprised 61 choices of one type and 59 of the other. A confidence score can rank errors under that class bias even when the classifier has little value. The block-minus-random error AUROC contrast was +0.073. A within-session paired, eight-trial-block bootstrap produced a 95% percentile interval of −0.029 to +0.186. The interval conditions on these particular masks and covers zero. The random mask removed substantially more spikes. Neither mask demonstrates loss of behavioral accuracy in this run.

**Two post-hoc checks.** A logistic readout trained on total spike counts from the same 96 trials achieved 0.577 clean balanced accuracy. A separate probability calibration fit on all 159 unused training trials left the pretrained decoder's clean balanced accuracy at 0.508 and changed the ordering of the two outage AUROCs. The raw checkpoint result is retained in pilot_result.json. These diagnostics used validation results already seen when choosing which problem to investigate. The official test labels were never read.

**Decision.** The released data, physical masks and checkpoint work end to end. This one-session run provides insufficient evidence for a reliable outage alarm or a breakthrough. Before expanding the outage comparison, establish clean two-class decoding with the upstream session fine-tuning procedure and compare to the linear control. Use separate development data to choose calibration. Reserve fresh sessions and multiple block positions for evaluation. Distinguish equal channel count from equal unit count and spike loss.

Trial-level evidence is in validation_predictions.csv and calibrated_predictions.csv. check_results.py independently recomputes mistakes and error AUROC from saved probabilities. Reproduction settings are in README.md.
