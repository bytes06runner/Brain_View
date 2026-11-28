# Chronological protocol — T15 speech decoder trained on the first 65 days only

Written 28 Nov 2026, **before** the chronological model was trained or any deployment-period result existed. The released decoder's results (NOTEBOOK E0–E8) are exploratory and were measured with a model that had seen every session.

## Split (fixed)

| Period | Sessions (index, date) | Role |
|---|---|---|
| Calibration | 0–14, 2023-08-11 → 2023-10-15 (days 0–65), 3,436 train sentences | Training. Val splits of sessions 1–14 are used for checkpoint selection, as in the official recipe. |
| Deployment | 15–44, 2023-10-20 → 2025-04-13 (days 70–611), 30 sessions | **Never used for training the base model.** Per session: the `train` split is the participant's everyday attempts, available to label-free methods as *neural data only*. The `val` split is scored. Supervised references may also use the `train` labels, clearly marked. Official `test` splits remain unused. |

## Base model

The official GRU recipe (repository `Neuroprosthetics-Lab/nejm-brain-to-text`, commit `980a5b7`, `rnn_args.yaml`). Only the session list, dataset path, GPU index, mixed-precision flag and training length change. Training length is set from a measured speed probe so the run fits one Kaggle GPU session; the schedule length matches the run length. Kaggle reads the files from a public mirror (`paulnkamau/brain-to-text-25-data`). Before training, every file is checked against `t15_hdf5.sha256`, computed from the Dryad-verified zip.

## Questions for the deployment period

1. **Cost of no recalibration.** Phoneme error rate on each deployment session when frozen. A new day uses the most recent calibration day's input map.
2. **Supervised reference.** The same base model with the new session's day map (and optionally the whole model) fine-tuned on that session's `train` labels.
3. **Label-free maintenance.** Methods that see only deployment neural data, applied chained session after session, scored on `val`. Primary summary: the share of the gap between frozen and supervised that each method recovers. Report every session and the worst session. A method that is worse than frozen on any session must be reported as such.

Thresholds and method hyperparameters will be chosen on calibration-period data or on the first three deployment sessions (15–17, 10 days). Those sessions are then excluded from the headline summary.
