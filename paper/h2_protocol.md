# Chronological protocol: H2 handwriting decoder (participant T5), confirmatory replication

This protocol was written on 29 Nov 2026, **before any H2 decoder was trained** and before any H2 decoding result existed.

**What had already been seen.**
- The raw data: session dates, trial counts, character set, and the speaking/writing rate.
- The T15 results so far: frozen-decoder deployment results and signal analyses (NOTEBOOK E9 to E13). No T15 self-calibration result existed when this was written.

**Purpose.** To test, on a second participant, a second modality and a second lab recording setup, whether the T15 findings replicate. Only the questions below count as confirmatory.

## Data

- **Source.** FALCON H2, DANDI 000950 version 0.241029.1403, licence CC-BY-4.0. Every asset is hash-listed in `trust/manifest_h2.json`.
- **Conversion.** `h2_convert.py` puts the data into the T15 on-disk format. The input is threshold crossings in 20 ms bins, z-scored within each session using that session's own neural data. No labels are involved.
- **Classes.** 31 characters plus the CTC blank.
- **Sealed data.** FALCON's sealed evaluation data is not used.

| Period | Sessions | Role |
|---|---|---|
| Calibration | First 10 held-in sessions, 2022-05-18 to 2022-06-22 (days 0–35) | Training. Every 5th calibration trial, plus each session's minival, is held out as calibration val. This val set is used for checkpoint selection, capacity selection and the self-calibration threshold tau. |
| Deployment | 11 held-in sessions, 2022-09-01 to 2023-02-28 (days 106–286) | Never used for training the base model. The even-index trials form the `train` split, which is unlabeled for label-free arms. The odd-index trials plus minival form `val`, which is scored. |
| Late deployment | 5 held-out-calib sessions, 2023-04-17 to 2023-10-09 (days 334–509), 3 sentences each | Scored for the frozen decoder only. There is too little data for adaptation. |

## Base model

- **Architecture and training.** The same official GRU/CTC architecture and trainer used for T15: `nejm-brain-to-text` commit `980a5b7`, plus `patch_trainer.py`. The settings that change are n_input_features = 192, n_classes = 32, sessions, the dataset path, mixed precision and the training length.
- **Capacity selection.** Two capacities are trained:
  - the official 5 × 768;
  - a smaller 3 × 512, because there is about 30 times less training data than T15.

  The capacity with the lower calibration val character error rate (CER) is used for everything that follows. This selection is made **before** any deployment session is decoded.
- **Training length.** Fixed in the job before it runs.

## Arms

- **What runs.** `selfcal.py`, unchanged from T15 apart from three things:
  - N_CAL is 10;
  - the `selflex` word check uses character words: decoded text is split at the space symbol and the period, and every word must be a CMU dictionary word;
  - `sup20` is replaced by `supervised`, because the `train` split has only 12 sentences.
- **Arms:** frozen, naive, selfcal, selflex and supervised.
- **Configuration.** The T15 configuration is reused as is, with no H2 tuning: alpha = 0.10, lr_map 3e-4, lr_gru 1e-5, 3 epochs, anchor 1.0, kappa 0.85.

## Confirmatory questions and what counts as replication

1. **Drift cost.** Frozen deployment CER is higher than calibration val CER. The question is replicated if the pooled deployment CER is at least 1.5 times the calibration CER.
2. **Confidence breaks under drift.** For the tau that controls admitted calibration-val CER at 0.10 or below, admitted deployment CER exceeds 0.10. This is reported pooled and per session.
3. **Safe self-calibration.** `selflex` and `selfcal`, chained through the deployment sessions:
   - (a) The pooled deployment CER is lower than frozen.
   - (b) No session is worse than frozen by more than 0.02 absolute CER. This is the do-no-harm criterion.
   - (c) The share of the frozen-to-supervised gap that is recovered is reported for each arm.
   - (d) `naive` is reported as the unguarded comparison.

Results are reported for every session, together with the worst session. The answer to each question is reported whether it comes out positive or negative.

## Amendment H2-A1 (29 Nov 2026, before any H2 training)

`model_io.Decoder.forward` hardcoded 512 input features (T15). It now uses the input's own width. T15 behaviour is unchanged. The updated hashes are appended to `h2_protocol.sha256` as a second block; the first block is kept.

## Amendment H2-A2 (29 Nov 2026, before any H2 training)

A local CPU smoke test (4 batches, nothing learned: CER 0.99) found that the official loader recognises only session folders named `t15.`/`t12.`. `kaggle/h2_patch_dataset.py` adds the `h2.` prefix (one line in `dataset.py`); no other behaviour changes. The smoke test also exercised capacity selection, frozen evaluation and `selflex`; the selection script's calibration CER equalled the trainer's own validation PER (0.9944).

## Amendment H2-A3 (29 Nov 2026, before any H2 training)

**Context.** On T15, the locked self-calibration recipe (lr_map 3e-4, 3 epochs) turned out to be a weak update: even supervised recalibration was limited by it (E14). T15 amendment A2 chose a stronger recipe on T15 sessions 15–17 only (lr_map 1e-3, 10 epochs, lr_gru 1e-5); E15 gives the T15 results. No H2 model or H2 result exists yet.

**Primary analysis unchanged.** The confirmatory questions are answered with the locked recipe, exactly as above.

**Added secondary analysis.** naive, selfcal, selflex and supervised are also run with the T15-A2 recipe **applied unchanged**, with no H2 tuning (`SELFCAL_CFG`, output tag `_A2recipe`). It is reported as secondary. It asks whether the T15 conclusions hold on a second participant: labelled updates work, label-free arms do not, unguarded self-training harms.

**Engineering.** Deployment jobs now run at most two per GPU. That is an out-of-memory guard and changes no result. `selfcal.py` gained only additive options (`SELFCAL_CFG`, `SELFCAL_MAXSESS`, `SELFCAL_TAG`, the `ask20` arm, and a monitor column); its default recipe and the primary arms are unchanged. A local CPU smoke test on H2-format data exercised the secondary path (selflex and supervised, with the update step run).
