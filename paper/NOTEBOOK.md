# Lab notebook — calibration-free speech BCI (T15)

Real data only: T15, Card et al. NEJM 2024, Dryad dncjsxm85 (CC0). All 4 files were checked against Dryad's SHA-256 (`manifest_t15.json`). 45 sessions, 2023-08-11 → 2025-04-13 (609 days between the first and last sessions with validation data). Everything below was measured on the official *val* splits; official test labels are never used. Status: **exploratory**. Nothing here is preregistered yet.

## 2026-11-28

**E0 · Reproduction.** The released GRU on all 1,426 val sentences gives phoneme error rate (PER) **0.1019**, against 0.1010 stored in the checkpoint. The pipeline matches. `t15.py infer` → `t15_released_val.csv`.

**E1 · Signal ageing.** PER with the decoder trained on those same days: first 5 sessions 0.086, middle 0.094, last 5 sessions **0.194**. Spearman(session PER, days) = 0.29. The recording degrades about 20 months after implant, even under full supervised recalibration.

**E2 · Output-side confidence works in-distribution.** Mean entropy on emitting frames flags sentences with ≥1 phoneme error at AUROC **0.826**, with Spearman 0.667 against sentence PER. Mean max-probability: 0.781. (Contrast: our FALCON input-drift score failed on later days.)

**E3 · Structure of the supervised day maps** (`drift.py layers`). Across the 45 label-trained 512×512 input maps:

| Measure | Value |
|---|---|
| Distance from identity (relative) | 0.40 median |
| Change between consecutive sessions | 0.47 |
| Spearman of map distance vs days apart | 0.58 |
| Dimensions needed to explain 90% of across-day variation | 34 of 45 |
| Effective rank of W−I | about 263 of 512 |
| Diagonal (pure gain) share of W−I | 0.6% |

So the maps differ in high-dimensional, mixing-dominated ways that drift with time. They may also absorb per-session fitting noise.

**E4 · Cost of skipping recalibration** (`daylayer.py`, running; first 8 sessions). PER when decoding with:

| Session | Gap | Own (supervised) | Previous map | First map | Mean of others | Re-norm | CORAL |
|---|---|---|---|---|---|---|---|
| 08-13 | 2 d | 0.080 | 0.209 | 0.209 | 0.228 | 0.212 | 0.235 |
| 08-18 | 5 d | 0.063 | 0.092 | 0.207 | 0.166 | 0.093 | 0.091 |
| 08-20 | 2 d | 0.048 | 0.075 | 0.242 | 0.194 | 0.077 | 0.074 |
| 09-01 | 5 d | 0.037 | 0.075 | 0.211 | 0.107 | 0.075 | 0.077 |
| 09-24 | 21 d | 0.076 | 0.234 | 0.284 | 0.138 | 0.234 | 0.223 |

What this shows:
- Skipping calibration costs 1.1–3×, more after longer gaps.
- Months-old maps cost 3–4×.
- Label-free statistics matching (mean/SD, full covariance) recovers nothing.

Why it can't work, mathematically: second-order statistics identify a linear map only up to an orthogonal rotation. Matching covariance cannot resolve how channels mix, and mixing is what the supervised maps learned (E3).

**E4 final (all 41 sessions with val, 1,426 sentences per condition).**

| Condition | Overall PER |
|---|---|
| Own | 0.102 |
| Previous map | 0.171 |
| First map | 0.418 |
| Mean of others | 0.242 |
| Re-norm | 0.170 |
| CORAL | 0.176 |

- Median per-session error ratio, stale/own: **1.61** (IQR 1.19–2.31).
- The ratio grows with days since the previous session: Spearman 0.38.
- Median share of the gap recovered: re-norm 0.00, CORAL −0.05, mean map −1.18.

`daylayer.csv` holds every sentence × condition.

**E5 · Naive self-training fails on a large error.** Session 08-13 (stale PER 0.209): fitting the day map to its own top-50%-confident greedy outputs (3 rounds, CTC, L2-anchored) gave 0.217, worse than stale. The confirmation-bias failure reproduced.

**E6 · Phoneme LM anchoring is weak.** A 4-gram phoneme LM built only from earlier sessions, with all of the test session's sentences excluded (8.9% of sentence–session pairs repeat a sentence from an earlier session):
- Session 09-24 stale: 0.234 → 0.204 (α 1.0, β 1.5).
- Session 08-13 stale: worse (built from one earlier session only).
- Own maps: 0.076 → 0.067.

Phonotactics alone is a thin prior; the official system relies on a word-level LM.

**E7 · Short-gap self-training also hurt, but the optimiser was at fault.** Pseudo-label self-training (q = 0.5, 3 rounds, Adam lr 3e-3), stale → adapted, own map shown for reference:

| Session | Stale | Self-trained | Own |
|---|---|---|---|
| 08-18 | 0.092 | 0.119 | 0.063 |
| 08-20 | 0.075 | 0.089 | 0.048 |
| 09-01 | 0.075 | 0.081 | 0.037 |

**E8 · Control with true labels** (session 08-18, same update rule, 1 round × 3 epochs on 197 train sentences), stale 0.092 and own 0.063:

| Learning rate | PER |
|---|---|
| 3e-3 | 0.103, worse even with true labels, so the E5/E7 setting was broken |
| 3e-4 | 0.085 |
| 3e-5 | 0.086 |

Conclusion: updating only the day map of the released, jointly trained network recovers about 25% of the recalibration gap *even with labels*. This testbed caps what any label-free day-map method can show. The decisive test needs a decoder trained chronologically (early days only, Kaggle GPU), where adaptation can touch more than the input map and the evaluation is a genuine future.

More E4 rows:
- Session 11-26 (7-day gap): own 0.049, stale 0.212 (4.3×), CORAL 0.234.
- Session 11-19: own 0.014, stale 0.034, CORAL 0.022. CORAL sometimes helps; most often it does not.

## Working hypothesis

Self-training amplifies errors when the starting error is high (E5) but may contract when it is low. If so, the clinical recipe is **continuous, small-step tracking**: update during every session of daily use so the decoder never drifts far, with an admission rule that bounds pseudo-label error, rather than one large jump after a gap. Test: sessions with short gaps (E7, running).

## Next

1. Finish E4 over all 44 sessions. Run E7, short-gap self-training.
2. If E7 recovers the gap: chained label-free tracking through all 20 months against frozen and supervised references. Derive the contraction condition (admitted-label error vs recovery).
3. Add a word-level anchor: CMU lexicon plus a small open LLM rescorer that fits the Mac/Kaggle.
4. True held-out test: retrain the GRU chronologically on Kaggle (the released core saw every session, so E4–E7 isolate the day map only).

## 2026-11-28 (afternoon) — chronological training on Colab

Kaggle was busy with other projects, so training moved to the user's Google Colab (free tier, Tesla T4, PyTorch 2.14.1, full precision because the T4 lacks bf16). Run from Claude in Chrome with the user's approval. The data was verified on Colab: the zip matched Dryad's SHA-256, and all 127 HDF5 files matched `t15_hdf5.sha256`.

**Official-code bug found and fixed.** In `rnn_trainer.py` line 627 (commit 980a5b7), the `save_all_val_steps` path calls `save_model_checkpoint(path, PER)`, but the function requires `(path, PER, loss)`. The first run therefore crashed right after validation step 0 (TypeError). The fix passes `val_metrics['avg_loss']`. It is applied in the notebook as the 4th patch, alongside 3 resume edits. The official run never used this option, so the bug never surfaced. The notebook now also prints the last 60 output lines if training exits non-zero. Training restarted cleanly at 10:18 UTC. The GPU runs at 100% utilisation with 12.4 GB in use.

**Speed and precision.** The first full-precision T4 run was too slow for free Colab: over 1.5 s per batch, so more than 21 h for 51,000 batches. It was stopped after about 25 min. The official recipe trains in bf16 mixed precision, which the T4 lacks, so the run switched to T4-native fp16 mixed precision with loss scaling. `patch_trainer.py` edits 5–9 add a GradScaler that is a no-op under bf16. The patched trainer was smoke-tested locally for 3 batches plus a resume from `checkpoint_batch_2`. The restarted run (11:00 UTC, Drive folder `vision_neuro_t15_chrono_amp`) matched the fp32 run's batch-0 loss exactly (624.17). Batch 0 shows grad norm = inf, the expected first-step scaler overflow, which is skipped. Then:
- batch 200: loss 75.12, grad norm 13.3
- batch 400: loss 51.26, grad norm 35.5

Steady speed is **0.716 s per batch**, about 10 h for the full run. A checkpoint is synced to Drive every 2,000 batches.
- **Batch 2,000 (11:22 UTC):** val PER **0.161** (the official full run ends at 0.101 after 120k batches); training loss 8.8.
- The validation-step checkpoint saved without error, so the bug fix works.
- Drive holds `latest_checkpoint`, `latest_batch.txt`, `best_checkpoint`, `args.yaml` and the log, so resume is ready.
- Remaining ETA about 10.3 h.
- **Batch 6,000:** val PER **0.1256**; checkpoint synced to Drive.
- **12:28 UTC (batch 7,400):** Colab disconnected the runtime. Re-allocating a T4 then hung with no active sessions, most likely because the free-tier daily GPU allowance was used up (about 3 GPU-h today).
- Resume will start at batch 6,001 from the Drive checkpoint; about 45,000 batches (≈8.4 GPU-h) remain.
- **Moved to Kaggle (15:05 UTC).** The Colab checkpoint was actually at **batch 8,000** (val PER 0.1233; Colab's page had frozen at 7,400). It was downloaded from Drive (SHA-256 a839870f…) and uploaded as a private Kaggle dataset.
- Resume job `t15-chrono-resume-8001` (Kaggle T4 ×2, uses one, fp16): checkpoint hash verified; all 127 HDF5 files verified against the manifest on the Kaggle mirror; same patch (13+/10−).
- Loss continues smoothly (batch 8,200: 0.75; 8,400: 0.57) at 0.51 s/batch, so about 6 h remain. An 11.2 h wall-clock guard protects outputs.

## 2026-11-29 — chronological base model trained

The Kaggle resume job finished 21:17 UTC 28 Nov: exit 0, 6.17 h, no time-guard stop, torch 2.11 + cu130 on T4, fp16. Val PER (calibration-period sessions 1–14):

| Batch | Val PER |
|---|---|
| 16k | 0.114 |
| 20k | 0.112 |
| 46k | 0.1072 |
| 48k | 0.1070 |
| 50k | 0.1070 |
| final | 0.1075 |

For comparison, the released all-session model has val PER 0.101 across all 45 sessions. The full log is in `paper/kaggle/train_resume8001.log`. The deployment experiments job (`t15-chrono-experiments`) was launched automatically at 21:27 UTC.

## 2026-11-29 — deployment period, frozen decoder (first genuinely held-out result)

**E9 · Frozen chronological decoder over 20 months.** Kaggle job `t15-chrono-experiments` v2 used checkpoint `run_from_8001/checkpoint/best_checkpoint`, SHA-256 ffb61f3b…9371. All 127 HDF5 files were verified. The model was trained on sessions 0–14 only (days 0–65). It decodes every later session with session 14's day map and no labels (`chrono_frozen.csv`, 1,426 sentences).

| Period | Sessions | PER |
|---|---|---|
| Calibration (own maps) | 1–14 | 0.108 |
| Deployment, days 70–100 | 15–20 | 0.222 |
| Deployment, days 107–140 | 21–26 | 0.534 |
| Deployment, days 198–308 | 27–35 | 0.653 |
| Deployment, days 343–611 | 36–44 | 0.712 |
| Deployment, all | 15–44 | **0.575** (5.3× calibration) |

- Session PER rises with days since calibration (Spearman 0.91, p = 6e-11).
- The jump between day 100 (0.29) and day 107 (0.53) happens across a one-week gap.
- **Independent reproduction:** the same checkpoint run locally on CPU (`lexcheck.py`) gives identical edit counts on all 1,426 sentences.
- **Independent re-implementation** (`verify_frozen.py`):
  - the official `GRUDecoder.forward(x, day_idx)`, not `model_io`'s re-implementation;
  - raw h5py reads;
  - `torch.unique_consecutive` greedy decoding;
  - a separately written Levenshtein distance.

  It gives calibration PER 0.1077 and deployment PER 0.5748, identical edits on **1,426/1,426** sentences. This also validates `model_io.forward`, which every adaptation arm uses.

**E10 · Confidence-based risk control breaks under drift.** tau is set from calibration-period val so that admitted sentences have PER ≤ 0.10. That admits 94% of calibration val at PER 0.099. On deployment it admits 32% at PER **0.410**. By period:

| Days | Admitted | Admitted PER | All PER |
|---|---|---|---|
| 66–100 | 84% | 0.184 | 0.212 |
| 100–150 | 35% | 0.433 | 0.518 |
| 150–400 | 19% | 0.664 | 0.678 |
| 400–700 | 14% | 0.691 | 0.712 |

The decoder becomes confidently wrong. In-distribution calibration of pseudo-label risk (the implicit assumption of confidence-gated self-training such as CORP/ALIGN) gives no guarantee after drift. This repeats, on a speech decoder, the FALCON trust-study lesson.

**E11 · Lexical validity (CMU dictionary, decoder-independent).** `lexcheck.py` uses `data/cmudict/cmudict.dict` (cmusphinx, BSD-2, sha256 81917843…3d22). 99.8% of reference words are in the dictionary, so the inventory maps cleanly.
- Sentence-level Spearman with PER: calibration −0.77, deployment only −0.28.
- In sessions 15–20, all-words-valid sentences (24%) have PER 0.135, against 0.196 for entropy-admitted ones.
- After day 100, all-valid sentences are as wrong as the rest (0.66–0.70). Drifted outputs are often strings of real but wrong words.
- At matched deployment coverage, admitted PER is no better than entropy:

| Coverage | Entropy | Lexical | Oracle |
|---|---|---|---|
| 10% | 0.28 | 0.42 | 0.13 |
| 30% | 0.40 | 0.48 | 0.31 |

**E12 · Error composition.** Substitutions dominate. Deletions grow with time: del/ref 0.02 in calibration, 0.33 after day 343; hyp/ref length 1.00 → 0.68. Speaking rate varies too much across trials for a length prior (Spearman of emitted-rate with PER −0.26).

**Implication.** No per-sentence label-free signal we tested (entropy, max-prob, lexicality, emission rate) finds reliable pseudo-labels once PER exceeds about 0.5; even an oracle's best 10% sits at PER 0.13. Drift must be **tracked while error is still low** (sessions 15–20 are at 0.22), not repaired after the fact. The sequential self-calibration arms test exactly this.

**E13 · Session-level monitor.** Fitting session PER ~ session mean entropy on the 14 calibration sessions only and predicting deployment sessions: Spearman 0.84. A "PER > 0.2" alarm catches 22 of 24 bad sessions with 0 false alarms. It underestimates magnitude (predicted mean 0.36 vs true 0.55), so it is a recalibration trigger, not an error estimate.

**Self-calibration arms crashed.** cuDNN refuses RNN backward in eval mode, and the local smoke test ran on CPU, so it missed this. Fix: `update()` runs in train mode with the GRU's inter-layer dropout set to 0 for the update, then restores it. Checked: eval and train(dropout = 0) outputs are identical (max |Δ| = 0.0). The job builder now runs arms concurrently across the two T4s, with per-arm logs. Re-push waited for a free Kaggle GPU slot (both slots were busy with the user's other projects).

**29 Nov, 06:15 UTC · Scripts for the decisive analysis, written before its results exist.**
- `monitor.py` reproduces E13 exactly from `chrono_frozen.csv` (fit PER = 3.291·entropy − 0.175 on 14 calibration sessions; deployment ρ 0.84; 22/24 bad sessions caught, 0 false alarms; first alarm day 84). Signal: per-session mean of `mean_entropy_emit`, the same quantity selfcal thresholds. Disclosure: frame-averaged entropy (blanks included) is a much weaker monitor (ρ 0.49, 8/24 caught). The 0.2 alarm threshold is a round clinical number, not tuned.
- `analyse_arms.py` summarises each arm: pooled deployment PER, gap recovered relative to supervised, sessions harmed by > 0.02 (the protocol margin), worst session, gate acceptances, admitted pseudo-label PER, PER by day band. It also checks that each arm's `per_frozen` column reproduces `chrono_frozen.csv`. Identity check (an arm equal to frozen, built in scratch space): pooled 0.5748, 0 harmed.
- The T15 experiments job (v3, all five arms) started on Kaggle at 05:56 UTC.

## 29 Nov 2026 · E14: the self-maintenance arms (T15, all 27 scored deployment sessions)

Kaggle `t15-chrono-experiments` v3, 2×T4, all arms concurrent, 15 min. Results copied to `paper/results/t15_arms_v3/`. Scored with `analyse_arms.py`, which was committed before the results existed. Every arm's `per_frozen` column reproduces `chrono_frozen.csv` exactly (max diff 0.0).

| Arm | Pooled deployment PER | Gap recovered | Sessions harmed (> +0.02) | Updates accepted | Admitted pseudo-label PER |
|---|---|---|---|---|---|
| frozen | 0.5748 | — | — | — | — |
| naive | 0.5754 | −0.4% | 4 (worst +0.043) | 27/27 | 0.534 |
| selfcal | 0.5701 | 2.7% | **2** (worst +0.034, t15.2023.12.10) | 14/27 | 0.515 |
| selflex | 0.5738 | 0.6% | **0** (worst +0.017) | 8/27 | 0.485 |
| sup20 | 0.4532 vs frozen 0.5178 on its 19 sessions | 37.8% | 0 | 19/19 | — |
| supervised | **0.4037** | 100% (reference) | 0 | 27/27 | — |

PER by day band (frozen → supervised): days 70–100 0.212 → 0.174; 100–200 0.525 → 0.322; 200–400 0.685 → 0.455; 400+ 0.712 → 0.606.

**Verdict: the label-free method as configured does not work.** It recovers at most 2.7% of the gap. That is a negative result and is reported as such.
- **Why it fails (1): the pseudo-labels are wrong.** Days 70–100: selfcal admits 54 sentences per session at true PER 0.158 and selflex 21 at 0.102. After day 100: selfcal admits 33 per session at 0.596, and selflex 5.5 at 0.576. As E10 predicted, after day 100 the admitted labels are mostly errors.
- **Safety.** The do-no-harm gate partly works. selflex never harmed a session beyond the margin. selfcal breached it twice (+0.034 worst), so its gate is not sufficient on its own. naive harmed 4 sessions.
- **Why it fails (2): the update budget is tiny.** Even with every true label, chained supervised updates leave PER at 0.40 overall and 0.61 after day 400. The update is 3 epochs of batch 16 at lr_map 3e-4 on half the session (median 149 train sentences, so about 75 used), which is roughly 15 Adam steps. On session 15 the supervised update left val PER unchanged at 3 decimals (0.181 → 0.181), while 20 labels moved it to 0.164. **The supervised reference is therefore weak**, and the label-free arms inherit the same weak update. A reviewer would reject this baseline.
- **sup20 crashed** with CUDA out-of-memory after 19 sessions, because three arms shared GPU 0. It is reported on 19 sessions only.

**Next (amendment A2, written before running):** tune the update recipe with supervised labels on deployment sessions 15–17 only. The protocol allows tuning there; those sessions then leave the headline. Then re-run every arm with the chosen recipe, one arm at a time per GPU.

## 29 Nov 2026 · E15: amendment A2 re-run (tuned update recipe; headline on sessions 18–44)

Kaggle `t15-chrono-experiments` v4: 56 min on 2×T4, every job exit 0. Results in `paper/results/t15_arms_v4_A2/` (`arms_summary_skip3.csv` is the headline; `arms_summary.csv` covers all 27 sessions).

**Tuning (supervised labels, sessions 15–17 only; mean session PER).** Best: lr_map 1e-3, 10 epochs, lr_gru 1e-5, at 0.1694. It tied with 30 epochs (different per-session values, same sum 0.5082), and the tie went to fewer epochs as A2 specifies. The A1 recipe scored 0.1766; the worst grid point was 0.2471 (lr_map 3e-3, lr_gru 1e-4).

**Headline, sessions 18–44 (24 sessions).** Every arm's `per_frozen` matches `chrono_frozen.csv` exactly.

| Arm | PER (frozen 0.615) | Gap recovered | Harmed (> +0.02) | Updates kept | Sessions that asked for labels |
|---|---|---|---|---|---|
| naive | 0.658 | **−13.5%** | **22 / 24** | 24 | — |
| selfcal | 0.619 | −1.2% | 1 | 2 | — |
| selflex | 0.614 | +0.2% | 2 | 0 | — |
| ask20 (deviation, see below) | 0.475 | 44.6% | 1 | 23 | 21 / 24 |
| sup20 | 0.459 | 49.6% | 1 | 24 | 24 / 24 |
| supervised | **0.300** | 100% | 0 | 24 | all |

By day band, supervised vs frozen: 0.091 vs 0.191 (days < 100), 0.218 vs 0.525, 0.308 vs 0.685, 0.460 vs 0.712.

**Findings.**
1. **The supervised ceiling is now strong.** 0.615 → 0.300, versus 0.428 with the A1 recipe on the same sessions. The E14 baseline criticism no longer applies.
2. **Label-free self-maintenance still recovers nothing** (−1.2% to +0.2%). This is now a firm negative under a strong recipe.
3. **Unguarded self-training is harmful.** With the stronger recipe, naive harmed 22 of 24 sessions (worst +0.094). The gates prevented almost all of this harm, mainly by rejecting updates: selflex kept 0 updates in 18–44 and selfcal kept 2.
4. **The label-free gate is not a harm detector.** Session 16 (t15.2023.10.22): selflex admitted 23 pseudo-labels with true PER only 0.071, and the gate accepted the update (entropy fell, agreement 0.91). Val PER still rose from 0.157 to 0.202. That accepted update is also why selflex "harms" 2 later sessions despite keeping no update in 18–44: the chain carried it forward. Self-training lowers output entropy by construction, so "entropy fell" cannot tell help from harm. One session is an example, not a rate.
5. **Labelled tracking builds on itself.** The supervised model carried from day j−1 beats frozen on day j in 24 of 26 transitions (mean −0.184). sup20 does so in 22 of 26 (−0.086). Label-free selfcal is worse than frozen in 14 of 26 transitions. (Checked and dropped: an early impression that labelled updates hurt the next day. It held only for sessions 15→16 and 16→17.)
6. **Asking for help is cheap but almost always needed here.** The monitor fired on 21 of 24 sessions, so ask20 saved only 3 sessions of labels for 5 points less gap recovery than sup20. Drift on this data is too fast, and sessions too far apart, for "ask rarely" to pay off.

**Deviation (ask20).** A2 describes ask20 as selflex plus asking. In `selfcal.py` the lexicon filter tested `method == 'selflex'` only, so ask20 ran as **selfcal plus asking**: it admitted 49 on session 15, like selfcal, not 22 like selflex. It is reported as run and fixed in the code for future runs. Because it asked on 21 of 24 sessions, the label-free part touched only 3 sessions.

**Where this leaves the paper.** The honest claims are now:
- a decoder never recalibrated decays 5.7× over 20 months;
- confidence and self-training are unsafe under that drift: naive self-training harms nearly every session, and entropy-based acceptance cannot tell help from harm;
- safe gating avoids harm only by refusing to update;
- a few labelled sentences per session recover about half the gap, and labels build on each other.

The open, valuable question is the **label budget**: how few labelled sentences, how rarely, keep a speech BCI usable. That is the next experiment, and H2 is the second-participant check.

## 29 Nov 2026 · E16: H2 confirmatory replication (participant T5, handwriting)

Kaggle `h2-chrono-replication` v1: 1.7 h on 2×T4, every step exit 0. All 47 DANDI assets SHA-verified. Results in `paper/results/h2_run1/` (per-sentence and per-session statistics only; FALCON H2 is CC-BY-4.0). The model checkpoints stay local (`data/h2_run1/out`).

**Base model.** Capacity was chosen on calibration val CER only, before any deployment session was decoded: 5×768 at 0.0215 vs 3×512 at 0.0221, so the official capacity was selected. Training took 92 min and reached best val PER 0.0208.

**Q1 · Drift cost: REPLICATED.** Calibration val CER 0.0215 (99 sentences). Deployment (sessions 10–20, days 106–286) 0.4629 (150 sentences): **21.5×**, against a 1.5× criterion. Late sessions (21–25, days 334–509, 15 sentences, frozen only): 0.656, 30.5×. Day vs session CER Spearman 0.59.

**Q2 · Confidence breaks under drift: REPLICATED by the letter, but weakly and through a different mechanism.** tau = 0.1426 admits 100% of calibration val at CER 0.0215. On deployment it admits only **3 of 150** sentences (2%), at CER **0.171**, which is above 0.10 as the criterion requires. But n = 3. Unlike T15, the H2 decoder's entropy rose with drift: session mean entropy went from 0.20 to 0.50, against tau 0.14. So confidence-gating mostly **abstained** instead of admitting confidently wrong sentences. On T15 the decoder stayed confident while wrong. Both outcomes make label-free pseudo-labelling useless, in different ways.

**Q3 · Safe self-calibration (locked recipe).**

| Arm | Pooled CER (frozen 0.4629) | Gap recovered | Harmed (> +0.02) | Updates kept |
|---|---|---|---|---|
| naive | 0.4676 | −5.0% | 3 | 11 |
| selfcal | 0.4624 | 0.5% | 0 | 1 |
| selflex | 0.4629 | 0.0% | 0 | 0 |
| supervised | 0.3690 | 100% | 0 | 11 |

- (a) Lower pooled CER than frozen: **selfcal yes, by 0.0005 (negligible); selflex no (identical).**
- (b) Do-no-harm: **both pass** (0 sessions harmed).
- (c) Gap recovered: selfcal 0.5%, selflex 0%.
- (d) naive: −5%, 3 sessions harmed.
- **Verdict: safe but useless replicates.** The gated arms do no harm only because they almost never update.

**Secondary (H2-A3): T15-A2 recipe applied unchanged.**

| Arm | Pooled CER | Gap recovered | Harmed | Updates kept |
|---|---|---|---|---|
| naive | 0.5442 | **−35.5%** | **9 / 11** | 11 |
| selfcal | 0.4862 | **−10.2%** | **7 / 11** | 2 |
| selflex | 0.4629 | 0.0% | 0 | 0 |
| supervised | **0.2335** | 100% | 0 | 11 |

- **The labelled update replicates strongly:** CER halves, 0.463 → 0.234.
- **Unguarded self-training harms most sessions**, as on T15 (9 of 11 here, 22 of 24 on T15).
- **The label-free gate fails as a harm detector, replicated.** On the first deployment session, selfcal admitted a *single* pseudo-label with true CER 0.355. The gate accepted it (entropy 0.187 → 0.175, agreement 0.90). That one update raised session-10 CER from 0.302 to 0.332, then carried forward and worsened 7 of 11 sessions. The lexicon check (selflex) admitted nothing, so it stayed safe by abstaining.

**What now holds across two participants, two tasks and two labs:**
1. A never-recalibrated decoder degrades severely: 5.7× on T15, 21.5× on H2.
2. Labelled recalibration works and builds on itself.
3. Label-free self-training is unsafe under real drift. Unguarded, it harms most sessions. Gated by confidence and an entropy-or-agreement check, it either helps by ≈ 0 or is fooled by a single confidently wrong label that then propagates.
4. **Entropy-based acceptance cannot certify an update**, because self-training lowers entropy by construction.
