# Amendments to the T15 chronological protocol

`chrono_protocol.md` stays as locked (2026-11-28T09:37:07Z). Changes and disclosures are listed here in time order.

## A1 — 2026-11-29: arms added after seeing frozen deployment results

**What was seen.** The frozen decoder's deployment results (NOTEBOOK E9) and analyses of label-free signals against deployment `val` labels (E10–E13). No self-calibration result existed yet: all three arms had crashed on the cuDNN error before their first update.

**Unchanged (fixed before any deployment result).** The `naive`, `selfcal` and `supervised` arms and `selfcal.py`'s configuration (alpha 0.10, lr_map 3e-4, lr_gru 1e-5, 3 epochs, anchor 1.0, kappa 0.85). The only code change is the train-mode fix (no effect on outputs; checked).

**Added, and therefore exploratory on T15:**
- `selflex`: admission also requires every decoded word to be a CMU dictionary pronunciation. It was motivated by E11, which used deployment `val` labels. Its T15 result is reported as exploratory.
- `sup20`: a supervised reference limited to 20 labelled sentences per session. It is a reference arm, not a method, so it is not affected by what was seen.

**Confirmation.** The confirmatory test of `selflex` against `selfcal`, `naive`, frozen and supervised is FALCON H2 (participant T5, handwriting). It is preregistered in `h2_protocol.md`, which is locked before any H2 decoder is trained.

## A2 — 2026-11-29: update recipe tuned on sessions 15–17; recalibration-request arm

**What was seen.** E14: all arms with the A1 configuration on all 27 scored deployment sessions. The label-free arms recovered ≤ 2.7% of the gap. The supervised reference was weak (0.575 → 0.404) because each session got about 15 Adam steps.

**Change.** The protocol allows tuning thresholds and hyperparameters on the first three deployment sessions (15–17), which then leave the headline. The update recipe is now chosen that way:
- Grid: lr_map ∈ {3e-4, 1e-3, 3e-3} × epochs ∈ {3, 10, 30} × lr_gru ∈ {1e-5, 1e-4}. alpha, anchor, bs and kappa are unchanged.
- Criterion: mean val PER of the **supervised** arm over sessions 15–17, chained as in the protocol. Ties go to fewer epochs, then the smaller learning rates. No label-free arm is scored during tuning.
- The chosen recipe is applied unchanged to every arm.
- **Headline: sessions 18–44 (24 scored sessions).** Sessions 15–17 are still run, because the chain needs them, but they are reported separately. All A1/E14 results stay in the record.

**Added arm, exploratory:** `ask20`. It runs `selflex`, but when a label-free monitor fires it uses 20 true labels for that session. The monitor is a line PER ≈ a·(mean emitted entropy) + b, fitted on calibration-period sessions; it fires when predicted PER > 0.2 (the E13 rule) under the current model. The report counts how many sessions asked.

**Engineering.** Jobs now run at most two per GPU, after sup20 ran out of memory in E14.

**Before any result.** This amendment and the code (`selfcal.py`, `kaggle/build_experiments.py`) are hashed below before the job is pushed.

**A2 deviation, found after the results (E15).** `ask20` was specified as selflex plus asking. In the code the lexicon filter tested `method == 'selflex'` only, so ask20 ran as **selfcal plus asking**. It is reported as run. The code is fixed for future runs. ask20 asked on 21 of 24 headline sessions, so the label-free part affected only 3 of them.

## A3 — 2026-11-29: label-budget study (exploratory, declared before running)

**What was seen.** E15: labelled updates work and build on each other; label-free maintenance does not. The open clinical question is how many labelled sentences are needed, and how often.

**Design.** Arms `budK_everyM`, with K ∈ {5, 10, 20, 40} true labels on every M-th deployment session, M ∈ {1, 2, 4}, counting from session 15. On the other sessions there is no update and the decoder carries forward unchanged. All arms, plus `supervised`, use the A2 recipe unchanged (lr_map 1e-3, 10 epochs, lr_gru 1e-5); there is no further tuning. Headline: sessions 18–44, as in A2.

**Reported.** For each arm: pooled PER, gap recovered relative to supervised, sessions harmed, and labels used. The result is a PER-versus-label-budget curve. `bud20_every1` is the same procedure as `sup20` and must reproduce E15's sup20 (0.459) up to GPU nondeterminism; that is a built-in replication check.

**Status.** Exploratory: the grid was chosen after E15. It will run only after the H2 job finishes (one Kaggle slot at a time).
