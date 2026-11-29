# Amendments to the T15 chronological protocol

`chrono_protocol.md` stays as locked (2026-11-28T09:37:07Z). Changes and disclosures are listed here in time order.

## A1 — 2026-11-29: arms added after seeing frozen deployment results

**What was seen.** The frozen decoder's deployment results (NOTEBOOK E9) and analyses of label-free signals against deployment `val` labels (E10–E13). No self-calibration result existed yet: all three arms had crashed on the cuDNN error before their first update.

**Unchanged (fixed before any deployment result).** The `naive`, `selfcal` and `supervised` arms and `selfcal.py`'s configuration (alpha 0.10, lr_map 3e-4, lr_gru 1e-5, 3 epochs, anchor 1.0, kappa 0.85). The only code change is the train-mode fix (no effect on outputs; checked).

**Added, and therefore exploratory on T15:**
- `selflex`: admission also requires every decoded word to be a CMU dictionary pronunciation. It was motivated by E11, which used deployment `val` labels. Its T15 result is reported as exploratory.
- `sup20`: a supervised reference limited to 20 labelled sentences per session. It is a reference arm, not a method, so it is not affected by what was seen.

**Confirmation.** The confirmatory test of `selflex` against `selfcal`, `naive`, frozen and supervised is FALCON H2 (participant T5, handwriting). It is preregistered in `h2_protocol.md`, which is locked before any H2 decoder is trained.
