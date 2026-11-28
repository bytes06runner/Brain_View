# Can a neural decoder predict its own accuracy on a later day? Not in this human participant.

**Preregistered result, 28 Nov 2026.** We used real chronic intracortical recordings from one human participant (FALCON H1, 176 channels, 7-D attempted arm/hand velocity) and one monkey (FALCON M1, 64 channels, 16 EMG muscles). A label-free trust score chosen in development predicted accuracy strongly on calibration days. It did not predict accuracy on later days. Simple label-free re-normalisation was the robust positive finding in both species. Removing drifted channels was no better than removing random ones. Viewer: [Decoder trust](../ibl/viewer/trust.html) · design: [protocol.md](protocol.md) · fix: [amendments.md](amendments.md).

## Headline numbers (independently reproduced by `verify.py`)

| Endpoint | Human H1 (14 blocks, 7 days, +6 to +20 d) | Monkey M1 (3 blocks, 3 days, +6 to +26 d) |
|---|---|---|
| **E1 primary:** Spearman ρ(trust score, deployed R²) | **−0.015**, one-sided permutation p = 0.48 → **failed** | +0.50 (n = 3, descriptive, wrong direction) |
| Same, development (held-in forward chaining) | −0.880 (31 pairs) | −0.94 (6 pairs) |
| E2 days elapsed ρ with deployed R² | −0.035 | −1.0 (n = 3) |
| E2 MAE of predicted R²: rate-shift map / days map / constant | 0.077 / 0.072 / **0.064** | — |
| E3 mean R², frozen → deployed (blocks improved) | 0.033 → 0.176 (14/14, sign p = 0.00012) | −1.81 → 0.39 (3/3) |
| Re-normalisation alone, no channel removal | 0.174 | **0.420** |
| E4 deployed − matched random channel removal | +0.004 (11/14, p = 0.057) | −0.016 (1/3) |
| E4 deployed − re-normalisation alone | +0.002 (8/14) | −0.031 (0/3) |
| Channels removed per block, mean | 4.6 of 176 | 10.7 of 64 |
| E6 second half: labelled refit (held-in + first half with labels) vs deployed | 0.159 vs **0.186** | **0.404** vs 0.359 |

R² is variance-weighted over FALCON eval-mask bins, per block, as in the FALCON evaluator. The deployed decoder is the dev-chosen configuration: re-normalise with the block's own unlabeled statistics and drop channels whose rate shifted > 5 within-training SD.

## What this means

1. **Label-free trust failed its preregistered test.** On later days in the human, neither the rate-shift score nor elapsed days ranked blocks by accuracy, and a constant guess was the best predictor. The development correlation was real but confounded. In forward chaining, fitting on more calibration days lowered the score (ρ = −0.96 with training-set size) and raised accuracy (ρ = 0.85). Within a fixed training set the association was −0.71, −0.07, −0.43 and −0.40. Later-day accuracy did differ genuinely between days: the two blocks from the same day correlated at r = 0.80. Rate statistics simply did not explain why. *Methodological lesson: pooled forward-chaining validation overstates label-free monitors.* That is consistent with recent reports that label-free monitors can be fooled ([prior-work.md](prior-work.md)). It is not a refutation of MINDFUL, which used different features, closed-loop performance and longer recordings.
2. **Re-normalising inputs with the new day's own neural statistics is a large, replicated gain.** It helped 14/14 human blocks and recovered failed monkey decoders on 3/3 days, without any labels. In the human it also beat a naive refit that added ~23 s of labelled new-day data (0.186 vs 0.159). In the monkey the labelled refit was better (0.404 vs 0.359). This technique is known; the contribution is a clean preregistered replication across species on open data.
3. **Drifted-channel removal does not beat random removal.** This answers the original brief's control question on real drift rather than simulated masks. In the human the difference was negligible. In the monkey, removal hurt relative to re-normalisation alone. Once inputs are re-normalised, channel-level drift is not the bottleneck for these linear decoders.

## Limits

One human participant and one monkey. Blocks are short (about 47 s in H1). H1 is open-loop attempted movement. The monkey has 3 test days. The decoder is linear. FALCON's blinded evaluation split was not used. The first scoring pass had an M1 binning bug, caught by the independent verifier and fixed under [Amendment 1](amendments.md) without changing any frozen choice. H1 numbers were identical before and after.

## Data and provenance

FALCON H1: [DANDI 000954](https://dandiarchive.org/dandiset/000954) (draft). FALCON M1: [DANDI 000941](https://dandiarchive.org/dandiset/000941) v0.241029.1405. M1 is CC-BY-4.0. H1 is tagged CC-BY-4.0, but its DANDI page adds a data-use agreement that prohibits redistribution "in any manner" and re-identification. Only aggregate H1 results are published, and sample-level H1 signals stay local (see amendments.md, note 2). Every file was checked against its DANDI SHA-256 (`manifest_*.json`). Protocol hash-locked 2026-11-28T07:04:23Z; amendment 07:25:50Z. Per-block numbers are in `blocks.csv`, all endpoints in `results.json`, and the independent check in `verification.json`. Reproduce with the commands in [README.md](README.md).
