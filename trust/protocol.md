# Decoder trust under real recording drift — frozen protocol

**Written 28 November 2026, before any held-out FALCON file was loaded.** SHA-256 of this file, `frozen.json`, `core.py`, `data.py` and `develop.py` are recorded in `preregistration.sha256` with a UTC timestamp. `evaluate.py` refuses to run if any of those hashes change.

## Question

The IBL hardware study (phase 3) stalled because no mouse recording had a corroborated, channel-resolved outage. Chronic human and monkey intracortical arrays offer the same failure class as a routine, measured phenomenon: channels change between days and decoders degrade. The question is **can a decoder estimate, from unlabeled neural data alone, how much to trust itself on a new day, and does it beat simply counting days since calibration?** A secondary question revisits the original brief's control: **does label-free removal of drifted channels beat removing the same number of random channels?**

## Data (real, public, CC-BY-4.0)

| Dataset | Species / area | Channels | Behaviour | Held-in (development) | Held-out (test) |
|---|---|---:|---|---|---|
| FALCON H1, DANDI 000954 (draft) | Human participant, motor cortex, two Utah arrays (Pittsburgh RNEL) | 176 | 7-D arm/hand velocity, open-loop attempted movement | 13 calib + 13 minival blocks, 6 days | 14 calib blocks, 7 days (26 Jan–9 Feb, de-identified dates) |
| FALCON M1, DANDI 000941 v0.241029.1405 | Monkey L, primary motor cortex, Utah array | 64 | 16 EMG muscles, reach-to-grasp | 4 calib + 4 minival blocks, 4 days | 3 calib blocks, 3 days |

Files are verified against DANDI SHA-256 digests (`manifest_h1.json`, `manifest_m1.json`). Bins are 20 ms, ending at each behavioural timestamp, as in the FALCON reference loader. R² is variance-weighted across behaviour dimensions over `eval_mask` bins, per block, as in the FALCON evaluator. The FALCON *official* held-out evaluation split is not public and was not used; held-out here means the released held-out calibration files, whose labels are used **only for scoring**.

## Development (held-in only), including amendments

`develop.py` forward-chains over held-in days: fit on the first k days, score every later held-in calib block (H1: 31 pairs; M1: 6 pairs). Amendments made during development, all before freezing and without held-out access: (1) a 0.5-count SD floor after a near-silent training channel produced R² ≈ −1000 on a later M1 day; (2) a wider penalty grid; (3) penalty selection uses the deployed (re-normalised) decoder rather than the frozen one; (4) two self-consistency scores were added. Every development number is in `development.json`.

## Frozen choices (`frozen.json`)

- **Decoder:** ridge on causal 600 ms history (6 × 100 ms blocks per channel), standardized features; α = 0.1 (H1), 1.0 (M1), chosen by leave-one-held-in-day-out.
- **Deployed decoder:** label-free per-feature re-normalisation using the new block's own neural statistics, plus removal of channels whose log-rate shift exceeds 5 within-training SDs, with the readout refit on held-in data without them (`triage_5.0_1`). Chosen as highest mean H1 dev R².
- **Primary trust score:** `rate_shift` = median over channels of |log-rate shift| in within-training SD units. Chosen as the most negative pooled Spearman with deployed R² on H1 dev (−0.880; days elapsed −0.802).
- **Calibration maps** (H1 dev, linear): predicted R² = 0.2954 − 0.0511·rate_shift; days-only = 0.2912 − 0.00999·days.
- Configuration transfers to M1 unchanged except its own α.

## Endpoints (scored by `evaluate.py`)

1. **Primary.** H1 held-out, 14 blocks: Spearman ρ(rate_shift, deployed R²). Success = ρ < 0 with one-sided permutation p < 0.05 (20,000 permutations). Blocks share days, so the 7-day mean is also reported.
2. **Beats elapsed time?** Mean absolute error of R² predicted by the frozen rate-shift map versus the frozen days map and versus a constant (dev mean). Partial Spearman controlling for days. With 7 days this is descriptive.
3. **Label-free adaptation.** Deployed vs frozen R² per block; exact two-sided sign test.
4. **Channel triage vs matched random removal.** Per block: deployed R² against re-normalised decoders with the same number of uniformly random channels removed (200 draws, seed 20261128) and against re-normalisation alone. Report mean differences and per-block percentiles.
5. **Monkey replication.** Endpoints 1–4 on M1's 3 held-out blocks, reported descriptively (n = 3 cannot reach significance).
6. **Labelled reference.** Refit on held-in data plus the first half of each held-out block (using its labels), scored on the second half, next to the deployed decoder on the same second half. Shows how much label-free operation leaves on the table.

## What would count against the idea

ρ ≥ 0, or rate_shift MAE no better than the days-elapsed map, means label-free trust offers nothing beyond a calendar in this participant. Triage no better than random removal means drifted-channel detection is not useful for decoding even when channels genuinely change. All outcomes will be reported.
