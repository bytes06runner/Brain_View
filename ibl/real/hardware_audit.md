# Exact trial-voltage and evaluation-wide AP audit

## What changed

The initial voltage checks used four raw chunks around each nominated low-spiking period. The fixed within-period sample times could miss the actual one-second feature windows used to predict choice. The new check enumerates every official validation choice window overlapping the candidate period, transforms both endpoints from the session clock to the original sample clock, and reads all AP samples in the half-open interval. It compares the 32 candidate electrode columns to the other 352 AP columns. The acquisition metadata place each candidate group on a contiguous stretch of shank 0. Trial outcomes were unnecessary for selecting or scoring these windows.

| Mouse and trial | Candidate raw sites | Native samples | Group / outside median MAD (ADC counts) | Longest unchanged run on any candidate site (samples) |
|---|---|---:|---:|---:|
| NR_0024 · 313 | 111–142 | 30,000 | 12 / 12 | 7 |
| NR_0024 · 314 | 111–142 | 30,001 | 11 / 11 | 7 |
| NR_0024 · 316 | 111–142 | 30,000 | 12 / 13 | 7 |
| NYU-65 · 303 | 148–179 | 30,000 | 10 / 9 | 7 |
| NYU-65 · 304 | 148–179 | 30,000 | 10 / 10 | 8 |

The 150,001 time samples per site represent 4,800,032 channel samples in the nominated groups. A full session-clock second can contain 30,001 samples due to synchronization drift. Trial 304 partially overlaps the twenty-second candidate period. The analysis uses the complete feature window for every trial. The five short traces in trial_voltage.json are consecutive 10-ms segments on the middle-index candidate channel beginning at each trial window's midpoint. Their amplitudes are signed ADC counts. The trial/session IDs identify different recording sessions from the six decoder cohorts, including the other recording of NR_0024. A published trial table independently matches all five trial IDs and movement times within 0.426 ms. The second verifier reconstructed each clip from zlib bytes and recomputed all candidate-site MADs and flat-run lengths.

## Cohort-wide search

The AP attenuation screen extended the prior rule to the entire pinned benchmark evaluation inventory, including insertions without manual spike-loss flags. Of 45 insertions in 29 evaluation sessions, 31 insertions (20 sessions, 11 mice) provided AP RMS arrays with timestamps. Fourteen lacked an AP RMS object at the searched release path. Seven of the 31 required the original acquisition channel inventory because standalone channel labels were absent. Three site baselines were undefined and their groups were excluded.

Across 67,068 measured RMS rows, 23,637,584 overlapping site-group/time pairs could be scored. There were zero pairs for which every site in a 32-site run fell below 20% of its recording median in both consecutive measured windows while global relative amplitude remained above 50%. The lowest observed maximal site ratio was 0.637. Median spacing of RMS samples varied by recording, roughly 2.12 or 4.37 seconds. The many overlapping pairs are dependent measurements. Their count cannot serve as an independent sample size or a denominator for a clinical or scientific sensitivity estimate.

## Decision for phases 3 and 4

These checks directly rule out whole-window digital flatlining of any candidate site on these five trials. Comparable AP variability and the absence of an extreme synchronized drop in the broader RMS screen leave the hardware hypothesis unconfirmed. Neural coupling, sorting failure, probe movement, noise and shorter or subtler interruptions remain possible. An outage-specific warning sensitivity, specificity or false-alarm rate cannot be estimated from this evidence. A suitable next dataset would pair channel-resolved incident labels or acquisition logs with behavioral task trials and independent unaffected intervals.

## Reproducibility

Run from vision_neuro using the cached release inventories described in README.md. Trial-voltage outputs contain the S3 cbin key, ETag, half-open byte ranges, compressed chunk SHA-256 hashes, acquisition and clock metadata, exact sample bounds, physical site map and native trace segment. The evaluation-wide JSON includes each insertion or missing reason and the source digests. All calculations use the observed recordings.

    PYTHONPATH=data/ibl/deps .venv/bin/python ibl/real/trial_voltage.py
    PYTHONPATH=data/ibl/deps .venv/bin/python ibl/real/verify_trial_voltage.py
    .venv/bin/python ibl/real/eval_attenuation.py
    .venv/bin/python ibl/real/verify_attenuation.py
