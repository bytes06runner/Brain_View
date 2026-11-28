# Protocol amendments

## Amendment 1 — sort spike times before binning (28 Nov 2026, after the first held-out scoring)

**What happened.** `verify.py`, an independent implementation that bins with `np.histogram`, reproduced every H1 number to within 0.0005 R². It disagreed on M1 by up to 11.5 R² for the frozen decoder. Each M1 file stores unsorted spike times on 27–33 of its 64 channels, probably because several sorted units were merged per electrode. The main loader binned with `np.searchsorted`, which assumes sorted input, so M1 counts were wrong. No H1 file has an unsorted channel.

**Change.** `data.py` now sorts each channel's spike times. Nothing else changed.

**Effect on frozen choices.** Development was re-run with the corrected loader. `frozen.json` is byte-identical: same deployed decoder, primary score, triage threshold, calibration maps and both penalties. All H1-derived choices depend only on H1 data, which the fix does not touch. M1's penalty was re-selected by the same mechanical rule and came out unchanged (α = 1.0).

**Records kept.** The original lock `preregistration.sha256` (07:04:23Z) is unchanged. The amended lock is `preregistration_amendment1.sha256` (07:25:50Z), and `evaluate.py` checks it. The pre-amendment outputs are retained as `*_pre_amendment1.*`. The H1 conclusions are the same in both versions. The earlier description of catastrophic M1 cross-day failure and very large per-channel rate jumps was caused by the binning bug and is withdrawn.

## Note 2 — FALCON H1 data-use agreement (28 Nov 2026, documentation only)

The H1 DANDI description states that downloading means agreeing to a data-use agreement: no re-identification, no contacting PIs about individual subjects, and "redistribution of data in any manner is prohibited". The licence field alone says CC-BY-4.0. `protocol.md` (hash-locked, so not edited) describes H1 only as CC-BY-4.0; this note corrects that. As a result, `trust/viz.json` (sample-level H1 traces and per-channel shifts) is no longer tracked in git. The viewer's public `trust-data.js` carries only aggregate H1 results; H1 traces and channel maps are written to the git-ignored `ibl/viewer/trust-local.js` on machines that downloaded H1 themselves. No analysis changed. M1 (DANDI 000941) carries no such agreement.
