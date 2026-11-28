# Project review and rating · Claude, 28 Nov 2026

This review covers the state at commit `3109033` (Codex era), before the decoder-trust study was added.

## What the project is

Vision Neuro started as an Allen visual-cortex study: can choosing which natural images to show next help pick between two encoding models? The Allen pilot found little headroom (0.00427 vs a 0.01 nat threshold), so the project pivoted to IBL mouse Neuropixels. The new question was whether a choice decoder can flag its own unreliable predictions, originally after real electrode-channel loss. Clean decoding worked in some mice (51–93% balanced accuracy). The experimenter's block prior ranked ordinary decoder errors well (mean AUROC 0.81, vs 0.52 for decoder confidence). The hardware question stalled because no mouse recording had a corroborated channel outage. A polished offline viewer adds a 3-D CCF atlas with all 4,716 units and replay, plus a MICrONS synapse explorer.

## Rating

| Dimension | Score /10 | Why |
|---|---:|---|
| Rigor and honesty | 9 | Preregistration, independent re-implementations, sealed test labels, explicit negatives. This is the project's strongest asset. |
| Engineering and reproducibility | 7 | Hash-verified downloads and per-stage provenance. Dense code with no tests directory, no checked-in environment for browser/atlas tools, and `transfer/check_snapshot.py` referenced in the handoff but missing. |
| Interface | 7 | Clean and real-data-only. The atlas is attractive. The science views are thin, and most analysis lives in Markdown. |
| Scientific novelty so far | 3 | The Allen pilot was negative. Block-prior error ranking re-derives a known IBL behavioural effect. The hardware question has no data. |
| Breakthrough potential on the current path | 2 | Phase 3 cannot advance without independently documented channel-resolved outages in mice, and none exist in the public release. More model fitting on the same six mice cannot change that. |

**Should you proceed?** Yes, but not on the current track. The infrastructure and the decoder-reliability theme are worth keeping. The mouse hardware-outage line should be parked. The question becomes real when moved to chronic human and monkey arrays, where recording drift is a routine, measured phenomenon with open labelled data (FALCON).

## What I changed

A preregistered human + monkey decoder-trust study (`trust/`) on FALCON H1 (human) and M1 (monkey) is now in place, with an independent verifier and a viewer page (`ibl/viewer/trust.html`). Results and the honest outcome are in `trust/results.md`. No breakthrough: the primary label-free trust hypothesis failed in the human participant. The independent verifier caught a real binning bug before publication.

## Realistic paths to a stronger result

1. **Scale the trust question across FALCON.** Add H2 (human handwriting, many more days) and M2. The current n = 7 human days is the main statistical limit. Swap the ridge decoder for NDT2/POYO-style pretrained models on Kaggle GPU, then ask whether foundation-model uncertainty predicts held-out accuracy where rate statistics failed.
2. **Stronger label-free adaptation.** Re-normalisation was the robust win. NoMAD/latent alignment and the published HMM recalibration are the next baselines. FALCON's official EvalAI held-out split gives an external, blinded score.
3. **Return to vision in humans.** DANDI 000004 and 000469 contain human MTL single neurons responding to images (about 1,800 neurons each). Image-category decoding plus the same trust framework would make the project live up to its name, with real human data.
