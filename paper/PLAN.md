# Paper plan — knowing when a speech BCI is wrong, on later days

**Working title.** *Calibrated abstention for intracortical speech decoding across 20 months: static confidence fails, online risk control holds.*

**Target.** NeurIPS 2027 main track (deadline about mid-May 2027), or ICML 2027 if results land earlier. Fallbacks: the NeurIPS "Data-centric / Neuro-AI" workshops, or a Datasets & Benchmarks submission for the monitor study (Direction 2). Evidence for this choice: [reports/Human iBCI paper directions.md](../reports/Human%20iBCI%20paper%20directions.md).

## The gap

Speech BCIs now reach about 1.5–2% word error on the best-studied participant (Brain-to-Text '25), yet no benchmark scores whether a decoder knows *which* sentences are wrong. The closest work (Huang, Mishne, Gilja, bioRxiv 2026) shows that CTC brain-to-text decoders are overconfident, but it is offline. It has no abstention policy, no coverage guarantee, and no evaluation on genuinely later days. Conformal gating exists only for EEG. Our own preregistered FALCON study showed that input-drift statistics can look excellent in development (ρ = −0.88) and fail on later days (ρ = −0.015). So the method must rest on **output-side evidence plus delayed user feedback**, and the validation must be **chronological, with the training set held fixed**.

## Central claims to test (preregistered before any later-day label is scored)

1. **Static confidence breaks under drift.** A sentence-level abstention threshold calibrated on the decoder's own training days, whether by max-probability, entropy, temperature scaling or split conformal risk control, lets accepted-sentence error rise above its target on later days. It does so increasingly with days since calibration. *Measurement:* realised risk and coverage per later day across 45 T15 sessions over 20 months.
2. **Online risk control with delayed feedback holds the target.** Adaptive conformal risk control, updated after each sentence from the user's confirm/correct feedback, keeps long-run accepted-sentence error within ε of the target on every participant. It does this without retraining the decoder, and the guarantee holds under arbitrary drift (Gibbs & Candès 2021; Angelopoulos et al. conformal risk control). *Neural-specific contributions:*
   - day-hierarchical warm starts;
   - a score that fuses CTC confidence, ensemble disagreement and phoneme-to-lexicon consistency;
   - a cost-aware objective: correct words per minute including retries.
3. **Which signals survive drift.** Per-day error-detection AUROC for every candidate signal: CTC posterior, entropy, ensemble disagreement, MC-dropout, language-model surprise, and input-drift KL (MINDFUL-style). The preregistered prediction from our null result is that input drift adds nothing beyond output signals.

## Data (all real, open, verified by digest)

| Participant | Task | Sessions / span | Source | Status |
|---|---|---|---|---|
| T15 (ALS, 256 electrodes) | Attempted speech, 125k vocabulary | 45 sessions, 20 months, 10,948 sentences | Dryad dncjsxm85 (CC0), fetched from a Hugging Face mirror and checked against Dryad SHA-256 | Downloading |
| T12 (ALS) | Attempted speech | 24 sessions | Brain-to-Text '24 competitionData, Dryad x69p8czpq (CC0) | Mirror to find; Dryad blocks scripted downloads |
| T5 | Attempted handwriting, characters | 26 days over 509 | FALCON H2, DANDI 000950 (CC-BY-4.0) / Willett 2021 | DANDI is scriptable; check terms first |

No test labels are needed. Every claim uses chronological splits of labelled train/val trials. The official hidden test sets stay sealed.

## Method and compute

- **Decoder.** The official T15 GRU recipe (5 × 768 GRU, day-specific input layers, CTC over 40 phonemes), trained on the **first N sessions only**, then frozen and deployed on all later sessions. Unseen-day input layers fall back to the last trained day plus label-free feature re-normalisation, our robust FALCON result. Five seeds give the ensemble. Training runs on Kaggle T4/P100 at an estimated ~6–10 GPU-h per model, to be measured on the first run.
- **The released pretrained RNN** (trained on every session's train split) gives an immediate, in-distribution reference arm with no training.
- **Language model.** Phoneme-level evaluation first (PER, sentence-level exact phoneme match), so conclusions don't depend on a 60–300 GB n-gram. Word-level arm: the bundled 1-gram, then a small open LLM rescorer (≤1.5B, fp16, fits Kaggle).
- **Everything after logits runs on the MacBook CPU:** conformal layers, AUROC, risk-coverage curves.

## Milestones

| # | Deliverable | Evidence to advance |
|---|---|---|
| 1 | T15 data verified, loader, session timeline, released-model logits on every val split | SHA-256 matches Dryad; PER close to the published baseline |
| 2 | In-distribution selective prediction with the released model | Risk-coverage and calibration per session; signals ranked |
| 3 | Preregistration: chronological split, endpoints, thresholds, hash lock | Committed before any later-day scoring |
| 4 | Chronological GRU ensemble trained on Kaggle | Logits for all later sessions, hashes recorded |
| 5 | Claims 1–3 scored, plus independent re-implementation | Second implementation reproduces headline numbers |
| 6 | Replicate on T12 and T5 handwriting | Same frozen pipeline |
| 7 | Paper draft, figures from code, viewer page | Claims-to-evidence table |

## Risks

- **Competition.** UCSD (Mishne/Gilja) could publish a conformal follow-up first. Speed on milestones 1–5 matters.
- **Weak absolute WER** without the big language models. Mitigation: report relative gains and the phoneme level, where the guarantee does not depend on the language model.
- **Offline replay**, not closed loop. Mitigation: simulate the retry loop from recorded data, and state the limit plainly.
- **Few participants** (three). Mitigation: all three public, and many sessions each.
