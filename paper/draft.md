# Can intracortical BCIs maintain themselves? A preregistered evaluation of self-training under 20 months of neural drift in two participants

*Working draft, 29 Nov 2026. Every number is traceable to `paper/NOTEBOOK.md` (entry in brackets) and to committed result files. The label-budget results (§5.6) are pending.*

---

## Abstract

Intracortical brain–computer interfaces (iBCIs) restore communication to people with paralysis. However, neural recordings drift from day to day, so decoders degrade unless the user regularly provides labelled recalibration data. Self-training on the decoder's own confident outputs is widely proposed as a label-free alternative.

We test this under chronological, preregistered protocols on two participants with chronic Utah arrays:
- **T15:** attempted speech, 45 sessions over 611 days.
- **T5 (FALCON H2):** attempted handwriting, 26 sessions over 509 days.

The official decoders were trained only on each participant's earliest sessions. With no recalibration, error rises **5.3× (T15)** and **21.5× (T5)**. Labelled recalibration chained across sessions halves the error (T15 0.615 → 0.300 phoneme error; T5 0.463 → 0.234 character error), and 20 labelled sentences per session recover half of the loss.

Label-free self-training recovered **none** of it:
- **Unguarded self-training** made 22 of 24 (T15) and 9 of 11 (T5) sessions worse.
- **Confidence-calibrated pseudo-labels** stopped meeting their error target under drift: 41% admitted error against a 10% target on T15.
- **A label-free acceptance gate** (lower entropy and consistent outputs) prevented harm only by refusing to update. It was also fooled: on T5, a single wrong pseudo-label passed the gate and degraded 7 of 11 later sessions.

We argue that output entropy cannot certify a self-training update, because self-training lowers entropy by construction. A label-free *session-level* monitor, in contrast, reliably flags sessions that need recalibration (22 of 24, no false alarms). These results argue for iBCIs that **ask** for a short recalibration rather than silently teaching themselves. We release all code, protocols and per-session results.

---

## 1 Introduction

Speech and handwriting iBCIs now decode attempted communication at high accuracy [Willett 2021; Willett 2023; Card 2024]. They rely on supervised recalibration: the user reads or writes prompted sentences so that day-specific input layers can be refit. That costs the user time and effort every session.

A natural goal is a decoder that maintains itself from everyday use. Recent work does this with pseudo-labels from the decoder's confident outputs, often corrected by a language model:
- CORP on handwriting [Fan et al., NeurIPS 2023];
- ALIGN on speech [arXiv 2603.18299].

Both report gains and both note failure under large non-stationarity. The open question for clinical use is not whether self-training *can* help on favourable days. It is whether it is **safe** across the drift a real user experiences, and whether the decoder can tell when it is not.

We answer this with a deliberately conservative design:
1. **Chronological splits.** The decoder is trained on the first two months only. Every later session is a genuine future.
2. **Preregistration.** Hash-locked protocols and amendments, with a confirmatory replication protocol locked before the second participant's model existed.
3. **Independent verification.** The headline frozen result was recomputed by separately written code: identical edits on 1,426 of 1,426 sentences.
4. **Strong references.** A supervised arm with a tuned update recipe and a 20-label short-recalibration arm.

**Contributions.**
- Chronological drift costs on two participants under the official decoders.
- Evidence that confidence-calibrated pseudo-labelling loses its error control under drift, in two distinct ways. The speech decoder stays confident while wrong. The handwriting decoder abstains.
- Evidence that unguarded self-training is harmful, and that entropy-and-consistency acceptance gates are not harm detectors. We report a mechanism: self-training lowers entropy whether or not it helps.
- A label-free session monitor that reliably flags sessions needing recalibration.
- A label-budget analysis of how little recalibration suffices (pending, §5.6).

## 2 Related work

**Supervised recalibration and day-specific layers.** The official T15 decoder [Card 2024] uses per-session affine input layers before a shared GRU; new sessions need labelled data.

**Unsupervised alignment.** NoMAD, CycleGAN/ADAN and stabilisers align latent or input distributions. On human FALCON H1 they scored below a static Wiener filter [FALCON, NeurIPS 2024 D&B]. HMM target inference [Wilson et al., Nat BME 2025] needs known task targets and does not apply to free speech.

**Pseudo-label self-training.** CORP [Fan et al. 2023] and ALIGN [2026] retrain on language-model-corrected outputs. Neither bounds admitted-label error under drift or rolls back harmful updates.

**Drift monitoring.** MINDFUL-style distribution shift scores. In our earlier preregistered FALCON study, input-drift scores failed to predict later-day accuracy (ρ = −0.015).

## 3 Data

**T15** [Card 2024; Brain-to-Text '25, Dryad, CC0]. Participant with ALS, four 64-electrode Utah arrays in speech motor cortex, 512 features. Sessions 0–14 (days 0–65) are for calibration; sessions 15–44 (days 70–611) are for deployment. Each deployment session's `train` split serves as unlabelled everyday data. Its `val` split is scored: 1,426 sentences overall across 41 sessions with val. Official test splits are unused.

**T5, FALCON H2** [DANDI 000950, CC-BY-4.0]. Attempted handwriting, 192 threshold-crossing features in 20 ms bins, 31 characters. There are 10 calibration sessions (days 0–35), 11 deployment sessions (days 106–286; even-index trials unlabelled, odd-index trials plus minival scored) and 5 late sessions (days 334–509; frozen scoring only). FALCON's sealed evaluation data are unused.

## 4 Methods

**Base decoders.** The official `nejm-brain-to-text` GRU/CTC recipe (commit 980a5b7), unchanged except for the session list, input width, class count, fp16 mixed precision on T4, and training length.
- T15: trained 51k batches on sessions 0–14; calibration val PER 0.1075.
- H2: trained 10k batches; the official 5×768 capacity was chosen over 3×512 on calibration CER only (0.0215 vs 0.0221).

A new session uses the most recent calibration day map.

**Arms**, all chained session by session in date order:
- **frozen:** no updates.
- **supervised:** the session's true labels, on half of `train`.
- **sup20:** 20 true labels.
- **naive:** all of the decoder's own greedy outputs as targets.
- **selfcal:** pseudo-labels admitted when mean emitted-frame entropy ≤ τ, where τ is the largest threshold whose admitted calibration-val error is ≤ α = 0.10, followed by a gate. The gate accepts an update only if, on the held-out half of the unlabelled data, mean entropy falls *and* agreement with pre-update outputs is ≥ κ = 0.85. Otherwise both the day map and the GRU roll back.
- **selflex:** selfcal plus a requirement that every decoded word is in the CMU Pronouncing Dictionary.
- **ask20 (exploratory):** label-free, but it uses 20 labels when the session monitor fires.

The update is CTC fine-tuning of the day map (and of the GRU at a small learning rate), L2-anchored to the pre-update weights.

**Update recipe.** The originally locked recipe proved too weak (about 15 Adam steps per session; supervised T15 only 0.575 → 0.404, E14). Amendment A2 chose a recipe on T15 deployment sessions 15–17 using supervised labels only: lr_map 1e-3, 10 epochs, lr_gru 1e-5 from an 18-point grid. The headline is reported on sessions 18–44. H2 was run with the locked recipe as its primary analysis, and with the A2 recipe applied unchanged as a secondary analysis declared before H2 training (H2-A3).

**Session monitor.** A line fitted on calibration sessions maps session-mean emitted entropy to PER. The alarm fires when predicted PER > 0.2.

**Metrics.** Phoneme or character error rate (greedy CTC, no language model), pooled by reference length. Gap recovered = (frozen − arm) / (frozen − supervised). A session counts as harmed when the arm is worse than frozen by > 0.02.

## 5 Results

### 5.1 Drift cost (E9, E16-Q1)

- **T15:** PER 0.108 (calibration) → **0.575** (deployment); by period, days 70–100 0.22, 107–140 0.53, 198–308 0.65, 343–611 0.71. Spearman(day, PER) = 0.91. An independent re-implementation gives identical edits on 1,426/1,426 sentences.
- **T5:** CER 0.0215 → **0.463** (days 106–286, 21.5×) and 0.656 on days 334–509. This is preregistered Q1, replicated. *(Figure 1.)*

### 5.2 Confidence loses its error control (E10, E16-Q2)

- **T15:** τ admits 94% of calibration sentences at PER 0.100, but 32% of deployment sentences at **0.410**. The decoder is confidently wrong.
- **T5:** the preregistered criterion is met (admitted CER 0.17 > 0.10), but on only 3 of 150 sentences. Here the decoder's entropy *rose* with drift (session means 0.20–0.50 against τ = 0.14), so confidence gating abstained almost entirely.

Either way, label-free pseudo-labels become useless: wrong on T15, absent on T5.

### 5.3 Labelled recalibration works and compounds (E15, E16)

| | Frozen | Supervised | sup20 |
|---|---|---|---|
| T15, sessions 18–44 (PER) | 0.615 | **0.300** | 0.459 (50% of gap) |
| T5, A2 recipe (CER) | 0.463 | **0.234** | — (≈ 7 labels per session) |

On T15, the decoder carried forward from a labelled update beats frozen on the next session in 24 of 26 transitions (mean −0.18). *(Figure 2.)*

### 5.4 Label-free self-training does not help, and unguarded it harms (E14–E16)

| Arm | T15 gap recovered (harmed) | T5 locked recipe | T5 A2 recipe |
|---|---|---|---|
| naive | **−13.5% (22/24)** | −5.0% (3/11) | **−35.5% (9/11)** |
| selfcal | −1.2% (1/24) | +0.5% (0/11) | −10.2% (7/11) |
| selflex | +0.2% (2/24) | 0.0% (0/11) | 0.0% (0/11) |

The gated arms avoid most harm only by refusing updates. selflex kept 0 updates on T15 sessions 18–44 and 0 on T5.

### 5.5 Why the gate fails: entropy cannot certify an update

Self-training minimises CTC loss towards the model's own outputs, so it sharpens those outputs and lowers entropy *whether or not the targets are right*. Two cases show the gate approving a harmful update:
- **T15, session 16:** 23 pseudo-labels with true PER only 0.071 were accepted (entropy fell; agreement 0.91), yet val PER rose 0.157 → 0.202.
- **T5:** a single pseudo-label with CER 0.355 was accepted (entropy 0.187 → 0.175; agreement 0.90). It raised that session's CER 0.302 → 0.332, and the carried-forward state then worsened 7 of 11 later sessions.

A gate built on the model's own outputs cannot detect errors the model is confident about.

### 5.6 How much recalibration is enough? (pending)

Amendment A3, preregistered before running: K ∈ {5, 10, 20, 40} labels every M ∈ {1, 2, 4} sessions, A2 recipe, headline sessions 18–44. `bud20_every1` must reproduce sup20 (0.459). *Waiting for GPU quota.*

### 5.7 Knowing when to ask (E13)

The session monitor (calibration fit only) predicts deployment session PER with Spearman 0.84. Its alarm catches 22 of 24 bad sessions with 0 false alarms, and first fires on day 84. It underestimates magnitude (predicted 0.36 vs true 0.55). On T15, drift was fast enough that the ask arm asked on 21 of 24 sessions (44.6% of the gap recovered, versus 49.6% for asking always).

## 6 Discussion

**What a clinical iBCI should do.** On these data, the safe and effective policy is **monitored, label-efficient recalibration**, not silent self-training. The monitor is reliable; self-certification of updates is not.

**Implications for self-training methods.** Methods that rely on confidence-calibrated or language-model-corrected pseudo-labels should report harm per session against a frozen baseline, and should not use entropy-based acceptance as a safety argument. Our results do not rule out language-model-corrected pseudo-labels at low drift (days 70–100 on T15, where pseudo-label PER was 0.10–0.16). They do show that the regime where help is needed most (PER > 0.5) is the regime where self-generated labels are mostly wrong.

**Limitations.**
- Two participants, one with speech.
- Greedy decoding without a language model; word error rate with an LM is not reported.
- Released sessions are days to months apart. Daily use might allow smaller steps between updates.
- H2 sessions are small (about 14 sentences).
- The ask20 arm ran without its lexicon filter (a disclosed deviation), and selflex is exploratory on T15.
- The A2 recipe was tuned on T15 supervised data. It was applied to H2 unchanged.

## 7 Reproducibility

Protocols: `paper/chrono_protocol.md`, `paper/chrono_amendments.md` (A1–A3), `paper/h2_protocol.md` (H2-A1–A3), with SHA-256 stamps. Kaggle job builders: `paper/kaggle/`. Per-session results: `paper/results/`. Figures: `paper/fig_drift.py`, `paper/fig_arms.py`. Interactive viewer: `ibl/viewer/speech.html`.

## References (to be completed with full citations)

- Card et al. *An accurate and rapidly calibrating speech neuroprosthesis.* NEJM 2024.
- Willett et al. *A high-performance speech neuroprosthesis.* Nature 2023.
- Willett et al. *High-performance brain-to-text communication via handwriting.* Nature 2021.
- Fan et al. *Plug-and-play stability for intracortical brain–computer interfaces* (CORP). NeurIPS 2023.
- ALIGN. arXiv 2603.18299, 2026.
- Wilson et al. Unsupervised recalibration by HMM target inference. Nat. Biomed. Eng. 2025.
- Karpowicz et al. *FALCON benchmark.* NeurIPS 2024 Datasets & Benchmarks.
