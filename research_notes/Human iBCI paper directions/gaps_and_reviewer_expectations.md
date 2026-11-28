# Gaps and Reviewer Expectations for Human iBCI Reliability Papers at ML Venues (ICML / NeurIPS / ICLR)

Research date: 2026-11-28. Evidence labels used throughout:
- **[V-page]** = page actually fetched and read this session.
- **[V-search]** = seen only in a search-engine result summary/snippet this session (page not fully read; treat with moderate caution).
- **[T]** = from my prior training knowledge, NOT re-verified this session (URLs given are canonical arXiv/proceedings links I believe correct, but the report writer should treat these as unverified).

Inaccessible sources this session (important for the report writer):
- **OpenReview reviews could not be read.** `api2.openreview.net/notes?forum=IuU0wcO0mo` (POYO+) redirected to an OpenReview bot "challenge" page; no reviewer text for POYO+, NEDS, NDT3, FALCON or MtM was obtained. Every statement below about "what reviewers criticise" is therefore inference, not quoted review text.
- bioRxiv returned HTTP 429 for the full text of the 2026 brain-to-text uncertainty preprint (abstract page was readable).
- Nature (Communications Biology MINDFUL paper) redirected to a login/cookie wall; PubMed (EEG conformal-gating paper) returned a cookie wall.
- The NeurIPS 2025 NDT3 PDF was downloaded but could not be text-extracted (no PDF tooling installed).

---

## Q1. Which neural-decoding / BCI / neural-foundation-model papers were accepted at ML venues 2023-2026, what did they use (datasets, baselines, ablations, subjects), and what do reviewers expect?

### Takeaway
Accepted ML-venue neural-decoding papers are overwhelmingly *scale/architecture/benchmark* papers (POYO, POYO+, NDT2, NDT3, NEDS, MtM, FALCON, SPINT) that evaluate on many sessions/animals with public benchmarks; reliability (calibration, label-free accuracy estimation, safe adaptation) is essentially absent from the accepted set, which is both the opportunity and the risk. Reviewer criticisms could not be read directly (OpenReview blocked), so expectations below are inferred from what accepted papers chose to include.

### Cited Findings
**Accepted papers and their evaluation setups**
- NDT3, "A Generalist Intracortical Motor Decoder" (Ye, Rizzoglio, ..., Gaunt, Wehbe et al.) is in the NeurIPS 2025 proceedings; abstract: autoregressive Transformer pretrained on ~2000 hours of spiking activity paired with motor covariates from >30 monkeys and humans; benefits 8 downstream decoding tasks and generalizes to a variety of distribution shifts — [V-search: NeurIPS 2025 proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a00000e6a2208172700510bcd69d48e9-Abstract-Conference.html); preprint [V-search: bioRxiv](https://www.biorxiv.org/content/10.1101/2025.02.02.634313.full.pdf)
- NDT3 preprint reports pretrained models beat from-scratch and linear baselines on downstream data up to ~1.5 h; per-modality linear read-in/read-out; checkpoints of 45M and 350M parameters released under CC-BY-NC-4.0 — [V-search: bioRxiv](https://www.biorxiv.org/content/10.1101/2025.02.02.634313.full.pdf); [V-search: Hugging Face](https://huggingface.co/joel99/ndt3/blob/main/README.md?code=true)
- A search summary of NDT3 states pretraining "occludes" further cross-subject transfer but not cross-session transfer (i.e., a reported negative/limiting result was acceptable at NeurIPS) — [V-search: NeurIPS 2025 PDF](https://papers.nips.cc/paper_files/paper/2025/file/a00000e6a2208172700510bcd69d48e9-Paper-Conference.pdf) (could not extract the PDF text myself to confirm wording)
- FALCON (Karpowicz, Ye, ..., Pandarinath et al.) accepted to NeurIPS 2024 Datasets & Benchmarks; motivates that iBCI neural data is nonstationary so decoders need recalibration; five datasets each with calibration data, optional few-shot recalibration data, and private held-out evaluation data; evaluation on authors' platform where submitted code returns behavioural predictions; seeded with baselines "spanning several classes" of approaches — [V-search: NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8c2e6bb15be1894b8fb4e0f9bcad1739-Abstract.html); [V-search: bioRxiv 2024.09.15.613126](https://www.biorxiv.org/content/10.1101/2024.09.15.613126.full.pdf); [project page](https://snel-repo.github.io/falcon)
- [T] FALCON's five datasets are H1 (human 7-DoF reach attempt), H2 (human handwriting), M1/M2 (monkey), B1 (songbird); baselines include zero-shot/linear decoders, NDT2 multi-session, and alignment/stabilization methods (e.g. NoMAD, CycleGAN, latent alignment) — [FALCON bioRxiv](https://www.biorxiv.org/content/10.1101/2024.09.15.613126.full.pdf) (dataset/baseline list from memory, verify)
- SPINT (NeurIPS 2025 poster): permutation-invariant transformer over unordered neural units for cross-session iBCI nonstationarity; few-shot, gradient-free adaptation using small unlabeled test-session data; evaluated on FALCON motor datasets — [V-search: NeurIPS 2025 poster](https://neurips.cc/virtual/2025/loc/san-diego/poster/117484); [V-search: proceedings PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/24c8d2fe8520746f0084174b75b93ebe-Paper-Conference.pdf); [arXiv 2507.08402](https://arxiv.org/pdf/2507.08402)
- POYO+ "Multi-session, multi-task neural decoding from distinct cell-types and brain regions" published at ICLR 2025 (OpenReview forum IuU0wcO0mo); extends POYO to calcium imaging, multi-region/cell-type, regression/classification/segmentation tasks — [V-search: project page](https://poyo-plus.github.io); a 2026 third-party paper characterizes POYO+ as depending on full supervision — [V-search: CalM arXiv 2604.04958](https://arxiv.org/pdf/2604.04958)
- NEDS "Neural Encoding and Decoding at Scale" (Yizi Zhang et al.) is in PMLR vol. 267 (ICML 2025); multi-task masking alternating neural, behavioural, within- and cross-modality masks; SOTA encoding and decoding when pretrained on multi-animal data and fine-tuned on new animals; multimodal NEDS beat unimodal on all tasks except block decoding — [V-search: PMLR](https://proceedings.mlr.press/v267/zhang25bw.html); [V-search: arXiv 2504.08201](https://arxiv.org/html/2504.08201v2)
- [T] NEDS and MtM ("Towards a 'universal translator' for neural dynamics at single-cell, single-spike resolution", NeurIPS 2024) are evaluated on the IBL repeated-site Neuropixels dataset (mouse, many sessions; tens of animals) — [MtM arXiv 2407.14668](https://arxiv.org/abs/2407.14668)
- [T] POYO (Azabou et al., NeurIPS 2023): ~100+ sessions / ~158 sessions from 7 nonhuman primates, ~27k neurons; unit-identity embeddings with few-shot unit re-identification for new sessions — [arXiv 2310.16046](https://arxiv.org/abs/2310.16046)
- [T] NDT2 (Ye et al., NeurIPS 2023): multi-context pretraining across sessions/subjects/tasks, including human iBCI data (Pitt) and monkey data — [bioRxiv 2023.09.18.558113](https://www.biorxiv.org/content/10.1101/2023.09.18.558113)
- [T] BrainBERT (Wang et al., ICLR 2023): self-supervised on intracranial (sEEG) recordings from ~10 subjects; Neuroformer (Antoniades et al., ICLR 2024): multimodal generative pretraining on mouse two-photon data — [BrainBERT arXiv 2302.14367](https://arxiv.org/abs/2302.14367); [Neuroformer arXiv 2311.00136](https://arxiv.org/abs/2311.00136)
- CORP / "Plug-and-Play Stability for Intracortical BCIs: A One-Year Demonstration..." (Fan et al.) is a NeurIPS 2023 main-conference paper: uses a language model to correct communication-BCI outputs and retrains the decoder on those corrected outputs; authors note it may struggle with substantial nonstationarity or low decoding accuracy — [V-search: NeurIPS 2023 PDF](https://proceedings.neurips.cc/paper_files/paper/2023/file/83a14a36de4502bac5b580db36e81858-Paper-Conference.pdf); [arXiv 2311.03611](https://arxiv.org/pdf/2311.03611)
- NeurIPS 2025 hosted a workshop "Foundation Models for the Brain and Body" with spike/LFP multimodal decoding papers on OpenReview — [V-search: workshop paper](https://openreview.net/pdf/3916d2d1d5fdf01bf85655914ff369c27d8a4e93.pdf)
- Brain-to-Text Benchmark '24: decoders scored by WER on a held-out private set of 1,200 sentences; baseline 9.7% WER, top entrant 5.8% — [V-search: arXiv 2412.17227](https://arxiv.org/pdf/2412.17227)
- Brain-to-Text '25 (Kaggle): BrainWhisperer preprint reports 8.7% end-to-end WER, placed 4th of 466 teams, and lists adaptive confidence thresholds only as future work — [V-search: arXiv 2603.13321](https://arxiv.org/html/2603.13321v1); BIT cross-species foundation-model preprint reports SOTA on '24 and '25 with n-gram LM, end-to-end WER 24.69% -> 10.22% — [V-search: arXiv 2511.21740](https://arxiv.org/abs/2511.21740v2)

**Reviewer criticism**
- No OpenReview review text was retrievable this session (bot challenge page) — [attempted: OpenReview API](https://api2.openreview.net/notes?forum=IuU0wcO0mo)

### Inferences
- Common "evaluation contract" across accepted papers: public benchmark(s) (FALCON, Brain-to-Text '24/'25, IBL, NLB), multiple sessions spanning days-months, comparison to (i) linear/Wiener-filter or GRU baselines, (ii) the prior SOTA foundation model (NDT2/NDT3/POYO), (iii) alignment/stabilization baselines (NoMAD, CycleGAN, Stabilizer) when cross-session claims are made, plus scaling or data-quantity ablations.
- Human-participant counts in accepted ML papers are small (FALCON has 2 human datasets; Brain-to-Text '24/'25 are each one participant). ML reviewers appear to accept n = 1-2 humans *if* there are many sessions and public data, but a paper whose claim is "reliability across days" will likely be asked for at least two human datasets (e.g. FALCON H1 + H2, and/or T12 '24 + T15 '25), and monkey datasets (FALCON M1/M2) for breadth.
- Likely reviewer criticisms for a reliability paper (inferred, not quoted): "only one/two participants", "offline replay rather than closed-loop", "the gains are within session-to-session noise — show CIs over sessions", "compare with simple baselines (max-softmax, entropy, temperature scaling, last-session-recalibrate)", "is the method specific to neural data or just an application of ATC/conformal?" (novelty-as-application risk), and "does it hold for the strongest decoder (NDT3/foundation-model features)?".
- Benchmarks/Datasets & Benchmarks track is a realistic venue for a reliability *benchmark/protocol* (FALCON is the precedent); the main track will want a method with a theory or a clearly neural-specific insight.

### Gaps
- Actual OpenReview reviews/meta-reviews for POYO+, NEDS, NDT3, MtM, FALCON (blocked). The report writer should state that reviewer criticisms are inferred.
- Exact NDT3 downstream task list, compute budget and limitations section (PDF not extractable).
- Whether any 2026 ICML/ICLR main-track paper (ICLR 2026, ICML 2026) specifically on iBCI reliability was accepted — search found none, but acceptance lists were not checked directly.

---

## Q2. Which general-ML reliability tools could transfer (unsupervised accuracy estimation, conformal under shift, selective prediction, safe TTA), and have any been applied to neural decoding / BCI?

### Takeaway
The general-ML toolbox is mature, but its application to *intracortical* decoders is thin: I found no peer-reviewed ATC/DoC/agreement-on-the-line style accuracy estimator for iBCIs, no conformal guarantee for brain-to-text, and no do-no-harm/rollback TTA for iBCIs. The closest neural work is EEG/auditory-attention (accuracy estimation, conformal gating), a Communications Biology drift metric (MINDFUL), and a 2026 bioRxiv paper showing CTC brain-to-text decoders are overconfident.

### Cited Findings
**General ML (all [T], not re-fetched this session)**
- ATC: learn a confidence threshold on source so the fraction above it matches source accuracy, then predict target accuracy as fraction above threshold; also argues label-free OOD accuracy estimation is impossible in general without assumptions — [Garg et al., ICLR 2022, arXiv 2201.04234](https://arxiv.org/abs/2201.04234)
- DoC (difference of confidences) as a predictor of accuracy drop — [Guillory et al., ICCV 2021, arXiv 2107.03315](https://arxiv.org/abs/2107.03315)
- Agreement-on-the-line: ID-vs-OOD agreement of model pairs is linearly related, enabling label-free OOD accuracy estimation — [Baek et al., NeurIPS 2022, arXiv 2206.13089](https://arxiv.org/abs/2206.13089)
- Deng & Zheng: "Are labels always necessary for classifier accuracy evaluation?" (meta-datasets / AutoEval regressions from dataset statistics to accuracy) — [CVPR 2021, arXiv 2007.02915](https://arxiv.org/abs/2007.02915)
- Weighted conformal prediction under covariate shift — [Tibshirani et al., NeurIPS 2019, arXiv 1904.06019](https://arxiv.org/abs/1904.06019); conformal beyond exchangeability — [Barber et al., Ann. Stat. 2023, arXiv 2202.13415](https://arxiv.org/abs/2202.13415); Adaptive Conformal Inference (online long-run coverage under arbitrary shift, needs feedback labels) — [Gibbs & Candès, NeurIPS 2021, arXiv 2106.00170](https://arxiv.org/abs/2106.00170)
- Conformal language modeling (sets of generated sequences with coverage, sampling + rejection) — [Quach et al., ICLR 2024, arXiv 2306.10193](https://arxiv.org/abs/2306.10193); conformal risk control — [Angelopoulos et al., ICLR 2024, arXiv 2208.02814](https://arxiv.org/abs/2208.02814)
- TTA failure modes: "On Pitfalls of Test-Time Adaptation" (TTAB) shows TTA can degrade under realistic shifts and hyperparameter choice is hard without labels — [Zhao et al., ICML 2023, arXiv 2306.03536](https://arxiv.org/abs/2306.03536); SAR "Towards stable TTA in dynamic wild world" (collapse under mixed shifts, small batch) — [Niu et al., ICLR 2023, arXiv 2302.12400](https://arxiv.org/abs/2302.12400)

**Applications to neural data / BCI found this session**
- Unsupervised accuracy estimation for auditory-attention-decoding BCIs (EEG): estimates decoder accuracy without labels and the training needed to reach a target accuracy; estimates track actual performance — [V-search: IEEE TBME 2025, doi 10.1109/tbme.2025.3542253](https://doi.org/10.1109/tbme.2025.3542253); [PubMed 40031838](https://pubmed.ncbi.nlm.nih.gov/40031838/)
- MINDFUL (Communications Biology 2024, chronic human intracortical recordings): holds decoder fixed and measures neural instability from tuning and latent changes, used to predict closed-loop performance without true intentions; performance stable for months then degraded — [V-search only; page behind cookie wall: Commun. Biol.](https://www.nature.com/articles/s42003-024-06784-4)
- Conformal gating for cross-session motor-imagery BCIs (EEG): conformal gates withhold uncertain commands under cross-session shift; reliability framed as a commands-issued vs wrong-commands trade-off; framework for choosing calibration sources — [V-search only; PubMed 42805221](https://pubmed.ncbi.nlm.nih.gov/42805221/)
- ConformalHDC (arXiv 2602.21446): conformal + hyperdimensional computing "with application to neural decoding" — content not verified — [V-search: arXiv](https://arxiv.org/pdf/2602.21446)
- "Probabilistic Co-Control in BCIs: Uncertainty as a Control Signal in Brain-to-Text Decoding" (Huang, Narasimha, Patel, Sristi, Mishne, Gilja; UCSD; bioRxiv, posted 2026-04-06): CTC-trained brain-to-text decoders are systematically overconfident, even when wrong; extends ECE and resolution to sequence/word level; replacing CTC with a two-stage cross-entropy formulation gives more reliable probabilities without accuracy loss and helps LM re-ranking and error detection. Abstract does not address cross-day shift, conformal guarantees, or explicit abstention. (Gilja discloses Neuralink shares and Paradromics role.) — [V-page: bioRxiv abstract](https://www.biorxiv.org/content/10.64898/2026.04.02.715749v1)
- Unsupervised cursor-iBCI recalibration with an HMM producing pseudo-labels with confidence estimates; reported to outperform subspace stabilization (Nature BME 2025) — [V-search: Nat. Biomed. Eng.](https://www.nature.com/articles/s41551-025-01536-z)
- ALIGN (Zhang, Li, Sabatini, Aoi, Mishne; arXiv 2603.18299, March 2026, no venue listed): semi-supervised multi-domain adversarial cross-session adaptation for intracortical speech decoding; claims better PER/WER on unseen sessions; abstract mentions no safeguard, fallback or reliability estimation — [V-page: arXiv abstract](https://arxiv.org/abs/2603.18299). A search summary of its HTML says LM pseudo-labels become systematically wrong once error rates are high, compounding errors when the test session is far from the last labeled session — [V-search: arXiv HTML](https://arxiv.org/html/2603.18299v1)
- Other TTA on neural data: SNN membrane-potential-alignment TTA for intracortical decoding, no movement labels — [V-search: arXiv 2606.14866](https://arxiv.org/pdf/2606.14866); Tent-style TTA for sEEG speech decoding — [V-search: arXiv 2509.24700](https://arxiv.org/html/2509.24700); EDAPT continual (supervised) online adaptation — [V-search: arXiv 2508.10474](https://arxiv.org/pdf/2508.10474)
- Runtime safety monitor for neural-signal-controlled robotics: kept safety rates high when decoder accuracy was poor but intervention rate rose as accuracy fell (gating, not adaptation rollback) — [V-search: arXiv 2511.20570](https://arxiv.org/pdf/2511.20570)
- An informal GitHub project tests label-free "agents" around a frozen decoder on FALCON H1; the author notes the label-free verifier was fooled by a single gain change (not peer-reviewed; useful as a warning about failure modes) — [V-search: GitHub neurorecursion](https://github.com/sandeepvijayarao09/neurorecursion)

### Inferences
- The specific combination "ATC/DoC/agreement-on-the-line or AutoEval applied to iBCI decoders across days" appears unpublished at ML venues; the nearest neural analogues are EEG (TBME 2025) and MINDFUL (stability metric, not a calibrated accuracy estimator).
- For brain-to-text, the 2026 UCSD preprint establishes that *calibration* is broken and fixable, which removes "CTC is overconfident" as a novelty claim but makes a conformal/abstention layer on top a natural next step.
- iBCI data has structure that generic ML lacks and that a paper could exploit for novelty: (i) the language model gives a free, noisy "label" for speech/handwriting; (ii) task structure (cued targets, trial structure, HMM over targets) gives weak supervision for motor BCIs; (iii) neural-side shift statistics (firing-rate drift, latent-manifold change, MINDFUL-like metrics) are observable without labels.

### Gaps
- Could not verify full text of MINDFUL, the EEG conformal-gating paper, ConformalHDC, or the HMM recalibration paper (cookie walls / not fetched).
- Did not find (in limited search) any NeurIPS/ICML/ICLR paper applying conformal prediction to sequence-output neural decoders; a dedicated search on "conformal speech neuroprosthesis" / "selective prediction neuroprosthesis" would strengthen the claim of openness.

---

## Q3. Three candidate directions: closest prior work, is it open, what result convinces reviewers, main risks

### Takeaway
Direction (1) label-free cross-day accuracy estimation is the most open and the most compute-friendly, with the clearest "general ML method meets neural-specific signal" story; (3) safe adaptation with a certified fallback is open and high-impact but harder to make rigorous; (2) conformal brain-to-text is partially pre-empted on calibration (UCSD 2026) and constrained by single-participant data, but conformal coverage/abstention under cross-day shift is still open.

### Cited Findings
**Direction 1 — label-free estimation of decoder accuracy across days (human iBCI)**
- Closest prior work: MINDFUL (stability metric predicting closed-loop performance without intentions, human intracortical) — [V-search: Commun. Biol. 2024](https://www.nature.com/articles/s42003-024-06784-4); unsupervised accuracy estimation for EEG auditory attention decoding — [V-search: IEEE TBME 2025](https://doi.org/10.1109/tbme.2025.3542253); general methods ATC/DoC/AoL/AutoEval — [T: arXiv 2201.04234](https://arxiv.org/abs/2201.04234), [T: arXiv 2206.13089](https://arxiv.org/abs/2206.13089)
- Benchmarks enabling it: FALCON's held-out multi-day evaluation splits for human H1/H2 — [V-search: NeurIPS 2024 D&B](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8c2e6bb15be1894b8fb4e0f9bcad1739-Abstract.html)
- Known pitfall: a label-free verifier fooled by a simple gain change on FALCON H1 (informal) — [V-search: GitHub](https://github.com/sandeepvijayarao09/neurorecursion); ATC paper's impossibility result implies assumptions must be stated — [T: arXiv 2201.04234](https://arxiv.org/abs/2201.04234)

**Direction 2 — calibrated confidence / conformal guarantees with abstention for brain-to-text or handwriting**
- Closest prior work: UCSD 2026 preprint (CTC overconfidence; sequence-level ECE/resolution; CE alternative; no conformal, no cross-day) — [V-page: bioRxiv](https://www.biorxiv.org/content/10.64898/2026.04.02.715749v1); EEG conformal gating under session shift — [V-search: PubMed](https://pubmed.ncbi.nlm.nih.gov/42805221/); conformal language modeling — [T: arXiv 2306.10193](https://arxiv.org/abs/2306.10193)
- BrainWhisperer lists adaptive confidence thresholds as future work, i.e. top Brain-to-Text '25 entrants have not done it — [V-search: arXiv 2603.13321](https://arxiv.org/html/2603.13321v1)
- Data: Brain-to-Text '24 (1,200 private test sentences) — [V-search: arXiv 2412.17227](https://arxiv.org/pdf/2412.17227)

**Direction 3 — safe (do-no-harm) unsupervised adaptation with certified fallback**
- Closest prior work: CORP (LM-pseudo-label retraining; authors flag failure under large nonstationarity / low accuracy) — [V-search: NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/83a14a36de4502bac5b580db36e81858-Paper-Conference.pdf); ALIGN (pseudo-labels systematically wrong at high error rates; no fallback) — [V-page abstract / V-search HTML](https://arxiv.org/abs/2603.18299); HMM unsupervised recalibration with pseudo-label confidence — [V-search: Nat. BME 2025](https://www.nature.com/articles/s41551-025-01536-z); SPINT gradient-free adaptation — [V-search: NeurIPS 2025](https://neurips.cc/virtual/2025/loc/san-diego/poster/117484); TTA-can-harm literature — [T: TTAB arXiv 2306.03536](https://arxiv.org/abs/2306.03536)
- Search found no paper that compares an adapted decoder to a frozen fallback and rolls back when adaptation degrades — [V-search summary of query results incl. arXiv 2511.20570](https://arxiv.org/pdf/2511.20570)

### Inferences
**Direction 1 (recommended primary, inference):**
- Open? Yes, at ML venues, as far as this search reached. Novelty angle: show that generic confidence-based estimators (ATC, DoC, max-softmax, entropy) fail on iBCI drift (e.g. gain changes / channel dropout keep confidence high), then propose an estimator combining decoder confidence with neural-side shift statistics and/or LM/task-structure agreement, ideally with a bound or a falsifiable assumption.
- Convincing result: across all held-out days in FALCON H1, H2 (+ M1/M2 for breadth) and Brain-to-Text '24/'25, report MAE of predicted vs true accuracy (R², WER) per day, rank correlation, and a *decision* metric (e.g. "detect days needing recalibration" AUROC, or recalibration-trigger regret), against ATC/DoC/AoL/AutoEval/MINDFUL-style baselines, with CIs across days and on more than one decoder family (linear/GRU and an NDT3 or POYO checkpoint).
- Risks: few human participants; regression targets (R² for continuous decoders) need adapting ATC-style methods to regression; reviewers may see it as "application of ATC"; estimator may track only gross drift. Compute: cheap (inference + small decoders), fits M5 + ~30 T4-hours/week.

**Direction 2:**
- Open? Calibration is partially pre-empted (UCSD 2026); conformal coverage *under cross-day shift* with word/sentence-level abstention is still open. Exchangeability is broken across days, so the honest framing is weighted/online conformal (ACI) with LM-derived or user-confirmed feedback, or a "coverage degrades by X under shift, here is a fix" result.
- Convincing result: risk-coverage curves (WER vs fraction accepted) across held-out days, empirical coverage vs nominal per day, comparison to temperature scaling, the UCSD CE approach, and naive split conformal.
- Risks: each brain-to-text dataset is one participant; strong LMs (and big decoders) are compute-heavy; "abstain" utility is hard to argue without user studies; overlap with the UCSD group, who could publish the conformal follow-up first.

**Direction 3:**
- Open? Yes; the explicit "never worse than frozen decoder with probability ≥ 1-δ" framing appears absent for iBCIs. But a certified fallback needs a label-free performance estimate — i.e. it depends on Direction 1. A combined paper ("estimate, then adapt only when certified-safe") could be the strongest story.
- Convincing result: across many days, adapted-with-gate never significantly worse than frozen on any day (worst-day regret), while recovering most of the adaptation gain on average; stress tests with synthetic channel dropout/gain shifts where naive TTA (CORP-style, Tent, ALIGN-style) collapses.
- Risks: "certified" requires assumptions reviewers will probe; offline replay cannot capture closed-loop user adaptation; more engineering.

### Gaps
- Not verified whether MINDFUL already reports a quantitative predicted-vs-actual accuracy correlation strong enough to pre-empt Direction 1 (paper inaccessible) — the report writer should flag this as the key novelty check.
- Not verified whether the UCSD group (Mishne/Gilja) has a conformal or cross-day follow-up; both ALIGN and the uncertainty preprint come from overlapping authors (Mishne), suggesting an active competitor on Directions 2/3.
- No information gathered on how many held-out days per human FALCON dataset are publicly labelled versus private (affects whether Direction 1 can be evaluated locally or only via the FALCON evaluation server).
