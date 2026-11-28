# Human iBCI accuracy saturates while reliability stays open

The direction with the best realistic chance is **shift-aware selective prediction for intracortical brain-to-text**. In plain terms, the decoder should know which decoded sentences to hold back, and that judgement should stay valid on later, unseen recording days. It can be tested on three openly downloadable, CC0, single-participant datasets with labels on every day: T15 speech (45 days over 611 days), T12 speech (19 days) and T5 handwriting (26 days over 509 days). The released T15 baseline decoder keeps the compute within a MacBook Air plus about 30 Kaggle GPU-hours a week, provided the 60–300 GB n-gram language models are dropped. It is open because the research team found **no conformal-prediction or selective-prediction study on human intracortical speech or handwriting decoding**. The closest work (UCSD, bioRxiv 2026) shows CTC brain-to-text decoders are overconfident, but it is offline and does not test abstention or coverage on real held-out days ([Huang et al. 2026](https://www.biorxiv.org/content/10.64898/2026.04.02.715749v1.full)).

The project's own preregistered FALCON study points the same way. On held-out human days, a label-free score built from input firing-rate drift failed (ρ = −0.015 against −0.88 in development), so a reliability paper should lean on output-side and language-model signals rather than input-drift statistics. Two directions follow behind:

- **Second:** a preregistered, multi-participant test of label-free decoder-degradation monitors on the new BrainGate 20-year release, which is more naturally a Datasets & Benchmarks paper.
- **Third:** harm-aware label-free adaptation with a frozen-decoder fallback, building on the project's robust re-normalisation result. It is valuable but crowded and partly undermined by the trust-score failure.

Three warnings matter before any work starts:

- **The FALCON H1 DANDI page embeds a data-use agreement that prohibits redistribution "in any manner"**, despite its CC-BY-4.0 tag.
- **The top FALCON H2 leaderboard entry (0.000 held-out WER, zero variance, flagged as pretrained on outside data) is not credible.**
- **The NDT3 pretrained checkpoints are documented as incompatible with pre-Ampere GPUs such as Kaggle's T4 and P100.**

*Evidence conventions.* Claims with a citation come from pages, APIs or abstracts the research team read. "[unverified]" marks claims seen only in search snippets or recalled. "(inference)" marks this report's own reasoning. The team could not read any OpenReview reviews because a bot challenge blocked them, so everything said about reviewer expectations is inferred from what accepted papers contain, not quoted from reviews.

## Decoders improved fast, but reliability was never scored

### Motor decoding and day-to-day drift

The reference point for human Utah-array drift is FALCON (NeurIPS 2024 Datasets & Benchmarks). Its human datasets are:

- **H1:** Pittsburgh, 7-DoF attempted reach and grasp, open loop. 6 held-in sessions over 20 days and 7 held-out sessions over 15 days. Each held-out session has only 1.5–1.8 min of calibration data.
- **H2:** BrainGate2 participant T5, handwriting. 21 held-in sessions over 287 days and 5 held-out sessions over 176 days.

Scoring is causal, timestep by timestep, on private data through EvalAI ([FALCON paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)). The paper's own baselines show how hard human drift is. On H1, the best few-shot supervised method (NDT2 Multi) reached **0.52 held-out R² against 0.63 for its oracle**. The unsupervised aligners NoMAD and CycleGAN scored **0.13 and 0.12, below a static Wiener filter's 0.16**, the strongest benchmark evidence that 2022–23-era manifold alignment transfers poorly to a 7-D human task ([FALCON paper, Table 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)). The authors name two limitations themselves. Their evaluation "may be susceptible to promoting models that exploit trial structure". And their NDT2 Multi few-shot setup, which trains on calibration data from later sessions, is "an implausible design for real-world use".

The 2025 model wave added scale but did not solve drift:

- **NDT3** (NeurIPS 2025) pretrained an autoregressive Transformer on about 2,000 hours of spiking from more than 30 monkeys and humans. The authors state that scaling "seems unlikely to resolve limitations stemming from sensor variability" ([NDT3 proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a00000e6a2208172700510bcd69d48e9-Abstract-Conference.html)). Its public FALCON entries reach 0.556–0.584 held-out R², barely above NDT2's few-shot score ([EvalAI H1 API](https://eval.ai/api/jobs/challenge_phase_split/5747/leaderboard/?page_size=100)).
- **SPINT** (NeurIPS 2025) offers gradient-free, permutation-invariant adaptation from unlabelled calibration trials ([SPINT GitHub](https://github.com/shlizee/SPINT)). Its public H1 entry is only 0.289.
- **POSSM** (NeurIPS 2025) is the POYO-family spike-tokenising state-space model tested on human handwriting and speech. It reports Transformer-level accuracy at up to 9× faster GPU inference, and monkey pretraining helped human handwriting ([arXiv 2506.05320](https://arxiv.org/abs/2506.05320)).
- **POYO+** (ICLR 2025) works on calcium imaging and is irrelevant to Utah arrays ([project page](https://poyo-plus.github.io)).

Recalibration research has meanwhile split into two camps, and the most important recent result separates them. In Wilson et al. (Nat Biomed Eng, Dec 2025), a hidden Markov model infers the user's intended targets and the decoder is retrained on them. It beat distribution-alignment methods in two months of closed-loop simulation and in one month with a human participant. On a five-year offline dataset, "data-distribution-matching approaches appear to accumulate compounding errors over time" while target-inference methods did not ([Wilson et al. abstract](https://doi.org/10.1038/s41551-025-01536-z)). TCLA (arXiv, Sep 2026) reports catastrophic failures directly: alignment drove R² negative in **6.8% of long-term session pairs and 12.9% of cross-subject pairs** on non-human primate data ([arXiv 2609.27441](https://arxiv.org/abs/2609.27441)). The older CORP approach (NeurIPS 2023) retrains on language-model-corrected outputs and held 93.84% online handwriting accuracy over 403 days in one participant ([arXiv 2311.03611](https://arxiv.org/abs/2311.03611)). On label-free performance *monitoring*, MINDFUL measures KL divergence between the current neural distribution and the one at decoder training. It correlated with closed-loop cursor performance at **r = 0.93 and 0.72** in two BrainGate2 participants over 142 and 28 days ([Pun et al. 2024](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11494208/)). The team found **no published method that predicts R² for high-DoF decoding without labels** (that absence may partly reflect the search).

### Brain-to-text and its saturating benchmarks

Speech and handwriting decoders share one recipe: a recurrent network produces per-frame phoneme or character probabilities under a CTC loss, an n-gram language model decodes them, and in the speech systems an LLM rescores the candidates. The milestones are:

| System | Participant | Result | Source |
|---|---|---|---|
| Willett et al. 2021 | T5 | 90 characters/min handwriting, 5.9% raw online CER | [PMC8163299](https://pmc.ncbi.nlm.nih.gov/articles/PMC8163299/) |
| Willett et al. 2023 | T12 | 9.1% WER on a 50-word vocabulary; about 23.8% on 125,000 words [unverified; PubMed blocked] | [PMC10468393](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10468393/) |
| Card et al. 2024 | T15 | 90.2% accuracy on a 125,000-word vocabulary on day 2, 97.5% sustained over 8.4 months | [PubMed 39141853](https://pubmed.ncbi.nlm.nih.gov/39141853/) |

Brain-to-Text '24 (on T12 data) moved WER from a 9.7% baseline to 5.77%. The winner used a diphone objective, a 10-model RNN ensemble and GPT-3.5 merging of candidates. Transformers and Mamba did not beat tuned RNNs ([arXiv 2412.17227](https://arxiv.org/html/2412.17227v1)). Brain-to-Text '25 on Kaggle (T15 data, 1,450 withheld sentences, 6.70% baseline) drew 466 teams. A sponsored post puts the 4th-place entry at 1.78% WER, 0.25 points behind first, which implies a winner near 1.5% (inference; no official results were found) ([TechCrunch sponsored](https://techcrunch.com/sponsor/tether/tether-is-setting-the-standards-forbrain-to-text-speech-decoding-withai-augmented-bci-implants/)). A later paper reports the top five at or below 2% ([arXiv 2611.18561](https://arxiv.org/pdf/2611.18561)). Neither benchmark rewards calibration, abstention or error flagging. BrainWhisperer, the 4th-place system, lists "adaptive confidence thresholds" only as future work ([arXiv 2603.13321](https://arxiv.org/html/2603.13321)). The BEST paper notes that overfit models become "overconfident and poorly calibrated" even as phoneme error falls ([arXiv 2610.23175](https://arxiv.org/html/2610.23175)). (Inference: at 1.5–2% WER on T15, accuracy is close to saturated for this participant. The useful remaining axes are stability across days, compute, and knowing which outputs are wrong.)

### Uncertainty and error detection

Two lines of work became concrete in 2025–26, and they have not been combined:

- **Neural error signals.** Hou et al. (bioRxiv 2025) show that speech motor cortex in T15 and T12 encodes whether a displayed decoded word is wrong. A real-time prototype caught **76.5% of errors at an 8.5% false-positive rate** ([PMC12259010](https://pmc.ncbi.nlm.nih.gov/articles/PMC12259010/)).
- **Decoder calibration.** Huang et al. (UCSD) measured calibration on the public T12 and T15 data. Baseline word-level calibration error (ECE) was 0.258 for T12 and 0.155 for T15. Word-level error-detection AUPR was only 0.547 on T15, but an oracle, uncertainty-aware version raised it above 0.96. Frame-wise cross-entropy training was better calibrated than CTC. Under simulated shift (electrode dropout, and a day-0 input layer reused on later days), the CTC model stayed overconfident. They did not test abstention policies or conformal prediction ([Huang et al. 2026](https://www.biorxiv.org/content/10.64898/2026.04.02.715749v1.full); workshop version at [NeurIPS 2025](https://neurips.cc/virtual/2025/131375)).

Conformal gating so far appears only in EEG motor imagery. There, ungated classifiers made confident wrong decisions 37.5% of the time under cross-session shift ([J Neural Eng 2026](https://iopscience.iop.org/article/10.1088/1741-2552/aead26)). It also appears in P300 and EMG work.

### Leaderboard entries that should not be trusted or compared against

The live FALCON EvalAI leaderboard, read through its public API on 28 Nov 2026, has moved far past the paper ([EvalAI H1 API](https://eval.ai/api/jobs/challenge_phase_split/5747/leaderboard/?page_size=100)). On H1, five entries score 0.71–0.75 held-out R², above the paper's NDT2 Multi oracle (0.629): "MLP ensemble" 0.750, "PAR label-free" 0.735, "H1 FSS" 0.718, "Credasis FSU-24" 0.712 and "label-free" 0.710. None links a paper, and most leave the data-use flags blank, so their claimed label-free status cannot be checked. (Inference: exceeding an oracle is not impossible, since the oracle bounds one model family rather than all methods. But FALCON's own warning about exploiting trial structure applies, and these entries cannot serve as baselines.)

Several other numbers need flagging:

- **The H2 entry "CTC decoder" reports 0.000 held-out WER, zero standard deviation and zero CER, against 0.028 held-in.** It is flagged as pretrained on outside data ([EvalAI H2 API](https://eval.ai/api/jobs/challenge_phase_split/5748/leaderboard/?page_size=100)). Getting the held-out split better than the training distribution, with perfect output, strongly suggests leakage from public T5 handwriting releases (inference).
- **B1 "template matching" beats the oracle** by about 2.7× in MSE ([EvalAI B1 API](https://eval.ai/api/jobs/challenge_phase_split/5752/leaderboard/?page_size=100)).
- **NeuroLens claims "leading performance on the FALCON benchmark"** ([arXiv 2610.02864](https://arxiv.org/abs/2610.02864)) but ranks fifth on the public M2 board ([EvalAI M2 API](https://eval.ai/api/jobs/challenge_phase_split/5751/leaderboard/?page_size=100)).
- **BEST's own Brain-to-Text '25 figures disagree with each other** (2.92%, 1.96% and 1.62%).
- **The FALCON paper is internally inconsistent** for RNN zero-shot on M2 (−0.07 in Table 1, 0.13 in Table 2).
- **Some leaderboard entries run slower than real time** (normalized latency above 1, for example 1.59 and 2.29 on H1), which a raw R² ranking hides.

## Five human datasets carry dense multi-day labels, and each has a catch

The research team pulled sizes, licences and session dates live from the DANDI and Dryad APIs. One practical change: Dryad file downloads by script now need a bearer token, while browser downloads still work without approval. "Fits" assumes roughly a 20 GB Kaggle working disk and 30 GB RAM. Those limits were assumed and not checked against Kaggle documentation, and unpacked archive sizes were not measured.

| Dataset (link) | Participants / arrays | Size | Licence and access | Days and span | Labels | Hidden test labels | Laptop / Kaggle |
|---|---|---|---|---|---|---|---|
| [FALCON H1, DANDI 000954](https://api.dandiarchive.org/api/dandisets/000954/versions/draft/) | 1 (Pittsburgh); two 96-ch arrays, 176 ch in released files | 0.10 GB | CC-BY-4.0 tag **plus embedded DUA banning redistribution and re-identification**; draft version only | 13 days; 39-day de-identified span | 7-D open-loop kinematics, eval mask | Yes (EvalAI) | Trivial |
| [FALCON H2, DANDI 000950](https://api.dandiarchive.org/api/dandisets/000950/versions/0.241029.1403/) | T5; two 96-ch arrays (192 ch) | 1.22 GB | CC-BY-4.0, published version | 26 days; 509-day span | Sentence prompts, 20 ms binned spikes | Yes (EvalAI) | Easy |
| [CORP, Dryad hqbzkh1p6](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.hqbzkh1p6) | T5 | 3.57 GB | CC0 | 21 public + 5 withheld sessions; about 1 year | Handwriting sentences, seed RNN, LM | 5 sessions withheld | Easy; **probably the same sessions as H2** (inference), so not independent |
| [Willett 2021 handwriting, Dryad wh70rxwmv](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.wh70rxwmv) | T5 | 1.41 GB | CC0 | Days [unverified]; 10.7 h | 1,000 sentences, 43,501 characters | No | Easy |
| [Brain-to-Text '24 / T12, Dryad x69p8czpq](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.x69p8czpq) | T12 (ALS); 4×64 electrodes implanted, 128 ch used ([Huang et al.](https://www.biorxiv.org/content/10.64898/2026.04.02.715749v1.full)) | 80.44 GB total; competitionData 3.67 GB | CC0 | 19 days | 10,850 or 12,100 sentences (sources conflict) | Yes: 1,200 sentences (EvalAI, open indefinitely) | competitionData fits; **3-gram LM needs ~60 GB RAM, 5-gram ~300 GB: infeasible** |
| [Brain-to-Text '25 / T15, Dryad dncjsxm85](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.dncjsxm85) | T15 (ALS); 256 electrodes, 512 features per bin | 11.59 GB, including a 0.48 GB pretrained RNN | CC0 on Dryad; Kaggle rules [unverified] | **45 days; post-implant days 25–636** | 10,948 (README) or 11,162 (CSV) sentences, with phoneme labels | Yes: test split unlabelled | Fits; unpacked size unknown |
| [BrainGate 20-year, Dryad x0k6djj1h](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.x0k6djj1h) | **14 participants, 20 arrays**; decoding archives for 9 | 84.73 GB; per participant 0.62–21.24 GB | CC0 (published 2026-09-09) | 2,289 array-yield sessions; **729 closed-loop decoding sessions**; spans [unverified] | Closed-loop cursor data (details unverified) | No | One participant at a time; T11 (21 GB) needs care |
| [MINDFUL, Dryad n2z34tn5s](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.n2z34tn5s) | T11, T5 | 0.41 GB | CC0 | T11: 15 days over 142; T5: 6 days over 28 | Closed-loop cursor, fixed decoders | No | Trivial (MATLAB) |
| [Wilson/PRIT, Dryad 1jwstqk6g](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.1jwstqk6g) | T5 | 1.69 GB | CC0 (T11 personal-use data removed as PHI) | "Five years"; session count [unverified] | Closed-loop cursor | No | Easy |
| [NoMAD T11, Dryad q83bk3jtp](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.q83bk3jtp) | T11; 192 ch | 0.25 GB | CC0 | 2 sessions | Memory-cursor task | No | Trivial |

Several other recent CC0 Dryad releases suit secondary or cross-task analyses more than drift studies:

| Dataset | Participants | Size |
|---|---|---|
| Inner speech ([Kunz 2025](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.gf1vhhn1j)) | 4 | 10.80 GB |
| Voice synthesis ([Wairagkar](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.2280gb64f)) | T15 | 26.87 GB |
| Bimanual typing ([Jude 2026](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.cz8w9gjjk)) | 2 | 38.03 GB |
| Locked-in speech ([Jude 2026](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.vq83bk481)) | not stated | 18.98 GB |
| Loudness ([Srinivasan 2026](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.2547d7x5w)) | T15, T16 | 2.47 GB |
| Whole-body mosaic ([Deo 2026](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.mpg4f4rg5)) | 8 (the most participants of any dataset found) | 0.38 GB |
| Gestures ([Vargas-Irwin 2025](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.cvdncjtcq)) | 2 | 1.72 GB |
| Drag-and-drop ([Gusman 2025](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.98sf7m0v1)) | T5, T11 | 8.23 GB |

Two other groups are not useful here. Pittsburgh and Chicago intracortical microstimulation data are **not openly downloadable**: they sit behind a DABI login (585.86 GB) or are available on request ([DABI](https://dabi.loni.usc.edu/projects/UH3NS107714); [UChicago](https://knowledge.uchicago.edu/records/c89zz-s4b91)). Human Neuropixels datasets are acute, intraoperative recordings lasting minutes, so they are useless for drift across days ([Paulk, Dryad](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.d2547d840)).

### Data-use flags

**FALCON H1 DUA.** The H1 DANDI description states "By downloading this dataset, you are agreeing to terms of the following Data Use Agreement". The terms forbid re-identification and contacting PIs about individual subjects, and say "redistribution of data in any manner is prohibited", alongside a CC-BY-4.0 tag ([DANDI 000954](https://api.dandiarchive.org/api/dandisets/000954/versions/draft/)). The project's README and protocol currently describe H1 only as "CC-BY-4.0" ([README](/Users/srijeetprasadbanerjee/Desktop/vision_neuro/README.md); [protocol](/Users/srijeetprasadbanerjee/Desktop/vision_neuro/trust/protocol.md)). (Inference on the safe practice:)

- Correct that wording.
- Never upload H1, even as a private Kaggle dataset; at 0.10 GB it can be fetched from DANDI inside each notebook.
- Check that public viewer files contain only summary statistics.

**Other restrictions:**

- **NDT3 licences differ.** The code is MIT ([GitHub](https://github.com/joel99/ndt3)), but the Hugging Face checkpoints are reported as CC-BY-NC-4.0 ([HF README, snippet](https://huggingface.co/joel99/ndt3/blob/main/README.md?code=true)).
- **The Kaggle packaging of Brain-to-Text '25** may carry competition rules that differ from the CC0 Dryad copy, so use the Dryad copy.
- **Dryad sentence and trial counts conflict with the papers** for both T12 and T15. Report the counts you load yourself.

## The project's preregistered null redirects the search

The project's FALCON study was hash-locked before any held-out file was opened. It used the released, labelled held-out *calibration* blocks, not FALCON's blinded evaluation split ([protocol](/Users/srijeetprasadbanerjee/Desktop/vision_neuro/trust/protocol.md)). Its design was a ridge decoder on 600 ms of causal history, with a label-free trust score defined as the median absolute log-rate shift across channels. Results were as follows ([results](/Users/srijeetprasadbanerjee/Desktop/vision_neuro/trust/results.md)):

- **The trust score failed on 14 human blocks over 7 held-out days (ρ = −0.015, permutation p = 0.48)**, despite ρ = −0.88 in held-in forward chaining.
- **A constant guess predicted R² better** than the rate-shift map (MAE 0.064 vs 0.077).
- **The failure has a diagnosis.** In forward chaining, adding calibration days both lowered the drift score (ρ = −0.96 with training-set size) and raised accuracy (ρ = 0.85). This inflated the development correlation, which fell to between −0.07 and −0.71 within a fixed training set. Day-to-day accuracy differences were real (the two blocks from the same day correlated at r = 0.80), but firing-rate statistics did not explain them.
- **Label-free re-normalisation was a robust positive.** It raised human R² from 0.033 to 0.176 (14/14 blocks, sign test p = 0.00012) and rescued the monkey decoder from −1.81 to 0.42 using re-normalisation alone.
- **Drifted-channel removal matched random removal** (+0.004 R², p = 0.057).

An informal GitHub project reports a label-free verifier on H1 being fooled by a single gain change, which points the same way ([neurorecursion](https://github.com/sandeepvijayarao09/neurorecursion), not peer reviewed).

These findings carry three implications for choosing a paper (inference). First, **input-side drift statistics alone are a weak basis for a "trust" method on human Utah data.** A new reliability paper should rest on output-side evidence: ensemble disagreement, calibrated posteriors, language-model agreement and task structure. It should treat input drift as a baseline expected to fail, not as the method. Second, **the confound is itself a reusable methodological contribution.** Pooled forward-chaining validation overstates label-free monitors, so any paper in this area should validate with the training set held fixed and evaluate on genuinely later days. Third, **re-normalisation is a strong, cheap baseline that any adaptation paper must beat**. The team found no 2024–26 paper that evaluates feature re-centring on FALCON H1, even though Jarosiewicz et al. used neural-statistic tracking in 2015 ([Sci Transl Med](https://doi.org/10.1126/scitranslmed.aac7328)).

One caution on comparability. The project's 0.176 was scored on the short (about 47 s) held-out calibration blocks, not the EvalAI evaluation split, so it **cannot be compared with leaderboard numbers** such as the static Wiener filter's 0.164. The MINDFUL contrast is also not a refutation: that study used different features, closed-loop performance and longer spans.

## Reviewers reward public benchmarks, many days and honest baselines

Accepted ML-venue neural-decoding papers from 2023–26 are almost all scale, architecture or benchmark papers: NDT2, POYO, NDT3, POSSM, SPINT, NEDS (ICML 2025, [PMLR](https://proceedings.mlr.press/v267/zhang25bw.html)), POYO+ and FALCON. Each evaluates on public benchmarks across many sessions. Reliability work in the sense of calibration, label-free accuracy estimation and safe adaptation is essentially absent from the accepted set. That absence is the opportunity, and also a signal that reviewers have no settled template for it (inference). Three precedents matter:

- **Small human cohorts are accepted.** Each Brain-to-Text benchmark comes from one participant, and FALCON has two human datasets. Reviewers appear to accept one or two humans when sessions are many and the data are public ([arXiv 2412.17227](https://arxiv.org/html/2412.17227v1); [FALCON](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8c2e6bb15be1894b8fb4e0f9bcad1739-Abstract.html)).
- **Limiting results are publishable.** NDT3 was accepted while stating a limit of scaling ([NDT3](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a00000e6a2208172700510bcd69d48e9-Abstract-Conference.html)).
- **Language-model pseudo-labels are an accepted framing.** CORP reached the NeurIPS 2023 main track with essentially this idea and one participant ([NeurIPS 2023 PDF](https://proceedings.neurips.cc/paper_files/paper/2023/file/83a14a36de4502bac5b580db36e81858-Paper-Conference.pdf)).

From these precedents, the inferred evaluation contract for a human iBCI reliability paper has five parts:

- **Data:** at least two human datasets (ideally three participants), with monkey FALCON M1/M2 for breadth.
- **Protocol:** chronological train-then-deploy splits on real later days, not random splits or simulated dropout alone.
- **Uncertainty:** confidence intervals over days, not over trials, plus failure rates and worst-day results, because adaptive decoders fail catastrophically (TCLA's negative-R² rates; RNN zero-shot reaches −0.60 R² on M1).
- **Baselines:** simple ones (max-softmax, entropy, temperature scaling, ensembles, deep-ensemble disagreement, recalibrating on the last session, re-normalisation) and the field's own (MINDFUL, CORP, NoMAD/CycleGAN, SPINT, NDT2).
- **Novelty:** a clear reason the method is neural-specific rather than "ATC or conformal, applied".

The predictable criticisms (inferred, not quoted) are four: "offline replay, not closed loop", "one participant", "gains within day-to-day noise", and "does it hold for a strong decoder?" A benchmark or protocol contribution fits the Datasets & Benchmarks track (FALCON is the precedent). The main track will want a method with either a guarantee under stated assumptions or a mechanistic neural insight. The general-ML ingredients are mature:

| Need | Methods |
|---|---|
| Label-free accuracy estimation | ATC ([arXiv 2201.04234](https://arxiv.org/abs/2201.04234)), which also argues the problem is impossible in general without assumptions; DoC; agreement-on-the-line ([arXiv 2206.13089](https://arxiv.org/abs/2206.13089)) |
| Conformal prediction under shift | Weighted conformal ([arXiv 1904.06019](https://arxiv.org/abs/1904.06019)); adaptive conformal inference ([arXiv 2106.00170](https://arxiv.org/abs/2106.00170)) |
| Sequence-level guarantees | Conformal language modelling ([arXiv 2306.10193](https://arxiv.org/abs/2306.10193)); conformal risk control ([arXiv 2208.02814](https://arxiv.org/abs/2208.02814)) |
| Evidence that test-time adaptation can harm | TTAB ([arXiv 2306.03536](https://arxiv.org/abs/2306.03536)) |

Those general-ML citations come from the team's prior knowledge and were not re-fetched this session. The compute hardware constrains the baseline set:

- **NDT3** requires an Ampere-or-newer GPU with FlashAttention 2 and bf16. Its README says older GPUs "may work" for training but the pretrained models are not compatible ([NDT3 GitHub](https://github.com/joel99/ndt3)). Kaggle's T4 and P100 are pre-Ampere, so NDT3 checkpoints are effectively unavailable (inference from the README).
- **NDT2** trained in up to 3 h per run on one RTX 2080 ([FALCON A.4.3](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)). It is the realistic "foundation model" baseline on Kaggle. Answer the inevitable NDT3 question by stating the hardware limit openly.

## Three paper directions, ranked

### 1. Shift-aware selective prediction and conformal abstention for brain-to-text

**Closest prior work.** Four strands come closest:

- Huang et al. (UCSD) established word- and frame-level overconfidence of CTC decoders on T12 and T15, a cross-entropy alternative, and oracle error-detection gains. It is offline, with no conformal sets, no abstention policy, and per-day results not reported in the part read ([bioRxiv 2026](https://www.biorxiv.org/content/10.64898/2026.04.02.715749v1.full)).
- Hou et al. decode error signals from neural activity, a separate evidence source; whether their data are public was not checked ([PMC12259010](https://pmc.ncbi.nlm.nih.gov/articles/PMC12259010/)).
- EEG conformal gating under session shift ([J Neural Eng 2026](https://iopscience.iop.org/article/10.1088/1741-2552/aead26)).
- ALIGN, semi-supervised cross-session adaptation for intracortical speech. A search summary reports its language-model pseudo-labels become systematically wrong at high error rates ([arXiv 2603.18299](https://arxiv.org/abs/2603.18299)).

**Why it is still open.** The team found no study reporting sentence- or word-level risk-coverage curves, or empirical conformal coverage, on intracortical speech or handwriting across real held-out days. Sessions are not exchangeable, so naive split conformal should under-cover on later days. That gives a falsifiable, neural-specific hypothesis rather than an application exercise (inference). Recording days come with a natural hierarchy (day-specific and month-specific input layers, per [BrainWhisperer](https://arxiv.org/html/2603.13321)). The language model also provides free, noisy feedback that adaptive conformal inference can consume. Both are angles generic ML does not have.

**What would convince reviewers (inference).** The core experiment is chronological deployment on T15 (45 days), T12 (19 days) and T5 handwriting (H2/Willett 2021). It should show four things:

1. Naive split conformal and temperature-scaled confidence lose nominal coverage as days pass since calibration.
2. A shift-aware method holds per-day coverage within a few points of nominal, driven for example by language-model-feedback adaptive conformal inference with day-hierarchical calibration.
3. At a fixed coverage (say 80% of sentences accepted), the accepted set's WER falls substantially against max-probability, entropy, ensemble disagreement and the Huang cross-entropy and product-of-experts baselines, with day-level confidence intervals.
4. A preregistered test of whether input-drift statistics (MINDFUL-style KL, median rate shift) add anything. The project's null predicts they will not, and confirming that across three participants turns a weakness into a finding.

A strong paper would also show the guarantee degrading gracefully under the electrode-dropout stress tests Huang et al. used.

**Data and compute plan.** All three datasets are CC0, with labelled train and validation splits per day. Hidden test labels are irrelevant because the work uses chronological splits of labelled data. On the laptop, run data preparation, the conformal and selective layers (cheap post-hoc computation on stored logits) and all analysis. On Kaggle, train GRU phoneme and character decoders on early days and deploy them on later days, store the logits, and train 3–5 seeds for ensemble baselines. The released T15 pretrained RNN gives an immediate in-distribution arm with no training. The BEST paper reports first-stage convergence in about 2 h for T15 on an RTX 4090 ([arXiv 2610.23175](https://arxiv.org/html/2610.23175)). A T4 is plausibly several times slower, so budget roughly 10 GPU-hours per T15 model and expect 2–3 models a week (inference; measure on the first run). Skip the 3-gram and 5-gram language models: use the small language model bundled in the repo, a pruned n-gram, or a ≤1.5B-parameter rescorer in fp16. Phoneme-level conformal sets need no language model at all. T12 code is the older TensorFlow speechBCI repository ([GitHub](https://github.com/fwillett/speechBCI)), so porting to the PyTorch T15 pipeline ([GitHub](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text)) costs engineering time.

**Risks.**

- **Competitors.** The UCSD group (Mishne, Gilja; also behind ALIGN) is the most direct competitor and could publish a conformal follow-up first. Stanford and UC Davis (Willett, Stavisky, Card, Brandman) own the data and the neural error-signal line.
- **Weaker language model.** Absolute WER will be worse than the state of the art without the 5-gram and OPT pipeline, which invites "does it hold with the full pipeline?" Mitigate by reporting relative gains and using the released baseline.
- **Offline only.** The utility of abstention without a user study must be argued through risk-coverage trade-offs, for example estimated correct words per minute after retries.

### 2. A preregistered, multi-participant test of label-free degradation monitors

**Closest prior work.** MINDFUL (two participants, r = 0.93 and 0.72, closed loop) ([Pun et al. 2024](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11494208/)). The EEG auditory-attention accuracy estimator ([IEEE TBME 2025](https://doi.org/10.1109/tbme.2025.3542253)). Wilson et al.'s compounding-error result ([Nat BME](https://doi.org/10.1038/s41551-025-01536-z)). And the project's own failed preregistered trust score.

**Why it is still open.** The team found no peer-reviewed ATC-, DoC- or agreement-style accuracy estimator for intracortical decoders. MINDFUL measures input drift, was validated on 2-D cursor control in two people, and has not been tested at scale. The September 2026 BrainGate release puts **729 closed-loop decoding sessions from 9 participants** on Dryad under CC0 ([Dryad x0k6djj1h](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.x0k6djj1h)). That makes the first multi-participant answer possible to "can a decoder tell, without labels, when it needs recalibration?"

**What would convince reviewers (inference).** A frozen, hash-locked protocol, which the project already has the machinery for. Fixed-training-set validation, avoiding the forward-chaining confound. Per-participant and pooled rank correlations, and a decision metric (AUROC for "needs recalibration" days), with confidence intervals across participants. Comparisons of MINDFUL KL, rate shift, ATC/DoC adapted to regression, ensemble disagreement and days elapsed, replicated on FALCON H1/H2, MINDFUL and T15. Either outcome is a contribution if the cohort is large. A clean "monitors work for some participants and arrays and not others, and here is the predictor (for example array yield)" would also carry genuine neuroscience value, by linking array degradation to decoder failure.

**Data and compute plan.** Mostly CPU on the laptop with linear and Kalman decoders. Download one participant archive at a time (T3 0.62 GB up to T8 14.18 GB). T11's 21.24 GB needs an external disk or a private Kaggle dataset, which CC0 permits. Use Kaggle only for a small GRU replication arm, well within 30 GPU-hours a week.

**Risks.**

- **Unverified data format.** The 20-year data's labels, format and per-participant spans are unverified. Closed-loop sessions confound decoder quality with user adaptation and task difficulty, and the performance labels must be defined with care.
- **Competitors.** The dataset authors (Hahn, Stein, Donoghue, Simeral, Hochberg, Willett) and the MINDFUL group (Pun) are natural competitors and likely have a companion paper.
- **Venue.** A largely negative result fits the Datasets & Benchmarks track or a workshop better than the main track.

### 3. Harm-aware label-free adaptation with a frozen-decoder fallback

**Closest prior work.** CORP, whose authors flag failure under large nonstationarity ([NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/83a14a36de4502bac5b580db36e81858-Paper-Conference.pdf)). HMM target inference ([Wilson et al.](https://doi.org/10.1038/s41551-025-01536-z)). ALIGN, SPINT, NoMAD ([PubMed 40389429](https://pubmed.ncbi.nlm.nih.gov/40389429/)) and TCLA. Test-time-adaptation failure studies (TTAB). And a runtime safety monitor that gates commands rather than rolling back adaptation ([arXiv 2511.20570](https://arxiv.org/pdf/2511.20570)).

**Why it is still open.** The team found no iBCI paper that compares an adapted decoder against a frozen fallback with a "never worse than frozen with probability 1−δ" criterion, or that reports worst-day regret.

**What would convince reviewers (inference).** First, on FALCON's blinded EvalAI split in the few-shot unsupervised class, plus chronological T15 phoneme decoding, the gated decoder is never significantly worse than frozen on any held-out session while recovering most of the adaptation gain. Second, synthetic gain and dropout stress tests in which CORP-style, Tent-style and ALIGN-style adaptation collapse while the gate holds. Re-normalisation must be the baseline: the project's 14/14-block result shows it is hard to beat.

**Data and compute plan.** FALCON H1/H2/M1/M2 are small. EvalAI needs Docker submissions, which run on the Mac. Train GRU and NDT2 decoders on Kaggle within budget.

**Risks.**

- **The gate depends on a label-free performance signal, and the project's own preregistered result shows the obvious input-side signal fails on human H1.** The gate would have to rest on agreement or language-model consistency, or default to "always re-normalise", which shrinks the contribution.
- **A crowded leaderboard.** Undocumented label-free entries already sit at 0.71–0.74 on H1, so absolute numbers will probably lose.
- **Strong competitors.** SNEL/Pandarinath (FALCON, NoMAD), Stanford (HMM), Shlizerman (SPINT), Mishne (ALIGN) and anonymous November 2026 test-time-adaptation submitters.
- **Claims reviewers will probe.** "Certified" needs assumptions reviewers will test, and offline replay cannot capture closed-loop co-adaptation.

## Conclusion

The field's centre of gravity has shifted without its benchmarks following. Human brain-to-text error is near 1.5–2% for the best-studied participant, and FALCON's top human entries now exceed the paper's oracles. Yet no public benchmark scores whether a decoder knows when it is wrong on a new day. That makes reliability the one place where a student with laptop-scale compute can still produce something the large labs have not: provided it is evaluated on real later days, across at least three participants, with the confounded-validation trap the project has already found designed out from the start.

The project's null result is an asset, not a dead end. It is direct, preregistered evidence that input-drift monitors mislead on human Utah data. It justifies building Direction 1 on output-side and language-model evidence, and it supplies the methodological core of Direction 2. The realistic plan is Direction 1 as the main-track attempt (inference: a NeurIPS 2027 submission is plausible on this compute, with a NeurIPS workshop as the fallback). Direction 2's monitor study can run in parallel on the CPU as a Datasets & Benchmarks or workshop paper. The FALCON H1 licence wording should be corrected before anything is released, and the 0.000-WER and above-oracle leaderboard entries should be excluded from every comparison table.
