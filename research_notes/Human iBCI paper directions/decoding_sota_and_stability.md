# iBCI motor decoding SOTA (2024-2026) and robustness to day-to-day drift, with emphasis on human Utah-array data

Research date: 2026-11-28. "Verified" means I read the page, PDF text, API JSON or abstract myself in this session. Facts that came only from search-engine snippets are marked **[snippet only]**. Everything under "Inferences" is my own reasoning, not a sourced claim.

Pages I could not access: the bioRxiv full text of NDT3 (HTTP 429 rate limit, twice); the bioRxiv FALCON PDF (429; I read the NeurIPS proceedings PDF instead); nature.com for the HMM Nat BME paper (redirected to a login, so I used the Europe PMC abstract); the eLife HTML for Ma et al. (page failed to load, so I used the Europe PMC abstract); the EvalAI leaderboard web page (JS-rendered, so I read the public EvalAI REST API instead). I did not open the full texts of the NoMAD, HMM, MINDFUL, Degenhart, Jarosiewicz or SPINT papers, only their abstracts or READMEs.

## 1. FALCON benchmark: best held-in and held-out R² (H1, M1, M2) and WER (H2) per method, and data-use class

### Takeaway
On the paper's own baselines (NeurIPS 2024 D&B), every method loses a lot of performance going from held-in to held-out sessions. NDT2 Multi (few-shot supervised, FSS) was the best non-oracle movement decoder: H1 held-out R² 0.52 vs 0.63 for the oracle. NoMAD and CycleGAN (few-shot unsupervised, FSU) did barely better than a static Wiener filter, and on human H1 they did worse. By November 2026 the live EvalAI leaderboard has many new entries, mostly without papers. They push H1 held-out R² to about 0.71-0.75 (several labelled "label-free", FSU or TTA), M1 to 0.74 and M2 to 0.60. These top entries now beat the paper's NDT2 Multi *oracle* baseline on H1 and M2.

### Cited Findings
**Benchmark design (paper)**
- FALCON has 5 datasets: M1 (monkey reach-to-grasp, Floating Microelectrode Arrays, 64/96 channels, 16 EMG outputs); M2 (monkey finger movements, Utah array, 96 channels, 2-D finger outputs); H1 (human, Utah arrays, 172 channels, 7-D robotic-arm velocity, open loop); H2 (human handwriting, BrainGate2, Utah arrays in the hand knob, 192 channels); B1 (zebra finch, Neuropixels 1.0) — [FALCON paper, NeurIPS 2024 D&B](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)
- Split sizes:
  - H1: 6 held-in sessions over 20 days (5-9 min calibration each) and 7 held-out sessions over 15 days (1.5-1.8 min calibration).
  - H2: 21 held-in sessions over 287 days (7-45 min) and 5 held-out sessions over 176 days (1-2 min).
  - M1-A: 4 held-in sessions over 5 days (53-61 min) and 3 held-out sessions over 21 days (1.1-2.2 min).
  - M2: 4 held-in sessions over 10 days and 4 held-out sessions over 26 days (0.8-1.7 min).
  - Source: [FALCON paper, Appendix](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)
- Inputs are multi-unit threshold crossings. EvalAI requires causal, open-loop, timestep-by-timestep predictions on streaming data. H2 is scored per sentence and B1 per motif — [FALCON paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)
- The four data-use classes are defined as follows. Zero-shot (ZS) uses no held-out-session data. Few-shot supervised (FSS) uses the held-out calibration splits with labels. Few-shot unsupervised (FSU) uses only the neural data from those splits. Test-time adaptive (TTA) does behavior-free updates during evaluation. Oracle (OR) is trained on the redacted held-out data and approximately upper-bounds performance — [FALCON paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)
- The authors flag a limitation: evaluation "may be susceptible to promoting models that exploit trial structure implicit in the datasets" — [FALCON paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)

**Paper Table 1 (held-out R² / held-in R²)**
- Results by method (M1-A | M2 | H1). Source for all rows: [FALCON paper, Table 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)
  - WF OR: 0.53/0.54 | 0.26/0.27 | 0.21/0.24
  - RNN OR: 0.75/0.75 | 0.56/0.59 | 0.44/0.51
  - NDT2 Multi OR: 0.78/0.77 | 0.58/0.62 | 0.63/0.68
  - WF ZS: 0.34/0.46 | 0.06/0.15 | 0.16/0.20
  - RNN ZS: -0.60/0.52 | -0.07/0.20 | 0.09/0.31
  - CycleGAN+WF FSU: 0.43/0.61 | 0.22/0.32 | 0.12/0.15
  - NoMAD+WF FSU: 0.49/0.64 | 0.20/0.35 | 0.13/0.21
  - NDT2 Multi FSS: 0.59/0.77 | 0.43/0.63 | 0.52/0.62
- Appendix Table 2 adds NDT2 single-session results:
  - NDT2 ZS: 0.11/0.55 (M1) | -0.03/0.28 (M2) | 0.10/0.32 (H1)
  - NDT2 OR: 0.71/0.72 | 0.44/0.53 | 0.38/0.44
  - Source: [FALCON paper, Table 2](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)
- H2 WER (held-out / held-in). Source: [FALCON paper, Table 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)
  - RNN Multi OR: 0.15/0.11
  - RNN Multi + LM OR: 0.03/0.02
  - RNN Multi ZS: 0.53/0.11
  - RNN Multi + LM ZS: 0.37/0.02
  - CORP TTA: 0.11/0.02

**Drift magnitude (paper)**
- Static (zero-shot) decoders lose performance on held-out sessions — [FALCON paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)
  - WF drops up to 0.28 R² (M1), 0.27 (M2) and 0.14 (H1).
  - RNN drops up to 1.94 (M1), 0.82 (M2) and 0.78 (H1).
  - H2 WER rises by up to 0.40.
- On M1-A, the largest held-in to held-out drop was 0.30 R² for NDT2, 0.21 for NoMAD and 0.24 for CycleGAN. Static WF dropped by up to 0.28, so the authors say the baselines show "at most a marginal improvement" — [FALCON paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)
- CORP's held-out H2 WER is "nearly 4x higher" than the oracle's (0.11 vs 0.03) — [FALCON paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)
- Calibration splits alone are too small to train a good decoder. A WF trained on the held-out calibration split scores 0.24 (M1), 0.14 (M2) and 0.11 (H1). Trained on the held-out oracle split, it scores 0.53, 0.26 and 0.21 — [FALCON paper, Table 3](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)
- NDT2 Multi FSS was trained on all calibration splits at once, including those of *later* held-out sessions. The authors call this "an implausible design for real-world use" — [FALCON paper, A.4.3](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)

**Live EvalAI leaderboard (Test Phase, public API read 2026-11-28)**
- EvalAI challenge 2319 has a Test Phase with splits H1, H2, **H3** (metrics WER/PER, which suggests a speech dataset; 0 public entries), M1, M2 and B1. Each split reports Held Out/Held In mean and std plus "Normalized Latency" (time to produce predictions divided by the duration of the data) — [EvalAI phase-split API](https://eval.ai/api/challenges/2319/challenge_phase_split)
- The submission form has self-reported flags IsHeldOutZeroShot, IsTestTimeAdaptive and IsPretrained ("uses data outside FALCON"). Most entries leave them blank — [EvalAI challenge-phase API](https://eval.ai/api/challenges/challenge/2319/challenge_phase)
- **H1** (human Utah, 7-DoF), held-out R² / held-in R², 23 public entries — [EvalAI H1 leaderboard API](https://eval.ai/api/jobs/challenge_phase_split/5747/leaderboard/?page_size=100)
  - "MLP ensemble" (Eric Gao, UCSD): 0.750/0.796. Flags TTA=True, ZS=False, Pretrained=False. Submitted 2026-11-12.
  - "PAR label-free": 0.735/0.809. Submitted 2026-10-28.
  - "H1 FSS" (NoahZhang): 0.718/0.777.
  - "Credasis FSU-24": 0.712/0.770. Normalized latency 1.59.
  - "label-free" (Primarch): 0.710/0.785.
  - NDT2 Multi Oracle: 0.629/0.676.
  - TaskFuse FSS (zju): 0.605/0.671.
  - OMEN FSS: 0.598/0.678.
  - S5_SSM (FSU): 0.594/0.731.
  - "ndt3 (scratch, seed 1 FSS)": 0.574/0.701.
  - ABACUS (label-free): 0.572/0.681.
  - "NDT3 base_45m_1kh fine-tune": 0.556/0.660.
  - NDT2 FSS: 0.521/0.624.
  - RNN Oracle: 0.444/0.506.
  - APST (pretrained): 0.441/0.603.
  - PRISM (FSU): 0.424/0.623.
  - SPINT Gradient-Free FSU: 0.289/0.468.
  - WF Oracle: 0.210/0.240.
  - WF Static: 0.164/0.195.
  - NoMAD: 0.126/0.211.
  - CycleGAN: 0.124/0.154.
  - RNN ZS: 0.089/0.313.
- **M1**, held-out/held-in, 22 public entries — [EvalAI M1 leaderboard API](https://eval.ai/api/jobs/challenge_phase_split/5750/leaderboard/?page_size=100)
  - NDT2 Multi Oracle: 0.776/0.773.
  - RNN Oracle: 0.753/0.754.
  - "M1FSS" (NoahZhang): 0.742/0.792.
  - PAR FSS (task-cue pseudo-labels): 0.699/0.806.
  - SPINT FSU: 0.664/0.769.
  - "FSU" (Milad): 0.657/0.776.
  - APST: 0.654/0.774.
  - Credasis FSU: 0.643/0.740.
  - TaskFuse FSS: 0.620/0.792.
  - OMEN FSS: 0.609/0.717.
  - NDT2 FSS: 0.585/0.768.
  - "ndt3 (350m 200h, seed 1 FSS)": 0.584/0.764.
  - PRISM FSU: 0.574/0.713.
  - WF Oracle: 0.529/0.538.
  - NoMAD: 0.493/0.641.
  - CycleGAN: 0.427/0.609.
  - WF Static: 0.343/0.461.
  - RNN ZS: -0.596/0.520.
- **M2**, held-out/held-in, 22 public entries — [EvalAI M2 leaderboard API](https://eval.ai/api/jobs/challenge_phase_split/5751/leaderboard/?page_size=100)
  - "TCN+GRU ensemble" (Eric Gao, TTA=True): 0.600/0.683.
  - "M2 FSS" (NoahZhang): 0.596/0.687.
  - NDT2 Multi Oracle: 0.585/0.622.
  - RNN Oracle: 0.560/0.587.
  - NeuroLens FSS: 0.531/0.665.
  - PAR FSS: 0.525/0.673.
  - TaskFuse FSS: 0.504/0.645.
  - ndt3 scratch FSS: 0.478/0.618.
  - NeuroLens GF-FSU: 0.442/0.612.
  - APST: 0.423/0.636.
  - SPINT FSU: 0.255/0.588.
  - CycleGAN: 0.222/0.315.
  - NoMAD: 0.200/0.354.
  - NeuroLens ZS: 0.161/0.444.
  - WF Static: 0.060/0.149.
  - RNN ZS: -0.067/0.205.
- **H2** (human handwriting), held-out WER / held-in WER, 8 public entries — [EvalAI H2 leaderboard API](https://eval.ai/api/jobs/challenge_phase_split/5748/leaderboard/?page_size=100)
  - "CTC decoder" (Eric Gao, TTA=True, Pretrained=True): 0.000/0.028. Held-out std 0.0, CER 0.0.
  - RNN Multi + LM (OR): 0.034.
  - TeamCyber: 0.074/0.014.
  - CORP: 0.092.
  - RNN Multi (OR): 0.230.
  - wujia7: 0.247/0.061.
  - RNN Multi + LM (ZS): 0.386/0.019.
  - RNN Multi (ZS): 0.787/0.175.
- **B1**, 3 entries. "Template matching" scores held-out MSE 0.0003, vs 0.0008 for the Ensongdec multi-model oracle — [EvalAI B1 leaderboard API](https://eval.ai/api/jobs/challenge_phase_split/5752/leaderboard/?page_size=100)
- SPINT (Le et al., NeurIPS 2025) describes itself as gradient-free few-shot adaptation from unlabeled calibration trials, invariant to unit count and ordering. It claims SOTA cross-session decoding on FALCON M1, M2 and H1 — [SPINT GitHub](https://github.com/shlizee/SPINT). Its leaderboard numbers are listed above.

### Inferences
- **Small leaderboard numbers can differ from the paper.** For example, RNN ZS on H1 is 0.089 on the leaderboard and 0.09 in Table 1, while NoMAD on H1 is 0.126 vs 0.13. These match to within rounding. Table 2 lists RNN ZS on M2 as 0.13, but Table 1 lists -0.07, so the paper is internally inconsistent there.
- **The top H1 entries (0.71-0.75 held-out) are undocumented.** They have no publication URL in the API, and most leave the class flags blank, so their data-use class cannot be verified. Two call themselves "label-free" (FSU or TTA). If they are genuinely FSU, the gap between unsupervised and supervised alignment on human H1 has largely closed since 2024. There, NoMAD and CycleGAN scored about 0.12.
- **NoMAD and CycleGAN underperform badly on human H1.** They score below even the static WF (0.13 and 0.12 vs 0.16). This is the strongest benchmark evidence that 2022-2023-era unsupervised manifold alignment transfers poorly to a 7-D human Utah-array task.
- **The H2 entry with 0.000 held-out WER and 0 std looks implausible.** It is flagged Pretrained=True. The H2 sessions come from the public Willett handwriting data, so pretraining on public data that overlaps the evaluation sentences may cause leakage. Treat it as unverified.
- **Raw R² ranking ignores latency.** Several entries have Normalized Latency above 1 (Credasis 1.59; NDT2 Multi Oracle 2.29 on H1), i.e. slower than real time on the evaluation hardware.

### Gaps
- I found no papers or descriptions for PAR, Credasis, Primarch, NoahZhang, OMEN, ABACUS, PRISM, APST, Eric Gao's entries or TeamCyber. The API returns no publication or project URL for them.
- I could not confirm what the H3 split contains. It is probably human speech (WER/PER metrics), but I found no announcement.
- Non-public or private leaderboard entries, if any, are not visible.
- I did not verify whether SPINT's paper-reported numbers match its leaderboard entries.

## 2. NDT2, NDT3, POYO / POYO+ / POSSM: pretraining scale, human data, transfer, checkpoints, compute

### Takeaway
NDT3 is the only one of these with large-scale *human* intracortical motor pretraining. It was pretrained on about 2,000 h from more than 30 monkeys and humans (6 humans per a poster snippet), with public code and 45M and 350M HuggingFace checkpoints. On FALCON, though, its public fine-tuned entries (0.556-0.584 held-out R²) do not beat NDT2 Multi FSS by much. The authors themselves say scaling will not solve sensor variability. POYO+ is calcium imaging (Allen Brain Observatory) and is not relevant to human Utah arrays. POSSM (NeurIPS 2025) is the POYO-family model that does test human handwriting and speech.

### Cited Findings
- **NDT3 pretraining.** NDT3 ("A Generalist Intracortical Motor Decoder", Ye et al.) is an autoregressive Transformer pretrained on "2000 hours of neural population spiking activity paired with diverse motor covariates from over 30 monkeys and humans". It "benefit[s] decoding on 8 downstream decoding tasks" and generalizes to various distribution shifts. The authors also say "scaling autoregressive Transformers seems unlikely to resolve limitations stemming from sensor variability and output stereotypy" — [bioRxiv abstract via Europe PMC](https://www.biorxiv.org/content/10.1101/2025.02.02.634313); [NeurIPS 2025 proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a00000e6a2208172700510bcd69d48e9-Abstract-Conference.html)
- **NDT3 scale and data threshold.** **[snippet only]** NDT3 is a 350M-parameter model (about GPT-2 size) trained on data from 30+ monkeys and 6 humans, with about 20K GPU-hours of pretraining compute. Fine-tuned NDT3 beats task-specific from-scratch models when task data is under about 1.5 h and only matches them beyond that — [NDT3 Cosyne poster](https://joel99.github.io/NDT3_Cosyne_Poster.pdf); [NeurIPS 2025 slides](https://neurips.cc/media/neurips-2025/Slides/115457.pdf)
- **NDT3 code and checkpoints.** The code is MIT-licensed at joel99/ndt3. HuggingFace checkpoints are `v5/base_45m_200h` and `v5/big_350m_2kh`. Training requires Ampere-or-newer NVIDIA GPUs (FlashAttn 2, bf16); older GPUs "may work" with flash-attn 1.0.9 but the pretrained models are not compatible. There is an example fine-tuning notebook, and evaluation datasets install via `install_ndt3_eval_datasets.sh`. The README says nothing about releasing the human pretraining data — [NDT3 GitHub](https://github.com/joel99/ndt3)
- **NDT3 on FALCON.** The NDT3 team's public entries are "ndt3 (scratch, seed 1 FSS)" on H1 (0.574 held-out / 0.701 held-in) and "ndt3 (350m 200h, seed 1 FSS)" on M1 (0.584/0.764). A third-party entry, "NDT3 base_45m_1kh fine-tune (LR 1e-5)", scores 0.556/0.660 on H1 — [EvalAI H1 API](https://eval.ai/api/jobs/challenge_phase_split/5747/leaderboard/?page_size=100); [EvalAI M1 API](https://eval.ai/api/jobs/challenge_phase_split/5750/leaderboard/?page_size=100)
- **NDT2 in FALCON.** NDT2 tokenizes each timestep into fixed-length channel patches and uses cross-attention for behavior readout, with neural reconstruction as a secondary objective. Each training run took up to 3 h on one NVIDIA 2080 GPU (6 runs per sweep). Code and checkpoints are at joel99/context_general_bci — [FALCON paper, A.4.3](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)
- **POYO+.** POYO+ (Azabou et al., ICLR 2025, "Multi-session, multi-task neural decoding from distinct cell-types and brain regions") is a multi-task decoder trained on the Allen Brain Observatory (calcium imaging) dataset. Its code is in torch_brain — [POYO+ project page](https://poyo-plus.github.io); [torch_brain POYOPlus docs](https://torch-brain.readthedocs.io/en/stable/generated/api/autosummary/torch_brain.models.POYOPlus.html)
- **Original POYO.** The original POYO paper is NeurIPS 2023 — [arXiv 2310.16046](https://arxiv.org/pdf/2310.16046.pdf). I did not open it in this session.
- **POSSM.** POSSM (Ryoo, Krishna, Mao, Azabou, Dyer, Perich, Lajoie; NeurIPS 2025) tokenizes individual spikes with cross-attention into a recurrent state-space-model backbone. It is evaluated on monkey motor cortex and on **human handwriting and speech**. It reports accuracy comparable to Transformers at a fraction of the inference cost, up to 9x faster on GPU. Monkey pretraining improved human handwriting decoding (cross-species transfer) — [arXiv 2506.05320](https://arxiv.org/abs/2506.05320)

### Inferences
- **No single model dominates FALCON yet.** None of the "foundation model" entries (NDT3, APST flagged pretrained) is at the top of FALCON H1. The top entries appear to be small ensembles or pseudo-label methods. This is consistent with NDT3's own caveat about sensor variability.
- **Fine-tuning cost.** Inferred, not verified: fine-tuning the 45M checkpoint should be feasible on a single Ampere GPU. The 350M model needs much more memory.

### Gaps
- I could not read the NDT3 full text (bioRxiv 429). So I do not have the exact human datasets (Pitt RP/CRS participants, BrainGate?), the per-shift transfer numbers, the cross-subject results or the fine-tuning compute.
- I did not get POSSM's quantitative numbers on human handwriting and speech, or whether it has a code or checkpoint link.
- I did not verify the "6 humans", "20K GPU-hours" or "1.5 h" figures beyond search snippets.

## 3. Stability and recalibration methods: gains and failure modes (compounding errors, harm)

### Takeaway
The methods split into two families, and the most important recent finding is about the gap between them. **Distribution and manifold alignment** (Degenhart 2020 stabilizer, ADAN/CycleGAN, NoMAD) is label-free and works well in monkeys over weeks to months. **Task- or intent-inferred pseudo-labeling** covers Jarosiewicz 2015 retrospective target inference, CORP 2023 with LM pseudo-labels, and the HMM in Nat BME 2025. In the 2025 HMM paper, over a 5-year human T5 dataset, data-distribution-matching approaches "appear to accumulate compounding errors over time" while target-inference recalibration does not. On FALCON human H1, NoMAD and CycleGAN were worse than a static decoder.

### Cited Findings
- **Degenhart et al. 2020 (Nat BME).** Aligns low-dimensional neural manifolds to stabilize the BCI without knowing user intent. It was tested in NHP online cursor control with "severe and abrupt recording instabilities". It "can outperform supervised recalibration" and works even when neural activity carries little information about cursor direction — [Degenhart 2020 abstract](https://doi.org/10.1038/s41551-020-0542-9)
- **Ma et al. 2023 (eLife).** ADAN aligns latent distributions within low-dimensional manifolds, and Cycle-GAN aligns full-dimensional recordings. Both were compared with Procrustes alignment of Factor Analysis axes. "All three methods are unsupervised and require little data". Cycle-GAN "had the best performance and was easier to train and more robust than ADAN". Data came from multiple monkeys and behaviors — [Ma et al. eLife 2023](https://elifesciences.org/articles/84296)
- **NoMAD (Karpowicz et al., Nat Commun 2025, 16:4662, published 2025-05-19).** Builds on LFADS-style RNN dynamics models and uses unsupervised distribution alignment to map nonstationary data onto a consistent set of dynamics. It reports "unparalleled stability over weeks- to months-long timescales without any supervised recalibration" in monkey motor cortex — [PubMed 40389429](https://pubmed.ncbi.nlm.nih.gov/40389429/)
- **NoMAD durations [snippet only].** About 3 months of stability, and it beat earlier alignment on a 5-week center-out dataset — [PMC PDF](https://rcastoragev2.blob.core.windows.net/8fd4f7aaa86c67aa300820184af7ecb7/41467_2025_Article_59652.PMC12089531.pdf). The data are on Dryad — [Dryad](https://datadryad.org/dataset/doi:10.5061/dryad.q83bk3jtp)
- **NoMAD and CycleGAN on FALCON.** As baselines (FSU + WF), held-out R² was 0.49/0.43 (M1), 0.20/0.22 (M2) and 0.13/0.12 (H1, human), versus static WF 0.34, 0.06 and 0.16 — [FALCON paper, Table 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)
- **FALCON on the manifold assumption.** The authors note that unsupervised methods "typically assume that the neural activity has an underlying manifold which maintains a stable relationship to behavior". Changes in strategy or posture "may lead to a change in the manifold-to-behavior mapping and violate this assumption" — [FALCON paper, §2.2](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)
- **HMM unsupervised recalibration (Wilson et al., Nat BME, online 2025-12-08).** The authors include Stein, Kamdar, Avansino, Pun, Hochberg, Simeral, Shenoy, Druckmann, Henderson and Willett. An HMM infers which targets the user is moving toward, and the decoder is retrained on those inferred targets. Reported results — [HMM Nat BME abstract (via Europe PMC)](https://doi.org/10.1038/s41551-025-01536-z):
  - It "outperforms distribution alignment methods in large-scale, closed-loop simulations over two months, as well as in a closed loop with a human iBCI user over one month".
  - On a 5-year offline dataset, "target inference recalibration methods appear capable of long-term unsupervised recalibration, whereas recently proposed data-distribution-matching approaches appear to accumulate compounding errors over time".
  - It also works offline on freeform home-computer use.
- **HMM preprint and data.** The 2023 preprint is "Long-term unsupervised recalibration of cursor BCIs" — [bioRxiv 2023.02.03.527022](https://www.biorxiv.org/content/10.1101/2023.02.03.527022.full.pdf). **[snippet only]** It says unsupervised procedures need iterative "chained" application across sessions. Public T5 closed-loop cursor data are on Dryad — [Dryad](https://datadryad.org/dataset/doi:10.5061/dryad.1jwstqk6g)
- **CORP / plug-and-play stability (Fan et al., arXiv 2311.03611, Nov 2023).** CORP is Continual Online Recalibration with Pseudo-labels: LLMs correct the iBCI outputs, and the corrected outputs serve as pseudo-labels to update the decoder online. It was run over 403 days with one participant and reached a stable 93.84% accuracy in online handwriting. The authors call it the longest human iBCI stability demonstration. No code link appears on the abstract page — [arXiv 2311.03611](https://arxiv.org/abs/2311.03611). On FALCON H2, CORP (TTA) scores held-out WER 0.11 vs 0.03 for the oracle — [FALCON paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)
- **MINDFUL (Pun et al., Commun Biol, 2024-10-21).** A KL-divergence measure of how far current neural distributions have moved from the reference distribution at decoder training time. It needs no labels. Data came from two BrainGate2 participants using fixed decoders over 142 and 28 days. The score correlates with changes in closed-loop cursor performance, Pearson r = 0.93 and 0.72 — [MINDFUL, PMC11494208](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11494208/). Data are on Dryad — [Dryad](https://datadryad.org/dataset/doi:10.5061/dryad.n2z34tn5s)
- **Jarosiewicz et al. 2015 (Sci Transl Med).** Self-calibrating iBCI for point-and-click typing by people with tetraplegia, using three components — [Jarosiewicz 2015 abstract](https://doi.org/10.1126/scitranslmed.aac7328):
  1. Tracking neural statistics during self-timed pauses (feature mean tracking / re-centering).
  2. Velocity bias correction.
  3. Periodic recalibration using retrospectively inferred intentions from self-selected targets.
  - This enabled hours to days of use "without degradation in neural control".
- **TCLA (Zhao, Peng, Mayo, Ju, Liu; arXiv 2609.27441, Sep 2026).** Task-conditioned latent alignment: a fixed source latent space, with target-session distributions aligned per task condition. Results are on 7 NHP datasets — [arXiv 2609.27441](https://arxiv.org/abs/2609.27441):
  - Long-term cross-session R² 0.476 ± 0.014, with a 6.8% rate of negative-R² failures.
  - Within-subject (1,356 session pairs) R² 0.371.
  - Cross-subject (2,134 pairs) R² 0.218, with a 12.9% failure rate.
  - Code: github.com/FAMD-CASIA/TCLA.

### Inferences
- **The positioning point for a new paper.** Label-free distribution matching can silently diverge, because errors compound when alignment is chained day to day. Target or LM pseudo-labels give a self-correcting signal but need task structure (cursor targets, language priors). The live leaderboard's "PAR FSS (task-cue pseudo-labels)" and "label-free" entries suggest the field is converging on pseudo-label methods for FALCON as well.
- **Harm and failure modes.** TCLA explicitly reports a *negative-R² failure rate* (6.8-12.9%), i.e. alignment that makes decoding worse than predicting the mean. FALCON's RNN ZS gives negative held-out R² (-0.60 on M1). Together these show that adaptive and nonlinear decoders can fail catastrophically rather than gracefully. That supports reporting failure rates and worst-case results, not just means.

### Gaps
- I have no quantitative numbers from the HMM full text (closed-loop bits/s, success rates, the size of the compounding-error effect) because nature.com was paywalled.
- I could not confirm whether NoMAD or HMM code is public. I did not open their GitHub or Code Availability sections.
- I found no 2024-2026 paper that directly evaluates feature mean re-centering on FALCON H1.

## 4. Test-time adaptation for neural decoders (2024-2026) and predicting decoder performance without labels

### Takeaway
Explicit TTA for intracortical decoders is new (2025-2026) and mostly NHP or speech work. Examples are Membrane Potential Alignment for spiking networks (arXiv 2606.14866) and a time-masked Transformer with lightweight TTA for speech. FALCON has a formal TTA class, and the current top H1, M2 and H2 entries are self-flagged TTA but have no papers. For label-free performance prediction, MINDFUL (2024) is the main human evidence: neural-only KL divergence correlates with closed-loop cursor performance at r = 0.93 and 0.72. I found no work that predicts R² for high-DoF decoding (H1-like) without labels.

### Cited Findings
- **FALCON's TTA definition.** TTA "generally leverages behavioral priors to provide model labels on unlabeled data". Proposed TTA methods "have only been demonstrated for two-dimensional cursor use and language communication" — [FALCON paper, §2.2](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)
- **Current TTA-flagged leaderboard leaders.** The top H1 (0.750), M2 (0.600) and H2 (WER 0.000) entries are self-flagged IsTestTimeAdaptive=True. All are by "Eric Gao (UC San Diego)" in November 2026 and have no linked paper — [EvalAI H1 API](https://eval.ai/api/jobs/challenge_phase_split/5747/leaderboard/?page_size=100); [EvalAI M2 API](https://eval.ai/api/jobs/challenge_phase_split/5751/leaderboard/?page_size=100); [EvalAI H2 API](https://eval.ai/api/jobs/challenge_phase_split/5748/leaderboard/?page_size=100)
- **Membrane Potential Alignment (MPA).** **[snippet only]** TTA for spiking neural network decoders: it aligns membrane-potential distributions with a KL divergence and updates only LoRA weights (under 9% of parameters). On an NHP reaching task spanning more than a month it was competitive with NoMAD, at 4 ms vs 20 ms resolution. arXiv 2606.14866, author Guangzhi Tang listed — [arXiv 2606.14866](https://arxiv.org/abs/2606.14866v1)
- **Time-masked Transformers with TTA.** **[snippet only]** Feghhi et al., "Time-Masked Transformers with Lightweight Test-Time Adaptation for Neural Speech Decoding". The dates conflict across sources — [ResearchGate](https://www.researchgate.net/publication/411794148_Time-Masked_Transformers_with_Lightweight_Test-Time_Adaptation_for_Neural_Speech_Decoding)
- **Multi-adversarial domain adaptation.** **[snippet only]** "Multi-Adversarial Domain Adaptation-Based Decoder Calibration for Intracortical Brain-Computer Interfaces", BIBM Dec 2025 — [ResearchGate](https://www.researchgate.net/publication/400700426_Multi-Adversarial_Domain_Adaptation-Based_Decoder_Calibration_for_Intracortical_Brain-Computer_Interfaces)
- **NeuroLens (Lyu, ..., Paninski, Zhang; arXiv 2610.02864, Oct-Nov 2026).** A self-supervised JEPA (LeJEPA) model that maps day-varying populations into a shared latent space and forecasts future latents. It is used on chronic mouse data and human intracortical sentence-meaning decoding, and claims "leading performance on the FALCON benchmark". The abstract gives no numbers and no code link — [arXiv 2610.02864](https://arxiv.org/abs/2610.02864). Its FALCON M2 entries are FSS 0.531, GF-FSU 0.442 and ZS 0.161 held-out R². These are not the top M2 entries — [EvalAI M2 API](https://eval.ai/api/jobs/challenge_phase_split/5751/leaderboard/?page_size=100)
- **MINDFUL for label-free performance prediction.** It infers online performance from neural data alone to decide when to recalibrate (r = 0.93 and 0.72 across two BrainGate2 participants) — [MINDFUL, PMC11494208](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11494208/)

### Inferences
- **The open gap for a paper.** No one seems to combine (a) TTA on human Utah-array high-DoF decoding with (b) a label-free monitor that predicts when adaptation is hurting. That would be a guard against the compounding errors in Wilson et al. 2025. MINDFUL measures input drift, not decoder correctness, and it was validated only for 2-D cursor control.
- **NeuroLens's "leading" claim.** It is not consistent with the public M2 leaderboard, where it ranks fifth on held-out R². It may refer to a different metric or to a private submission.

### Gaps
- I did not read the full texts of MPA, Feghhi et al. or NeuroLens, so their human-data use and numbers are unverified.
- I found no 2024-2026 paper on label-free *accuracy* or R² estimation (as opposed to drift detection) for intracortical decoders. That could be genuine absence or a limit of my search.

## 5. Open code and evaluation datasets per method

### Takeaway
Code is public for FALCON (challenge kit and baselines), NDT2/context_general_bci, NDT3 (with checkpoints), POYO+/torch_brain, SPINT and TCLA. The datasets behind NoMAD, the HMM work and MINDFUL are on Dryad. Only FALCON H1/H2, the HMM T5 data and the MINDFUL data are human Utah-array datasets usable for drift studies.

### Cited Findings
- **FALCON.** The challenge code is at github.com/snel-repo/falcon-challenge. EvalAI challenge 2319 "can be submitted to indefinitely" — [FALCON site](https://snel-repo.github.io/falcon)
- **NDT2.** Code and checkpoints are at github.com/joel99/context_general_bci, evaluated on FALCON M1, M2 and H1 — [FALCON paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf)
- **NDT3.** github.com/joel99/ndt3 (MIT), with HF checkpoints joel99/ndt3 `v5/base_45m_200h` and `v5/big_350m_2kh` — [NDT3 GitHub](https://github.com/joel99/ndt3)
- **SPINT.** github.com/shlizee/SPINT, which includes an EvalAI submission workflow; evaluated on FALCON M1, M2 and H1 — [SPINT GitHub](https://github.com/shlizee/SPINT)
- **POYO+.** Implemented in torch_brain — [torch_brain docs](https://torch-brain.readthedocs.io/en/stable/generated/api/autosummary/torch_brain.models.POYOPlus.html)
- **TCLA.** github.com/FAMD-CASIA/TCLA, evaluated on 7 NHP datasets — [arXiv 2609.27441](https://arxiv.org/abs/2609.27441)
- **Dryad datasets.**
  - NoMAD: [Dryad doi:10.5061/dryad.q83bk3jtp](https://datadryad.org/dataset/doi:10.5061/dryad.q83bk3jtp)
  - HMM recalibration, T5 closed-loop cursor data: [Dryad doi:10.5061/dryad.1jwstqk6g](https://datadryad.org/dataset/doi:10.5061/dryad.1jwstqk6g)
  - MINDFUL: [Dryad doi:10.5061/dryad.n2z34tn5s](https://datadryad.org/dataset/doi:10.5061/dryad.n2z34tn5s)
- **FALCON baseline code locations.** The paper's appendix points to code for the NoMAD and CycleGAN baselines — [FALCON paper, A.4.4-A.4.5](https://proceedings.neurips.cc/paper_files/paper/2024/file/8c2e6bb15be1894b8fb4e0f9bcad1739-Paper-Datasets_and_Benchmarks_Track.pdf). I did not extract the exact repository URLs.

### Inferences
- **Fastest route to a comparable human-drift result.** Evaluate on FALCON H1 (7 held-out sessions over 15 days) and H2 (5 held-out sessions over 176 days), plus the 5-year T5 HMM dataset for long-horizon chaining. Compare against the open baselines: NDT2, NDT3 fine-tuning, SPINT and CycleGAN/NoMAD from the FALCON kit.

### Gaps
- I did not verify whether there is code for CORP, the HMM recalibration, MINDFUL or POSSM.
- I did not verify which FALCON baseline repositories (NoMAD, CycleGAN) are public, or under what license.
