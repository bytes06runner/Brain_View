# Openly downloadable HUMAN intracortical recording datasets (Utah/MEA/Neuropixels), as of late Nov 2026

Method note: sizes, licences, file lists and session dates below were pulled live (2026-11-28) from the DANDI REST API (`api.dandiarchive.org/api/dandisets/...`), the Dryad v2 API (`datadryad.org/api/v2/datasets/doi%3A...` and `/versions/{id}/files`), GitHub READMEs, and Europe PMC full text. "Size" means the repository-reported storage size, in decimal GB. Dryad file downloads now need a bearer token: the API returned `{"error":"Unauthorized, must have current bearer token"}` for README downloads, so Dryad README contents could not be read by script. Browser download still works, with no approval step. Fields marked **UNVERIFIED** were not checked against a primary source in this pass.

## Q1. Master table: which datasets exist, and what are their facts?

### Takeaway
Many more open human intracortical datasets exist than the candidate list suggested. Most are on Dryad under CC0, from BrainGate/Stanford/UC Davis/Brown/MGH, and need no approval. Two hard exceptions: Pittsburgh/Chicago ICMS data, which sits behind DABI login or a request to the PI, and FALCON H1, whose DANDI description embeds a click-through data-use agreement. Test labels are hidden only for benchmark datasets: FALCON H1/H2 (evaluation on EvalAI), Brain-to-Text '24 (competitionHoldOut on EvalAI), Brain-to-Text '25 (Card test split, Kaggle) and the CORP stability data (5 sessions held back).

### Cited Findings

#### A. Benchmarks with hidden test labels

**FALCON H1: Human 7DoF reach and grasp (Pittsburgh)**. DANDI 000954, https://dandiarchive.org/dandiset/000954
- 0.102 GB in 40 NWB files. Licence: CC-BY-4.0. Only a draft version exists (never published or versioned). Authors: Ye, Collinger, Gaunt. — [DANDI API](https://api.dandiarchive.org/api/dandisets/000954/versions/draft/)
- 1 participant (DANDI counts each data split as a "subject"). Two 96-channel arrays in the hand-knob area of motor cortex. Labels: 7D open-loop kinematics (3D translation, roll, 4 grasp dimensions), trial numbers, eval_mask. Neural data is multi-unit spiking in `units`. — [DANDI 000954 description](https://api.dandiarchive.org/api/dandisets/000954/versions/draft/)
- Sessions from the file listing:
  - held-in-calib: 13 files on 6 distinct days.
  - held-out-calib: 14 files on 7 distinct days.
  - Total: 13 days with released data. Dates are de-identified, shifted to 1925-01-01 through 1925-02-09, a 39-day span. — [DANDI assets API](https://api.dandiarchive.org/api/dandisets/000954/versions/draft/assets/?page_size=200)
- **Data-use agreement:** the DANDI description says "By downloading this dataset, you are agreeing to terms of the following Data Use Agreement". The terms include no re-identification, no contacting PIs about individual subjects' results, and "redistribution of data in any manner is prohibited". This sits alongside a CC-BY-4.0 licence tag, so the two conflict. — [DANDI 000954](https://api.dandiarchive.org/api/dandisets/000954/versions/draft/)
- Evaluation data is private; decoders are submitted as Docker containers to EvalAI. — [falcon-challenge README](https://github.com/snel-repo/falcon-challenge); [FALCON site](https://snel-repo.github.io/falcon/)

**FALCON H2: Human handwriting (BrainGate2 participant T5, Stanford)**. DANDI 000950, https://dandiarchive.org/dandiset/000950
- 1.225 GB in 47 NWB files. CC-BY-4.0. Published version 0.241029.1403, DOI 10.48324/dandi.000950/0.241029.1403. — [DANDI API](https://api.dandiarchive.org/api/dandisets/000950/versions/0.241029.1403/)
- Recording: two 96-channel arrays in the hand knob of left precentral gyrus. `binned_spikes` at 20 ms. Trial labels: cued sentence prompt (`cue`, character text) and `block_num`. — [DANDI 000950](https://api.dandiarchive.org/api/dandisets/000950/versions/0.241029.1403/)
- Sessions from the file listing:
  - held-in: 21 days, 2022-05-18 to 2023-02-28.
  - held-out-calib: 5 days, 2023-04-17 to 2023-10-09.
  - Total: 26 distinct days over a 509-day span. — [DANDI assets API](https://api.dandiarchive.org/api/dandisets/000950/versions/0.241029.1403/assets/)
- The DUA paragraph found on H1 was not present in the portion of the H2 description I read. Evaluation data is hidden (EvalAI).
- FALCON whitepaper: bioRxiv 10.1101/2024.09.15.613126 (v2, 2024-10-31). — [bioRxiv API](https://api.biorxiv.org/details/biorxiv/10.1101/2024.09.15.613126)
- **UNVERIFIED:** exact channel counts used by FALCON (I recall 176 for H1 and 192 for H2) and trial counts.

**Brain-to-Text '24 / Willett et al. 2023 Nature speech data (participant T12, ALS)**. Dryad doi:10.5061/dryad.x69p8czpq
- 80.44 GB total. CC0. Published 2023-09-01, version 9. — [Dryad API](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.x69p8czpq)
- Files (GB):

  | File | Size (GB) |
  |---|---|
  | competitionData.tar.gz | 3.67 |
  | sentences.tar.gz | 14.80 |
  | derived.tar.gz | 8.06 |
  | diagnosticBlocks.tar.gz | 0.61 |
  | tuningTasks.tar.gz | 0.94 |
  | languageModel.tar.gz | 14.11 |
  | languageModel_5gram.tar.gz | 38.25 |

  Format: .mat files, loadable with scipy.io.loadmat. — [Dryad files API](https://datadryad.org/api/v2/versions/253293/files)
- Sentence count: the Dryad abstract says 12,100 spoken sentences plus instructed-delay orofacial/speech tasks. The paper's Data Availability statement says 10,850 sentences. The two sources conflict. — [Dryad](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.x69p8czpq); [Willett 2023, PMC10468393](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10468393/fullTextXML)
- Recording: four 64-electrode (8x8) arrays, 256 electrodes total. — [Willett 2023 Ext. Data Fig. 1, PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10468393/fullTextXML)
- **UNVERIFIED:** the arrays sit in area 6v and area 44.
- Splits:
  - "test" = last block of each day (40 sentences).
  - "competitionHoldOut" = first two blocks (80 sentences). Its transcriptions are redacted and scoring is on EvalAI.
  - "train" = the rest.
  Labels are sentence text; phoneme sequences are derivable. — [speechBCI README](https://github.com/fwillett/speechBCI)
- Benchmark size: the B2T'24 paper says a private held-out set of 1,200 sentences and "will remain open indefinitely". — [arXiv 2412.17227](https://arxiv.org/html/2412.17227v1)
- Practical notes: the 3-gram LM needs about 60 GB RAM and the 5-gram about 300 GB RAM. — [nejm-brain-to-text README](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text)
- **UNVERIFIED:** the number of distinct days. I recall about 24 sessions, but did not confirm it.

**Brain-to-Text '25 / Card et al. 2024 NEJM (participant T15, ALS, UC Davis)**. Dryad doi:10.5061/dryad.dncjsxm85, plus Kaggle "brain-to-text-25"
- 11.59 GB total. CC0. Dryad version published 2025-07-03. — [Dryad API](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.dncjsxm85)
- Files: t15_copyTask_neuralData.zip (11.05 GB), t15_pretrained_rnn_baseline.zip (0.48 GB), t15_copyTask.pkl (0.058 GB), t15_personalUse.pkl. — [Dryad files API](https://datadryad.org/api/v2/versions/374060/files)
- Recording: 4 arrays x 64 electrodes = 256 electrodes in left ventral precentral gyrus. — [Dryad abstract](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.dncjsxm85)
- Features: 512 per 20 ms bin (threshold crossings at -4.5 RMS, plus spike-band power), grouped by area: ventral 6v, area 4, 55b, dorsal 6v.
- Size and labels: README says 10,948 sentences from 45 sessions spanning 20 months. Trials carry sentence labels and phoneme-sequence labels. HDF5 format. "The test set does not include ground truth sentence or phoneme labels." — [nejm-brain-to-text README](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text)
- My parse of the block table [t15_copyTaskData_description.csv](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text/blob/main/data/t15_copyTaskData_description.csv):
  - 45 distinct dates, 2023-08-11 to 2025-04-13.
  - Post-implant days 25 to 636, a 611-day span.
  - Sentences sum to 11,162: Train 8,234 and Val/Test 2,928. This differs slightly from the README's 10,948.
  - Corpora by block count: Switchboard 182, frequent words 48, 50-word 25, OpenWebText 5, Harvard 3, random 2.
- An IEEE Spectrum report says competitors predict 1,450 withheld sentences. — [IEEE Spectrum](https://spectrum.ieee.org/speech-bci-machine-learning-competition)
- **UNVERIFIED:** Kaggle-packaged data size, Kaggle rules/licence, and competition dates. The Kaggle page did not render for fetching.

**CORP "Plug-and-play stability" (Fan et al., T5 handwriting, one year)**. Dryad doi:10.5061/dryad.hqbzkh1p6
- 3.57 GB, a single CORP_data_release.zip. CC0. Published 2023-11-06.
- Contents: "21 sessions" formatted for ML, a pretrained RNN seed model and a language model. "5 more sessions heldout for a planned iBCI stability competition". — [Dryad API](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.hqbzkh1p6)
- Inference: this appears to be the same T5 data as FALCON H2 (21 + 5 sessions). The counts match, but I did not confirm it.

#### B. Long-term drift / reliability datasets (labels open)

**BrainGate 20-year array performance (Hahn, Stein, Donoghue, Simeral, Hochberg, Willett)**. Dryad doi:10.5061/dryad.x0k6djj1h
- 84.73 GB. CC0. Published 2026-09-09.
- Scope: the first 14 participants in BrainGate and BrainGate2, 20 Utah arrays (96 channels each). 19 arrays in the hand area of motor cortex, 1 in middle frontal gyrus.
- Contents: 2,289 sessions for array-yield analyses and 729 closed-loop cursor-control sessions for decoding. Session-level .mat files in participant-level .tar.gz archives. — [Dryad API](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.x0k6djj1h)
- Decoding archives (GB):

  | Participant | Size (GB) |
  |---|---|
  | T11 | 21.24 |
  | T8 | 14.18 |
  | T9 | 11.73 |
  | T5 | 11.34 |
  | T6 | 6.92 |
  | T10 | 4.62 |
  | T7 | 4.42 |
  | T2 | 4.37 |
  | T3 | 0.62 |

- Yield archives: T5 1.44 GB, T11 0.97 GB, T8 0.86 GB; the rest are smaller. The release has 24 files in total. — [Dryad files API](https://datadryad.org/api/v2/versions/462702/files)
- **UNVERIFIED:** per-participant day spans and trial counts. The associated paper DOI is not listed on Dryad.

**MINDFUL (Pun et al. 2024 Commun Biol)**. Dryad doi:10.5061/dryad.n2z34tn5s
- 0.412 GB, a single MINDFUL_Data.zip. CC0. — [Dryad API](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.n2z34tn5s)
- T11: 15 sessions, each on a separate day, spanning 142 days (trial days 658-800). Closed-loop 2D center-out-and-back with a fixed RNN decoder. 1,840 trials, 145 min. Features: threshold crossings plus spike-band power.
- T5: 6 sessions spanning 28 days (trial days 2121-2149). Random-target task with a fixed linear decoder. 1,200 trials, 84 min. Features: threshold crossings.
- Both participants: two 96-channel arrays in the hand/arm knob of left precentral gyrus.
- Extras: about 16 min of T11 personal-use web browsing. — [Dryad methods](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.n2z34tn5s); [Pun 2024, PMC11494208](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11494208/fullTextXML)
- Format: MATLAB (code written in R2022b). — [MINDFUL GitHub](https://github.com/ewinapun/MINDFUL)
- The user-supplied figures (142 and 28 days) are confirmed.

**Long-term unsupervised recalibration (Wilson et al. 2025 Nat Biomed Eng, T5)**. Dryad doi:10.5061/dryad.1jwstqk6g
- 1.69 GB, a single PRIT_paper_data.tar.gz. CC0. Published 2025-05-29.
- Contents: closed-loop cursor sessions, both "historical" and new. The paper uses "an offline dataset spanning five years of iBCI recordings". T11 personal-use data is excluded because of PHI. — [Dryad API](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.1jwstqk6g)
- **UNVERIFIED:** number of sessions included.

**NoMAD latent alignment (Karpowicz et al. 2025 Nat Commun, T11)**. Dryad doi:10.5061/dryad.q83bk3jtp
- 0.247 GB: 2 NWB sessions (session1.nwb, session2.nwb). CC0.
- Recording: 192 channels, threshold crossings in 20 ms bins. "Simon" memory cursor task with a Kalman filter. — [Dryad API](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.q83bk3jtp)

#### C. Other open BrainGate / Stanford / UC Davis datasets (CC0, Dryad)

**Handwriting (Willett 2021 Nature, T5)**, doi:10.5061/dryad.wh70rxwmv
- 1.41 GB: handwritingBCIData.tar.gz plus readme.pdf. CC0.
- 1,000 sentences, 43,501 characters, 10.7 h. Two 96-electrode arrays in the hand area. Also includes real-time decoder outputs. — [Dryad API](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.wh70rxwmv)
- **UNVERIFIED:** number of days, and whether character-level labels include time alignment.

**Inner speech (Kunz et al. 2025 Cell)**, doi:10.5061/dryad.gf1vhhn1j
- 10.80 GB in 12 zip files, for example sentenceData 3.93 GB and isolatedVerbalBehaviors 3.53 GB. CC0. Published 2025-07-30. 4 participants. — [Dryad](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.gf1vhhn1j); [files](https://datadryad.org/api/v2/versions/379376/files)

**Instantaneous voice synthesis (Wairagkar et al. 2025 Nature, T15)**, doi:10.5061/dryad.2280gb64f
- 26.87 GB: t15_neural_data.zip 26.16 GB. CC0. Published 2026-05-08. 256 electrodes in ventral precentral gyrus. — [Dryad](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.2280gb64f)

**Bimanual typing (Jude et al. 2026 Nat Neurosci)**, doi:10.5061/dryad.cz8w9gjjk
- 38.03 GB: Data.zip 19.48 GB and LanguageModels.zip 18.55 GB. CC0. Published 2026-01-12.
- 2 BrainGate2 participants, 6 arrays each in motor cortex. — [Dryad](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.cz8w9gjjk)

**Speech in locked-in syndrome (Jude et al. 2026 Cell Rep)**, doi:10.5061/dryad.vq83bk481
- 18.98 GB, a single Data.zip. CC0. Published 2026-03-04. — [Dryad](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.vq83bk481)

**Speech mode / loudness (Srinivasan et al. 2026 Nat Commun, T15 and T16)**, doi:10.5061/dryad.2547d7x5w
- 2.47 GB. CC0. — [Dryad](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.2547d7x5w)

**Whole-body mosaic (Deo et al. 2026 Nature)**, doi:10.5061/dryad.mpg4f4rg5
- 0.384 GB as per-participant .mat files. CC0.
- 8 participants, 20 arrays in precentral gyrus. Multi-unit and sorted single-unit spiking in 20 ms bins. Cued delayed movements across body parts. — [Dryad](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.mpg4f4rg5)
- This has the most participants of any dataset found here.

**48-gesture encoding (Vargas-Irwin et al. 2025 Commun Biol)**, doi:10.5061/dryad.cvdncjtcq
- 1.72 GB. CC0. 2 participants with cervical SCI. — [Dryad](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.cvdncjtcq)

**Drag-and-drop gestures (Gusman et al. 2025 J Neural Eng, T5 and T11)**, doi:10.5061/dryad.98sf7m0v1
- 8.23 GB in 3 .mat files. CC0. — [Dryad](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.98sf7m0v1)

**Preparatory encoding (Rigotti-Thompson et al. 2026 Curr Biol)**, doi:10.5061/dryad.brv15dvr9
- 1.54 GB in 29 HDF5 files. CC0. 3 participants. — [Dryad](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.brv15dvr9)

**Action observation (Gusman et al. 2026)**, doi:10.5061/dryad.37pvmcw08
- 0.231 GB. CC0. Participants T11 and T17. — [Dryad](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.37pvmcw08)

#### D. Caltech (Andersen lab, posterior parietal / motor cortex), DANDI, CC-BY-4.0

- **DANDI 000147 PPC_Finger** (Guan et al. 2022 eLife): 0.078 GB, 10 NWB files. 1 participant, one 96-channel Utah array in left PPC. Sorted units, finger cue, classified finger, trial timing. — [DANDI](https://api.dandiarchive.org/api/dandisets/000147/versions/0.221122.2256/)
- **DANDI 000252 Finger_RL**: 0.038 GB, 12 files. 2 participants (PPC; and MC plus SPL). — [DANDI](https://api.dandiarchive.org/api/dandisets/000252/versions/0.230408.2207/)
- **DANDI 000401 touchExploration** (Rosenthal, S1): registered, but contains 0 files (empty draft). — [DANDI](https://api.dandiarchive.org/api/dandisets/000401/versions/draft/)

#### E. Human Neuropixels (acute, intraoperative; minutes, not days)

**Paulk et al. 2022 Nat Neurosci (MGH)**
- Dryad doi:10.5061/dryad.d2547d840: 137.19 GB of raw `.ap.bin` and `.lf.bin` files, motion-corrected/aligned versions, and DREDge-aligned versions. CC0. — [Dryad](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.d2547d840)
- DANDI 000397: 24.07 GB in 3 NWB files. CC0. — [DANDI](https://api.dandiarchive.org/api/dandisets/000397/versions/draft/)
- 3 successful participants. Two in dorsolateral prefrontal cortex during DBS implantation (one awake, one under general anaesthesia); one in lateral temporal lobe during epilepsy resection. Neuropixels 1.0-ST probe (thicker shank). More than 200 single units.

**Chung, Sellers et al. 2022 Neuron (UCSF)**, Dryad/UC doi:10.7272/Q6ST7N3B
- 283.06 GB in 44 files of raw SpikeGLX binaries (largest 42.5 GB). CC0. Neuropixels 1.0 NHP-short, 384 contacts. Participants NP##, with multiple blocks for some. — [Dryad API](https://datadryad.org/api/v2/datasets/doi%3A10.7272%2FQ6ST7N3B)
- **UNVERIFIED:** participant count.

#### F. Pittsburgh / Chicago (Collinger, Gaunt, Bensmaia/Greenspon) and ICMS: NOT freely downloadable
- Multi-electrode ICMS data (Greenspon and Valle, Dec 2024) is in the BRAIN Initiative archive under project code GU5A5IO8LRXE. — [UChicago Knowledge](https://knowledge.uchicago.edu/records/hd3m9-zwj94)
- Shelchkova 2023 Nat Commun data is "available on request" from the PIs. — [UChicago](https://knowledge.uchicago.edu/records/c89zz-s4b91)
- Verbaarschot 2025 data is restricted, by request to the PI. — [UChicago](https://knowledge.uchicago.edu/records/5xc7h-fzc89)
- DABI project UH3NS107714 (Pittsburgh ICMS for tactile feedback) is 585.86 GB and needs a login. — [DABI](https://dabi.loni.usc.edu/projects/UH3NS107714)
- The only openly downloadable Pittsburgh intracortical data found is FALCON H1, and it comes with the DUA described above.

#### G. Non-intracortical comparators and monkey references
- **DANDI 001535** (Natraj & Ganguly 2025 Cell): long-term ECoG (128 channels, not intracortical), 4.77 GB, CC-BY-4.0. 1 tetraplegic participant. 7-direction imagined movements, high-gamma plus low-frequency features at 100 Hz. — [DANDI](https://api.dandiarchive.org/api/dandisets/001535/versions/0.260608.0617/)
- Monkey FALCON datasets: M1-A (000941, 0.31 GB), M1-B (001209, 0.23 GB), M2 (000953, 15.92 GB). Songbird: B1 (001046, 1.29 GB). — [DANDI search API](https://api.dandiarchive.org/api/dandisets/?search=FALCON)
- Neural Latents Benchmark on DANDI (GB):

  | ID | Dataset | Size (GB) |
  |---|---|---|
  | 000128 | MC_Maze | 0.69 |
  | 000138 | MC_Maze_Large | 0.15 |
  | 000139 | MC_Maze_Medium | 0.08 |
  | 000140 | MC_Maze_Small | 0.03 |
  | 000129 | MC_RTT | 0.05 |
  | 000127 | Area2_Bump | 1.82 |
  | 000130 | DMFC_RSG | 0.02 |

  — [DANDI search API](https://api.dandiarchive.org/api/dandisets/?search=Stanford)
- **DANDI 001201 "LINK: Long-Term Intracortical Neural Activity and Kinematics"**: 12.56 GB, monkey. Day count UNVERIFIED. — [DANDI search API](https://api.dandiarchive.org/api/dandisets/?search=Utah)
- **Monkey Cycle-GAN long-term data** (Ma et al. 2023 eLife): Dryad doi:10.5061/dryad.cvdncjt7n, 15.4 GB, 6 macaques. — [Dryad](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.cvdncjt7n)

### Inferences
- For a student, the friction-free set is the Dryad CC0 BrainGate/UC Davis releases plus FALCON H2. FALCON H1 is small and convenient, but its embedded DUA bans redistribution, so do not re-host derived copies.
- For a combined drift and decoding study, FALCON H2 and the CORP data are probably the same T5 handwriting sessions. Use one or the other, not both as "independent" datasets.

### Gaps
- Exact day counts were not verified for Willett 2023 speech (T12), Willett 2021 handwriting, the 20-year dataset (per participant), and PRIT/Wilson 2025.
- Kaggle Brain-to-Text '25 packaging was not verified: archive size, licence/rules, and whether the test HDF5 files are unlabelled there as they are on Dryad.
- Dryad READMEs could not be downloaded by script (token required). Per-trial label details for the 2025-26 releases (inner speech, voice, typing, anarthria) come from abstracts only.
- Not checked in this pass: Leonard et al. 2024 Nature (UCSF human Neuropixels speech), Khanna et al. 2024 Nature (MGH Neuropixels speech production), Neuralink/Synchron/Paradromics releases, and OSF/Zenodo/figshare. Searches of DANDI and Dryad turned up no open data for the first two.

## Q2. Which datasets have the MOST days (long-term drift)?

### Takeaway
By far the largest is the 2026 BrainGate 20-year array dataset: 2,289 sessions over 14 participants, 729 of them closed-loop decoding sessions. Among single-participant decoding datasets with labels:
1. Card T15: 45 days over 611 days.
2. FALCON H2 / CORP T5: 26 days over 509 days.
3. Wilson 2025 PRIT T5: described as five years of offline data, session count unverified.
4. MINDFUL T11: 15 days over 142 days.
5. FALCON H1: 13 days over 39 days.

### Cited Findings
- 20-year BrainGate: 2,289 yield sessions and 729 closed-loop cursor sessions, 14 participants, 20 arrays. — [Dryad x0k6djj1h](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.x0k6djj1h)
- Card T15: 45 sessions, post-implant days 25-636 ("20 months"). — [nejm-brain-to-text](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text); [block CSV](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text/blob/main/data/t15_copyTaskData_description.csv)
- FALCON H2: 26 session dates, 2022-05-18 to 2023-10-09. — [DANDI assets](https://api.dandiarchive.org/api/dandisets/000950/versions/0.241029.1403/assets/)
- CORP: 21 public sessions plus 5 held out, covering one year. — [Dryad hqbzkh1p6](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.hqbzkh1p6)
- PRIT: "an offline dataset spanning five years of iBCI recordings" (T5). — [Dryad 1jwstqk6g](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.1jwstqk6g)
- MINDFUL: T11 15 days over 142; T5 6 days over 28. — [Pun 2024](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11494208/fullTextXML)
- FALCON H1: 13 distinct shifted dates over 39 days. — [DANDI assets](https://api.dandiarchive.org/api/dandisets/000954/versions/draft/assets/?page_size=200)

### Inferences
- For array-reliability work (yield, impedance-like signal quality over years), the 20-year dataset is the obvious choice. For decoder-drift work with dense labels, Card T15 gives the most labelled days in a single participant.
- Human Neuropixels datasets are single intraoperative sessions and are not useful for drift across days.

### Gaps
- Per-participant session dates in the 20-year dataset were not inspected (archives not downloaded).

## Q3. Which have the most labelled trials, and which fit a 16 GB laptop / Kaggle (20 GB disk, 30 GB RAM)?

### Takeaway
The most labelled trials are in the speech datasets: Willett T12 has about 10,850-12,100 sentences and Card T15 about 10,948-11,162 sentences (with phoneme labels). Next is handwriting: 1,000 sentences and 43,501 characters. Nearly all the motor and cursor datasets fit easily on Kaggle or a laptop. The large ones are the raw Neuropixels data, the full Willett speech release, voice synthesis, bimanual typing, and the full 20-year dataset. Those need subsetting, for example one participant's archive or competitionData only.

### Cited Findings
Fits on Kaggle (sizes are compressed archive sizes from the repository; unpacked size **UNVERIFIED**):

| Dataset | Size (GB) |
|---|---|
| FALCON H1 | 0.10 |
| FALCON H2 | 1.22 |
| MINDFUL | 0.41 |
| NoMAD | 0.25 |
| Deo mosaic | 0.38 |
| Willett 2021 handwriting | 1.41 |
| PRIT | 1.69 |
| Gesture encoding | 1.72 |
| Preparatory encoding | 1.54 |
| Loudness | 2.47 |
| CORP | 3.57 |
| Willett 2023 competitionData only | 3.67 |
| Drag-and-drop | 8.23 |
| Inner speech (all files) | 10.80 |
| Card T15 neural zip | 11.05 |
| 20-year: single participant archives (T5, T9) | 11.34 / 11.73 |

Sources: DANDI and Dryad file APIs linked above.

Too large for Kaggle's 20 GB disk without subsetting:

| Dataset | Size (GB) |
|---|---|
| Willett 2023 full | 80.44 |
| 20-year full | 84.73 |
| 20-year T11 decoding archive | 21.24 |
| Voice synthesis | 26.87 |
| Bimanual typing | 38.03 |
| Jude anarthria (single zip) | 18.98 (borderline) |
| Paulk Neuropixels (Dryad) | 137.19 |
| Paulk Neuropixels (DANDI NWB) | 24.07 |
| Chung Neuropixels | 283.06 |

Sources: Dryad and DANDI APIs above.

Language-model RAM: the Willett 3-gram LM needs about 60 GB RAM and the 5-gram about 300 GB, so neither fits Kaggle's 30 GB. Only the 1-gram LM bundled in the nejm-brain-to-text repo fits. OPT-6.7B rescoring needs about 12.4 GB of VRAM. — [nejm-brain-to-text README](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text)

### Inferences
- A laptop-friendly drift/reliability/decoding study could combine three sets: FALCON H1+H2 (benchmark comparability), MINDFUL (drift metric baseline), and the 20-year T5 decoding archive (multi-year cursor drift). Together they are about 14 GB compressed.
- For speech decoding on Kaggle, use the Card T15 zip or Willett competitionData with an RNN/phoneme CTC plus a small LM. Skip the 5-gram/OPT pipeline.

### Gaps
- Unpacked sizes of the zip/tar archives were not measured. Some, such as the Card HDF5 data, may expand beyond 20 GB.
- Trial counts for the 20-year decoding sessions, the bimanual typing data, and the inner-speech data were not obtained.
