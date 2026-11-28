# Human speech and handwriting intracortical BCIs (brain-to-text), and uncertainty quantification, calibration, error detection and abstention in BCI decoders, 2021-2026

Research date: 2026-11-28. Labels used below: **[verified]** means read on the fetched page or in a search-result summary of the primary source. **[unfetched]** means the claim comes from prior knowledge or a search snippet, and I could not open the primary page (PubMed returned a cookie wall, one bioRxiv page returned HTTP 429, and Kaggle pages rendered empty).

## 1. Landmark systems: Willett 2021 handwriting, Willett 2023 speech (T12), Card 2024 NEJM (T15)

### Takeaway
All three systems use the same two-stage design. A recurrent network (RNN or GRU) turns binned intracortical features (threshold crossings plus spike-band power) into per-frame character or phoneme probabilities, trained with CTC-style objectives. An n-gram language model then decodes those probabilities, and an LLM (OPT-6.7B) rescores the candidates in the speech systems. Word error rate fell from about 24% on a large vocabulary (T12, 2023) to about 2.5% (T15, 2024, 97.5% accuracy). In none of these papers does the system decide by itself, from calibrated confidence, whether to show an output.

### Cited Findings
**Willett et al. 2021, Nature 593:249-254, "High-performance brain-to-text communication via handwriting" (participant T5, spinal cord injury, 65 years old)**
- Attempted handwriting was decoded online at 90 characters/min with 94.1% raw accuracy. With a general-purpose autocorrect applied offline, accuracy exceeded 99% — [PMC8163299](https://pmc.ncbi.nlm.nih.gov/articles/PMC8163299/); [Brown news](https://www.brown.edu/news/2021-05-12/handwriting) [verified]
- Character error rates in the paper's Table 1: online raw output 5.9% [5.3, 6.5]. Online output with a language model applied afterwards (simulating autocorrect) 0.89% [0.61, 1.2]. A separate offline bidirectional RNN plus language model reached 0.17% — [PMC8163299 Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC8163299/table/T1) [verified via search summary]. Physics World reports 5.4% instead, which conflicts with the 5.9% in Nature's table; prefer the table — [Physics World](https://physicsworld.com/a/mental-handwriting-brain-computer-interface-turns-neural-signals-into-text/)

**Willett et al. 2023, Nature, "A high-performance speech neuroprosthesis" (T12, ALS; BrainGate2)**
- 9.1% WER on a 50-word vocabulary, at 62 words/min — [PMC10468393](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10468393/); [bioRxiv preprint](https://www.biorxiv.org/content/10.1101/2023.01.21.524489.full.pdf) [verified via search summary]
- 23.8% WER on a 125,000-word vocabulary — [PMC10468393](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10468393/) [unfetched: from the paper's abstract as I recall it; the PubMed fetch was blocked]
- The released code (fwillett/speechBCI) has an RNN "NeuralDecoder" and a compiled "LanguageModelDecoder". Offline baselines on the original test partition: RNN + 3-gram 18.8% WER; RNN + 5-gram + OPT 13.7% WER. The data and 3-gram/5-gram language models are on Dryad — [GitHub fwillett/speechBCI](https://github.com/fwillett/speechBCI) [verified]
- Recording sites: T12 has arrays in area 6v and area 44, 128 channels in total. A 2026 analysis that uses the public data counts 19 days of T12 recordings — [Huang et al. bioRxiv 2026](https://www.biorxiv.org/content/10.64898/2026.04.02.715749v1.full) [verified]

**Card et al. 2024, NEJM 391(7):609-618, "An Accurate and Rapidly Calibrating Speech Neuroprosthesis" (T15, ALS with severe dysarthria; four 64-electrode arrays, 256 electrodes)**
- 90.2% word accuracy (about 9.8% WER) on a 125,000-word vocabulary, after 1.4 more hours of training data on the second day of use — [PubMed 39141853](https://pubmed.ncbi.nlm.nih.gov/39141853/) [verified via search summary]
- With more training data, accuracy held at 97.5% over 8.4 months after implantation. NIH's summary words this as "within 16 hours of use", which conflicts with the paper's framing; prefer the paper — [PubMed 39141853](https://pubmed.ncbi.nlm.nih.gov/39141853/); [NIH Research Matters](https://www.nih.gov/news-events/nih-research-matters/brain-computer-interface-helps-paralyzed-man-speak)
- Speed in self-paced conversation was about 32 words/min, used for more than 248 hours. Without the device he managed 6.8 ± 5.6 correct words/min with expert listeners — [PubMed 39141853](https://pubmed.ncbi.nlm.nih.gov/39141853/); [UC Davis news](https://health.ucdavis.edu/welcome/news/headlines/new-brain-computer-interface-allows-man-with-als-to-speak-again/2024/08)
- 99.6% accuracy on a 50-word vocabulary on day 1 — [PMC11328962](https://pmc.ncbi.nlm.nih.gov/articles/PMC11328962/) [unfetched: recalled; check before citing]
- The repo Neuroprosthetics-Lab/nejm-brain-to-text holds the T15 Copy Task data: 10,948 sentences from 45 sessions over 20 months, with 512 features per 20-ms bin (threshold crossings and spike-band power on 256 electrodes). Sentence sources are Switchboard, OpenWebText2, a 50-word set, frequent words and random word sequences. Most sentences are vocalized and some are attempted silent speech. The pipeline is a PyTorch RNN feeding a Kaldi-based 3-gram or 5-gram model, then OPT-6.7B rescoring — [GitHub nejm-brain-to-text](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text) [verified]

### Inferences
- The leap from T12 (23.8% large-vocabulary WER) to T15 (about 2.5%) was probably driven mostly by twice the channel count and better array placement (256 electrodes, including area 55b and area 4), not by the algorithm. The decoder family stayed much the same. This is my inference; neither paper isolates the factors.
- These papers measure accuracy at the sentence or word level. Neither reports a confidence score that comes with each decoded sentence. Both rely on what the participant sees and then confirms or corrects.

### Gaps
- I could not confirm the exact number of T12 training sentences and days in Willett 2023 (PubMed was blocked). The B2T'24 page says the released dataset has about 10,000 sentences.
- I could not confirm how T15's conversation mode decides a sentence is finished (timeout versus an on-screen button) or how the participant confirms it. Check the Card 2024 Supplementary Appendix.

## 2. Brain-to-Text Benchmark '24 (EvalAI) and Brain-to-Text '25 (Kaggle): data, metric, winners, lessons

### Takeaway
Across both competitions the winning recipe is the same: an ensemble of several RNN/GRU phoneme decoders, n-gram hypothesis generation, then an LLM that merges or rescores candidates. Training tricks (learning-rate schedules, a diphone objective, day-specific input layers) helped more than switching to transformers or state space models. B2T'24: baseline 9.7% WER, winner 5.77%. B2T'25: baseline 6.70% WER, top entries roughly 1.5-2%.

### Cited Findings
**Brain-to-Text Benchmark '24 (T12 data; hosted on EvalAI; closed 1 June 2024, but the benchmark stays open)**
- Metric: WER on a private, held-out set of 1,200 sentences. The released dataset has about 10,000 sentences. Baseline (PyTorch RNN with CTC phoneme outputs, 5-gram, LLM rescoring): 9.7% WER — [Willett et al. arXiv 2412.17227](https://arxiv.org/abs/2412.17227); [HTML](https://arxiv.org/html/2412.17227v1) [verified]
- 1st, DConD-LIFT (UW/Stanford), 5.77% WER: a diphone decoding objective (DCoND), an ensemble of 10 RNNs, and GPT-3.5 merging candidates using both text and phonemes. A single diphone RNN scored about 8.09% WER; adding in-context learning (DCoND-LI) gave 7.29% — [arXiv 2412.17227](https://arxiv.org/html/2412.17227v1) [verified]
- 2nd, TeamCyber (CIBR), 8.26%: SGD with momentum and step learning-rate decay, a two-decoder ensemble, and Llama-2-7b-chat choosing among outputs. Their 1D CNN/TCN variants reached about 15% phoneme error rate but worse WER than the baseline — [arXiv 2412.17227](https://arxiv.org/html/2412.17227v1) [verified]
- 3rd, LISA (Stanford), 8.9%: 10 RNN seeds ensembled, plus fine-tuned LLM rescoring — [arXiv 2412.17227](https://arxiv.org/html/2412.17227v1) [verified]
- 4th, Linderman Lab (Stanford), 9.22% submitted and 8.00% after the competition: learning-rate decay, coordinated dropout and layer norm. Mamba (a state space model) reached 11.05%, worse than the baseline — [arXiv 2412.17227](https://arxiv.org/html/2412.17227v1) [verified]. Note: the page's ranking puts the 8.00% post-competition score in 4th place.
- Lessons the authors state: (1) ensembling plus LLM merging gave the largest gain, and all top three entries used it; (2) better learning-rate schedules and the diphone objective improved the RNN; (3) state space models and transformers did not yet beat the RNN, possibly because there is too little data; (4) a lower phoneme error rate did not always mean a lower WER; (5) the two-stage pipeline may cap performance, which motivates end-to-end models — [arXiv 2412.17227](https://arxiv.org/html/2412.17227v1) [verified]

**Brain-to-Text '25 (Kaggle; T15 / Card 2024 data; $9,000 in prizes from Blackrock Neurotech)**
- Data: 10,948 sentences from one participant, 256 microelectrodes in speech motor cortex. Test set: 1,450 held-out sentences. Metric: summed edit distance divided by the total number of reference words. Baseline: 6.70% WER — [Kaggle overview](https://www.kaggle.com/competitions/brain-to-text-25/overview) [verified via search summary; the page rendered empty when fetched]; [Nick Card announcement on X](https://x.com/NS_Card/status/1942294077099417842)
- Kaggle said winners would be announced in February 2026. I found no official list of winners or 1st-place writeup — [Kaggle](https://www.kaggle.com/competitions/brain-to-text-25) [search summary]
- Tether Evo's "BrainWhisperer" placed 4th of 466 teams with 1.78% WER, 0.25 points behind 1st. That puts 1st at about 1.53% WER, which is my arithmetic, not an official figure. Source: a company-sponsored post, so treat it as secondary — [TechCrunch sponsored post](https://techcrunch.com/sponsor/tether/tether-is-setting-the-standards-forbrain-to-text-speech-decoding-withai-augmented-bci-implants/)
- BrainWhisperer (Boccato, Olak, Ferrante; arXiv 2603.13321): a convolutional embedder, then transformer encoder layers initialised from a large ASR model, a CTC phoneme head and a cross-entropy text decoder. It adds hierarchical month-specific and day-specific low-rank input projections and windowed attention. Two branches: a low-compute end-to-end branch, and a high-compute branch that sends phoneme logits to a WFST and rescores. Results on the competition split: 5.9% WER (5-gram) and 10.2% (end-to-end); trained across datasets, 5.2% and 8.7%. Its 4th-place Kaggle entry came from an extended high-compute pipeline. The end-to-end branch needs under 2 GB VRAM and about 50 ms per sentence; n-gram rescoring needs about 300 GB RAM and about 750 ms. It does not discuss uncertainty beyond listing "adaptive confidence thresholds" as future work — [arXiv 2603.13321](https://arxiv.org/html/2603.13321) [verified]
- 7th-place writeup: Mamba + GRU + KenLM, code included; the single model scored 0.02787 on the public leaderboard — [Medium writeup](https://medium.com/@jackson3b04/7th-place-solution-mamba-gru-kenlm-with-code-brain-to-text-25-00f1c69dcd0d) [search snippet only]
- Another paper reports that the top 5 submissions reached ≤2% WER — [FETTUCCINE arXiv 2611.18561](https://arxiv.org/pdf/2611.18561) [search summary]

**2025-2026 papers that use or analyse these benchmarks** (titles from search results; content verified only where noted)
- "BEST" (Feng et al., arXiv 2610.23175, "Do Speech BCIs Need Larger Models?"): 6.19% WER on B2T'24 and 1.62% on B2T'25 (5-gram), with about 3.7-3.85% of the parameters of comparable methods. The paper's own '25 numbers disagree with each other (2.92% / 1.96% / 1.62%). It reports that overfitting made predictions "overconfident and poorly calibrated" even while phoneme error kept falling. Stage 1 converges in about 1 h (T12) or 2 h (T15) on an RTX 4090 — [arXiv 2610.23175](https://arxiv.org/html/2610.23175) [verified]
- LightBeam, a memory-efficient CTC decoder for speech neuroprostheses — [arXiv 2603.14002](https://arxiv.org/html/2603.14002)
- FETTUCCINE, brain-to-text decoding on mobile devices — [arXiv 2611.18561](https://arxiv.org/pdf/2611.18561)
- End-to-End Intracortical Speech Decoding from Neural Activity — [arXiv 2605.24313](https://arxiv.org/pdf/2605.24313)
- A cross-species neural foundation model for end-to-end speech decoding — [arXiv 2511.21740](https://arxiv.org/pdf/2511.21740)
- "A generalizable speech neuroprosthesis" (bioRxiv, July 2026) — [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.07.23.739430v1.full) [HTTP 429; not read]

### Inferences
- With top B2T'25 entries near 1.5-2% WER on T15, the WER metric is close to saturated for this participant and dataset. The next useful differences are more likely to be latency, compute (the 300 GB 5-gram), stability across days, and knowing which sentences are wrong.
- Both benchmarks score WER only. None of them rewards calibration, selective prediction (risk-coverage) or error flagging. A track that does would be new.

### Gaps
- I found no official B2T'25 1st, 2nd or 3rd place team, method or exact WER. The Kaggle leaderboard and writeup pages did not render through fetch.
- I found no published "lessons learned" paper for B2T'25 comparable to arXiv 2412.17227.

## 3. Error detection, confidence, abstention, calibration and conformal prediction in BCIs

### Takeaway
Two directions are now concrete for human speech BCIs. (a) Neural error signals: speech motor cortex in T15 and T12 encodes whether a displayed decoded word is wrong. In real time this detected 76.5% of errors at an 8.5% false-positive rate (Hou et al. 2025 preprint). (b) Decoder calibration: CTC-trained brain-to-text decoders are overconfident at the word level. In an oracle analysis, calibrated uncertainty raised word-level error detection to AUPR above 0.96 (Huang et al., UCSD, NeurIPS 2025 workshop and bioRxiv 2026). I found no conformal-prediction or selective-prediction study on human intracortical speech or handwriting decoding. Conformal methods appear only in EEG, P300 and EMG work.

### Cited Findings
**Neural error signals in human speech motor cortex**
- Hou, Iacobacci, Card, Wairagkar, ..., Willett, Brandman and Stavisky, "Error encoding in human speech motor cortex" (bioRxiv 2025, preprint). Participants: T15 (4 arrays in ventral precentral gyrus) and T12 (2 in ventral precentral gyrus, 2 in area 44) — [PMC12259010](https://pmc.ncbi.nlm.nih.gov/articles/PMC12259010/); [bioRxiv](https://www.biorxiv.org/content/10.1101/2025.06.07.658426v1.full) [verified]
  - Sequential Feedback Task, closed-loop BCI (T15): error-versus-correct decoding beat chance from about 200 ms after the word appeared and peaked at 86.6% at 390 ms, with a 5% false-positive rate — [PMC12259010](https://pmc.ncbi.nlm.nih.gov/articles/PMC12259010/)
  - Word Copy Task, open-loop: peak 90.8% (T15, 460 ms) and 77.9% (T12, 430 ms). Error type (pseudoword, homophone or synonym) was decoded at about 59% in T15. Minimal pairs (one-phoneme difference) were not above chance — [PMC12259010](https://pmc.ncbi.nlm.nih.gov/articles/PMC12259010/)
  - Natural sentence copying, offline: 65.7% accuracy, with errors aligned to the word the participant was looking at — [PMC12259010](https://pmc.ncbi.nlm.nih.gov/articles/PMC12259010/)
  - Online prototype, Emphasized Feedback Task (T15): 79.5% of 254 decoded words classified correctly, detecting 76.5% of errors at an 8.5% false-positive rate, using the 300-550 ms window after display. No AUROC reported. The authors suggest these signals could trigger automatic deletion of a word or a decoding restart — [PMC12259010](https://pmc.ncbi.nlm.nih.gov/articles/PMC12259010/)
- Prior iBCI error-detection work cited there: Even-Chen et al. 2017, J Neural Eng (neurally driven error detectors for intracortical BMIs); Even-Chen et al. 2018, IEEE TBME (automatic error detection and undo); Wallace et al. 2023, J Neural Eng (error detection and correction with two finger groups) — [PMC12259010 reference list](https://pmc.ncbi.nlm.nih.gov/articles/PMC12259010/) [verified as cited; the original papers were not fetched]

**Calibration of brain-to-text decoders (human intracortical)**
- Huang, Narasimha, Patel, Sristi, Mishne and Gilja (UCSD), "Probabilistic Co-Control in Brain-Computer Interfaces: Uncertainty as a Control Signal in Brain-to-Text Decoding", bioRxiv 2026 (doi 10.64898/2026.04.02.715749), using the public T12 (19 days, 128 channels) and T15 (45 days, 256 channels) data — [bioRxiv full text](https://www.biorxiv.org/content/10.64898/2026.04.02.715749v1.full); [Sciety](https://sciety.org/articles/activity/10.64898/2026.04.02.715749) [verified, first 100k characters only]
  - Measures: frame-level ECE, resolution (RES) and AUPR, with correctness taken from a forced alignment. Word-level scores come from averaging frame probabilities over each word's span.
  - The baseline CTC decoder is overconfident. On T15, average frame confidence is 0.970 when correct and 0.817 when wrong. Frame AUPR: 0.211 (T15) and 0.387 (T12). Word-level ECE: 0.258 (T12) and 0.155 (T15). Word-level AUPR: 0.829 (T12) and 0.547 (T15).
  - Oracle experiments (not deployable): keeping the argmax fixed but making probabilities uncertainty-aware raised word-level error-detection AUPR to 0.992 (T12) and 0.962 (T15). It also improved top-K candidates and cut WER after the language model, by about 0.3-2.5 points for T15 and 4.2-7.9 points for T12, depending on the candidate set.
  - CTC versus frame-wise cross-entropy training: ECE 0.025 versus 0.051, with the CE model *under*-confident; PER 0.212 versus 0.232. Despite the worse PER, CE gained more from the language model (0.222 versus 0.184 WER reduction). A product-of-experts fusion of CTC and CE improved calibration.
  - Distribution shift, simulated with electrode dropout and a day-0 input layer applied to later days: the CTC model stayed overconfident as PER degraded, while the CE model lowered its confidence roughly in line. Per-day numbers were not given in the part I read.
  - Not tested: abstention policies and conformal prediction (the latter appears only in related work). Analysis is offline only.
- Earlier workshop version: "Prototyping Co-Control Brain-Computer Interfaces Through Brain-to-Text", NeurIPS 2025 "Data on the Brain and Mind" workshop (Huang, Narasimha, Patel, Mishne, Gilja). It argues that decoders should send uncertainty plus useful alternatives to the language model — [NeurIPS virtual page](https://neurips.cc/virtual/2025/131375); [OpenReview](https://openreview.net/forum?id=vECJkkSzEX) [verified abstract]

**Conformal prediction and selective prediction in BCIs (non-intracortical)**
- "From confidence to caution: conformal gating for cross-session motor imagery BCIs", J Neural Eng 2026. Compares threshold conformal prediction, RAPS, and Chow-style selective prediction for withholding commands under cross-session EEG shift. Ungated classifiers made confident wrong decisions 37.5% of the time on OpenBMI, and stricter calibration lowered the rate of decisions issued — [IOPscience](https://iopscience.iop.org/article/10.1088/1741-2552/aead26); [PubMed 42805221](https://pubmed.ncbi.nlm.nih.gov/42805221/) [search summary]
- A University of Michigan dissertation on Bayesian methods for BCIs builds a P300 speller with split-conformal confidence sets at the stimulus, half-sequence and character levels — [Deep Blue](https://deepblue.lib.umich.edu/items/dd83c82c-9b1a-4249-8fff-0ee8065ac87d) [search summary]
- "Confidence-Aware Neural Decoding of Overt Speech from EEG" (arXiv 2511.07890): deep ensembles, post-hoc calibration and an accept/abstain policy — [arXiv](https://arxiv.org/html/2511.07890v1) [search summary]
- MyoGestic (EMG): RAPS conformal sets; a set with one class counts as certain, and larger sets are filtered over recent windows — [arXiv 2408.07817](https://arxiv.org/pdf/2408.07817) [search summary]

### Inferences
- How deployed speech BCIs decide to output or retry: in the published T12 and T15 systems, the decoded sentence is shown and the user confirms, edits or retries. Nothing indicates the decoder abstains on its own based on calibrated confidence. This is inferred from what the papers report, not from an explicit methods statement I could check.
- Open problem: no study yet does selective prediction or conformal coverage on intracortical speech or handwriting data, with risk-coverage curves for WER at a given sentence coverage, and none measures calibration across days on real held-out days. The public T12 and T15 data (19 and 45 days) would support it directly. Conformal methods would need a variant that tolerates shift (weighted or adaptive conformal), because sessions are not exchangeable, as the EEG gating paper notes.
- Neural error signals (Hou et al.) and decoder or LLM confidence (Huang et al.) are separate sources of evidence. No paper has fused them.

### Gaps
- I did not fetch the Even-Chen 2017/2018 or Wallace 2023 originals. Even-Chen 2017 is, as far as I know, a monkey study, which needs confirming. I found no human cursor-iBCI error-signal paper in this search.
- No paper I found reports sentence-level LLM-rescoring scores (for example log-probability margins) used as confidence and checked for calibration on T12 or T15 data.
- The remaining 73k characters of the Huang 2026 bioRxiv paper (drift figure details) were not read.

## 4. Open code and compute to train the baseline decoder

### Takeaway
Both pipelines are public, with data on Dryad. Training the RNN baseline is light (a consumer GPU, on the order of hours). The 5-gram language model is the heavy part (about 300 GB RAM). I found no officially stated GPU-hour figure for the baseline.

### Cited Findings
- fwillett/speechBCI (T12, Willett 2023): RNN NeuralDecoder, compiled LanguageModelDecoder, notebooks, and data plus 3-gram/5-gram models on Dryad. No GPU or training time stated — [GitHub](https://github.com/fwillett/speechBCI) [verified]
- Neuroprosthetics-Lab/nejm-brain-to-text (T15, Card 2024, and the B2T'25 baseline): tested on Ubuntu 22.04 with 2× RTX 4090. The 3-gram language model needs about 60 GB RAM, the 5-gram about 300 GB, and OPT-6.7B rescoring a GPU with at least about 12.4 GB VRAM. Also needs Redis and Kaldi. Data is at [Dryad doi:10.5061/dryad.dncjsxm85](https://datadryad.org/stash/dataset/doi:10.5061/dryad.dncjsxm85), language models at [Dryad doi:10.5061/dryad.x69p8czpq](https://datadryad.org/dataset/doi:10.5061/dryad.x69p8czpq) — [GitHub](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text) [verified]
- The nearest published compute figure: BEST's stage 1 converges in about 1 h (T12) and about 2 h (T15) on an RTX 4090 — [arXiv 2610.23175](https://arxiv.org/html/2610.23175). The end-to-end BrainWhisperer branch runs in under 2 GB VRAM — [arXiv 2603.13321](https://arxiv.org/html/2603.13321)

### Inferences
- Training one baseline GRU or RNN probably takes a few GPU-hours on one modern GPU, based on BEST's convergence times and the small datasets (about 10k sentences). Ensembles of 10 seeds, as the B2T'24 winners used, multiply that by about 10. This is not stated by the authors.

### Gaps
- No official GPU-hour figure for either baseline in the READMEs I fetched.
