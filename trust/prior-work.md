# Prior work and datasets for the decoder-trust study · 28 Nov 2026

This was a targeted search, not an exhaustive review. Searches covered web, DANDI API, GitHub and arXiv listings. Claims are limited to pages actually read or abstracts. The MINDFUL full text was behind a bot check and was not read.

## Closest work

| Work | Data | What it does | Relation to this study |
|---|---|---|---|
| [FALCON benchmark](https://snel-repo.github.io/falcon/) (Karpowicz et al., NeurIPS 2024 D&B; [paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8c2e6bb15be1894b8fb4e0f9bcad1739-Abstract.html)) | H1 human reach/grasp, H2 human handwriting, M1/M2 monkey, B1 bird | Standardized few-shot cross-day decoding. Reports a static Wiener filter losing up to 0.14 R² on H1 held-out days. | Supplies the real data, splits, binning and metric. FALCON scores decoders; it does not ask whether a decoder can predict its own accuracy. |
| [MINDFUL](https://pubmed.ncbi.nlm.nih.gov/39433844/) (Pun et al., Commun Biol 2024) | Two BrainGate2 participants, fixed decoders over 142 and 28 days | KL divergence between neural-activity distributions. Reported Pearson r = 0.93 and 0.72 with closed-loop performance. | Closest positive precedent for label-free trust. Our Gaussian-KL score is *inspired by*, not a reimplementation of, MINDFUL. It was not selected in development and is reported in `development.json`. |
| [HMM unsupervised recalibration](https://www.nature.com/articles/s41551-025-01536-z) (Nat BME 2025) | Five years of iBCI recordings | Target-inference recalibration. Distribution-matching approaches can compound errors over time. | Motivates comparing label-free adaptation against frozen decoding over time. |
| [Stabilizing BCIs via latent dynamics alignment](https://www.nature.com/articles/s41467-025-59652-y) (NoMAD, Nat Commun 2025) | Monkey motor cortex | Unsupervised alignment of latent dynamics across days | Stronger label-free adaptation baseline than our re-normalisation; not implemented here. |
| [Plug-and-play brain-to-text stability](https://arxiv.org/abs/2311.03611) | Human speech/handwriting iBCI | Language-model-based unsupervised updating | Communication-task analogue; outside this study. |
| [neurorecursion](https://github.com/sandeepvijayarao09/neurorecursion) (personal GitHub project, not peer reviewed) | FALCON H1 | Label-free agents adapt a frozen decoder. Mean R² −0.016 vs frozen −0.062 over 7 held-out days; CI spans zero. A label-free verifier was fooled on one day. | Independent sign that label-free self-assessment on H1 is fragile, consistent with our primary result. |
| [What balanced accuracy cannot identify…](https://arxiv.org/abs/2611.17925) (Xie & Wu, arXiv Nov 2026; abstract only) | EEG/ECG test-time adaptation | Two label-free monitors could not separate harmful from benign shifts. | Same direction as our negative primary result, different modality. |
| [NEDS](https://arxiv.org/abs/2504.08201) (ICML 2025), POYO/POYO+, NDT2/3, [multi-session RRR](https://ibl-neds.github.io) | IBL repeated-site mice and others | Multi-animal pretrained encoders/decoders | State of the art for the mouse side of this project. They need GPU training; a natural Kaggle job if the IBL line continues. |
| [IBL brain-wide map](https://doi.org/10.1038/s41586-025-09235-0) (Nature 2025) | 139 mice, Neuropixels | Brain-wide task variable encoding | Source of the existing mouse analyses. |

## Human datasets considered

| Dataset | Size | Fit for this project |
|---|---|---|
| **FALCON H1, DANDI 000954** — used | 0.1 GB | Real human intracortical data across 13 days with released labels for calibration splits. Chosen because it maps directly onto the project's decoder-reliability question. |
| FALCON H2 handwriting, DANDI 000950 | 1.2 GB | Sentence-level CTC decoding; more days. Good next human replication, but needs a sequence decoder. |
| Human MTL single neurons, recognition memory, DANDI 000004 (Chandravadi et al. 2020) | 6.2 GB | 1,863 neurons, 59 subjects, image stimuli. Best fit if the project returns to *vision*: image-category decoding from human concept cells. |
| Human Sternberg working memory, DANDI 000469 (Kyzar et al. 2024) | 9.8 GB | 1,809 neurons, 21 patients, image stimuli; includes a screening task. |
| Natural Scenes Dataset, THINGS-fMRI/EEG | Large | Human visual cortex at scale. NSD requires a data-use agreement; heavy compute, so Kaggle GPU. |

## Gap this study tested

None of the work we read tested, on open human data, whether a label-free score frozen in development predicts held-out decoder accuracy better than days elapsed. None compared drifted-channel removal against matched random removal on real drift. The preregistered answer on H1 is no for trust and no for triage. Label-free re-normalisation was the robust positive.
