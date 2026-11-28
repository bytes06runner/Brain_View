# How implanted BCIs stay working today, and where each approach breaks

Sources: our deep-research report ([reports/Human iBCI paper directions.md](../reports/Human%20iBCI%20paper%20directions.md)), a patent scan on 28 Nov 2026, and our own preregistered FALCON results. Patentability needs a professional prior-art search. This is a technical landscape, not legal advice.

## The patient problem

An implanted speech BCI is trained on hours of the user attempting to speak known sentences. The recorded signals drift from day to day: electrodes move micrometres, neurons die or appear, and gain and noise change. So the decoder slowly misreads the user. In Card et al. (NEJM 2024), T15's decoder kept 97.5% accuracy for over 8 months, but with continuing training data from copy-task sentences. Every minute a patient with ALS spends reading prompted sentences to recalibrate is a minute not spent talking to their family. A recent review names non-stationarity and recalibration burden among the persistent bottlenecks for intracranial speech BCIs ([arXiv 2609.36736](https://arxiv.org/pdf/2609.36736)).

## Existing approaches and their flaws

| Approach | Examples | What breaks |
|---|---|---|
| **Supervised recalibration** with new labelled sentences | Card 2024, Willett 2023, BrainGate clinical practice | Costs patient time every session; the user must read prompts. |
| **Day-specific input layers** fit with labels | Official T15 GRU (45 learned 512×512 affine layers) | A brand-new day has no layer until labelled data exist. |
| **Unsupervised distribution matching** | NoMAD, CycleGAN/ADAN, Degenhart 2020 stabilizer | On human FALCON H1, NoMAD (0.13) and CycleGAN (0.12) scored *below* a static Wiener filter (0.16). Wilson et al. 2025 report that distribution matching accumulates compounding errors over years. TCLA reports negative R² in 6.8–12.9% of session pairs. |
| **Task-structure inference** (HMM infers cursor targets, retrains) | Wilson et al., Nat BME 2025; patent PCT/US2023/070758 | Needs known on-screen targets. Speech has no target set to infer. |
| **Language-model pseudo-label self-training** | CORP (handwriting, NeurIPS 2023), ALIGN (speech, 2026) | Wrong pseudo-labels feed back into training. CORP's authors flag failure under large non-stationarity, and ALIGN's pseudo-labels reportedly turn systematically wrong at high error. Neither has a mechanism that bounds how many wrong labels get in, or rolls back. |
| **Historical-data decoders** | Battelle US 11,752,349 (more than 2 years of data) | Reduces setup, but still decoder-centric; no online guarantee. |
| **Bigger pretrained models** | NDT3 (2,000 h, 30+ subjects) | The authors state scaling "seems unlikely to resolve limitations stemming from sensor variability". |
| **Label-free drift monitors** | MINDFUL (KL divergence); our median rate shift | Ours: ρ = −0.88 in development but −0.015 on later human days (preregistered). Input drift is a misleading proxy for decoder health. |
| **Simple re-normalisation** | Jarosiewicz 2015-style re-centering | A robust win in our FALCON study (R² 0.03 → 0.18, 14/14 blocks), but it only fixes offset and scale, not mixing between channels. |

## The opening

Every self-correcting method above either corrects only the input statistics (cheap, but partial), or retrains on its own outputs with no control on error feedback (powerful, but unsafe). The combination nobody has demonstrated on human speech is a three-step recipe:

1. **Measure what drift actually looks like** in human speech cortex over 20 months: how many dimensions it occupies and how fast it moves.
2. **Correct only that structure** from unlabeled data. A low-dimensional correction is far harder to corrupt than a full retrain.
3. **Admit the decoder's own outputs as training labels only when a statistical test bounds their error rate**, with an automatic rollback if held-back checks show harm.

The aim is a speech BCI that maintains itself from everyday use, with a stated probability of never doing worse than the frozen decoder. Steps 1–2 are testable today on T15's 45 sessions with the released model and no GPU. Step 3 needs Kaggle training.
