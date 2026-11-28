# Predicting ordinary choice-decoder errors in two additional mice

The experimenter's block probability improved the ability to rank decoder errors in both additional recordings, compared with ranking by the decoder's own confidence. The average held-out AUROC across the two mice increased from 0.524 to 0.808, an absolute gain of 0.284. These numbers describe error ranking. The underlying choice decoder remained fixed.

| Recording | Held-out trials | Wrong choices | Neural balanced accuracy | Confidence AUROC | Block disagreement AUROC | Confidence + block AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CSHL053 | 111 | 52 | 51.43% | 0.500 | 0.771 | 0.760 |
| KS014 | 116 | 8 | 92.71% | 0.549 | 0.808 | 0.856 |

| Recording | Trials flagged per method | Errors caught by confidence (precision) | Errors caught by block disagreement (precision) | Errors caught by confidence + block (precision) |
| --- | ---: | ---: | ---: | ---: |
| CSHL053 | 28 | 10 (35.7%) | 22 (78.6%) | 23 (82.1%) |
| KS014 | 29 | 3 (10.3%) | 7 (24.1%) | 6 (20.7%) |

Of 60 errors, combining the two inputs found 29 and confidence alone found 13 under the same retrospective review budget of 57 trials. Simple disagreement between the neural prediction and the favored direction of the block also found 29. Its AUROC was higher than the combined method in CSHL053 and lower in KS014. These results support replication of the block-disagreement effect. They leave uncertain how much neural uncertainty adds beyond knowing the experimenter's block schedule. KS014 contributed just eight errors. Both training and scoring used each individual animal's sessions, so the results apply to within-animal readouts trained on distinct mice. Investigators had movement onset available for alignment and could rank each entire validation panel after the recording.

## Mechanism and existing work

The task alternates the probability of a left-side stimulus across blocks. Previous IBL experiments found that mice use stimulus history to estimate an unannounced block prior and measured its neural representations. Our score uses the schedule in the data file, an experimenter-known quantity. It asks whether disagreement between that schedule and a neural decoder predicts when the decoder gets the animal's recorded choice wrong. It cannot measure the animal's own inferred belief, identify a failed electrode or establish a new neural mechanism. [IBL prior representation study](https://www.nature.com/articles/s41586-025-09226-1) · [IBL brain-wide map](https://www.nature.com/articles/s41586-025-09235-0)

The signed disagreement feature multiplies the block log odds by a sign determined by the decoder's predicted side and the training-only relationship between block and choice. The error model combines disagreement and min(p, 1 − p) using L2-regularized logistic regression on out-of-fold training predictions. Official TS1 validation choices enter scoring only. AUROC compares scores for errors and correct trials, giving half credit to tied scores. The fixed review budget rounds one quarter of validation trials up. It breaks ties by trial ID. During review, complementary probabilities were found to differ by less than 10⁻¹⁵ in absolute computed log odds. The final implementation rounds log odds to 12 decimal places before ranking to preserve the specified tie handling.

## Independent checks and reproducibility

The cohort was specified in protocol.md before outcome scoring. An independent implementation in verify.py checked the deterministic session choice, multipart file hashes, all trial identities and official boundaries. It reconstructed each selected neural readout's training and validation probabilities from source spike timestamps and unit assignments, refit the two-feature error score, checked the trial-level outputs and calculated AUROC by explicit pairs of wrong and correct predictions. Validation included both block types in each animal. No simulated response or perturbation was used. These observations address ordinary prediction errors. Testing equipment failure still requires corroborated incidents with affected channel identities and times.

From the project root, run the following commands with the locked environment. The first retrieves the two public recordings if needed. Both operate on the predetermined sessions in selected.json.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python ibl/reliability/run.py
    OPENBLAS_NUM_THREADS=1 .venv/bin/python ibl/reliability/verify.py

The session CSV files contain trial-level scores. The matching JSON files contain aggregate results. verification.json records the independent replay.

## Operating thresholds and disagreement about individual mistakes

The two methods caught equal totals at the quarter-panel budget, but only 18 mistakes were common to both selections. Each method uniquely identified another 11. The simple disagreement score ties many trials within a block, so its equal-budget result depends on the prespecified trial-ID tie break.

As a post hoc sensitivity check, we set a cutoff for each method at the 75th percentile of that animal's training scores, retained ties, and applied the cutoff unchanged to validation. Confidence flagged 33 trials (13 errors, 20 false alarms). The combined rule flagged 44 (28 errors, 16 false alarms). Disagreement alone flagged 82 (44 errors, 38 false alarms). These operating points have different review burdens. The validation trials had already been analyzed when this check was designed. None of these counts measures a hardware alarm. Run `.venv/bin/python ibl/reliability/operating_point.py` for the per-mouse results, thresholds and discordant trial IDs. [Threshold audit](operating_point.json)
