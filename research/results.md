# Ten shared presentations bought little additional model-selection accuracy

**Feasibility decision — propose a pivot.** For these three mice, these fitted models and this 24-scene test panel, a perfect choice could improve on the training-only choice by just **0.00427 nats per unit per presentation** on average. The prespecified pilot threshold was 0.01. The two balanced repeat halves also fell below that threshold (0.00434 and 0.00475). This is a decision about the usefulness of further work on this model pair. A collaborator should choose a different threshold if their experiment values smaller gains.

## What was measured

The first three released brain_observatory_1.1 sessions by ID yielded three distinct NWB subject IDs. From 427 recorded VISp units, 153 passed QC and all 153 had a positive training response. Each recording contained 5,950 scene-table rows, including 50 blanks. Requiring a valid recording window left 5,179, 5,900 and 4,598 shared presentations respectively. The three retained repeat-count ranges were 38–49, 50–50 and 31–46 per image. Median recorded duration was 250.21 ms. Counts cover 30–230 ms after onset. The same actual presentation row supplies all responses for a shared query.

The fixed library contained 118 scenes. No pair met the prespecified downsampled pixel-distance duplicate threshold. The partition assigned 70 scenes to training, 24 to acquisition and 24 to scoring. Five-fold cross-validation chose the zero-cost model. The label “zero cost” excludes historical training trials. It measures additional candidate presentations. Model A uses orientation energy in two local hemidisks. Model B uses the local disk and an annulus. Both use eight inputs and three effective slope degrees of freedom. Local detail and context differ simultaneously, limiting attribution. Predicted count means are in spikes per 200 ms. Every acquired presentation costs one, independently of the number of neurons.

## Results across mice

| NWB mouse | Units | Split-half winner agreement | Training-only regret | Uniform at 10 | Noise-weighted at 10 |
|---|---:|---:|---:|---:|---:|
| 699733573 | 60 | 83.3% | 0.00465 | 0.00471 | 0.00434 |
| 703279277 | 52 | 69.2% | 0.00225 | 0.00361 | 0.00361 |
| 707296975 | 41 | 85.4% | 0.00590 | 0.00463 | 0.00451 |

At ten presentations the paired uniform-minus-noise-weighted contrast was **+0.000164 nat**, with a descriptive paired 95% t interval across three mice of **−0.000307 to +0.000634**. The corresponding equal-mouse noise-weighted advantage over training alone was 0.000113. Two mice improved on training alone and one worsened. A joint bootstrap resampling the same scene IDs across mice and resampling mice gave a 95% percentile range of −0.000257 to +0.000620 for the primary contrast. With three selected animals this is a sensitivity analysis. It cannot establish population equivalence. The full-evaluation oracle also uses finite recorded repeats and so has an uncertain ranking.

![Held-out regret against shared presentations per mouse](pilot-cost.png)

The lines average 24 paired trial draws. Shading spans their 10th to 90th percentiles within each mouse. Dashed lines are zero additional trials. Every fixed-budget point uses the shown number of distinct recorded presentations. Under the prespecified stopping surrogate all runs stopped at zero. The resulting 0.00427 regret is the measured cost of those decisions on the reference set. The adaptive and fixed schedules, all budgets and alternative references are in policy-summary.csv. Individual-neuron schedules are in each run's private-schedules.csv and spend a different physical budget if combined across units.

Split-half agreement averaged 79.3% with equal mouse weights. For 111 of 153 units the absolute local–context loss gap was below 0.01. At ten noise-weighted trials a given unit changed winner between two distinct draws with estimated probability 0.419 averaged across mice. The fixed-batch noise score uses each unit's training repeat variance. It reweights units across the population and has no scene-specific noise term.

| Equal-mouse mean held-out Poisson NLL | Nats per unit per presentation |
|---|---:|
| Training-mean count | 1.60223 |
| Local | 1.59978 |
| Local with surround | 1.59781 |
| Frozen ResNet18 features, fitted readout | 1.60737 |

Both primary models lost to training mean in mouse 699733573. The frozen benchmark also shows that a pretrained feature extractor with this readout confers no guaranteed benefit. In a control that permuted evaluation image identities jointly for all neurons, local-over-mean skill exceeded the 97.5th percentile of 999 permutations in all three animals. This tests stimulus association and permits poor absolute prediction. Full null distributions are in shuffle.csv.

## Scope and decision

The noise-weighted and uniform batches had similar costs and losses. The low headroom persisted on both repeat halves. Weak ranking stability in one animal adds uncertainty. More repeats could improve the reference ranking, but the measured room for improvement is already small relative to the declared criterion. This triggers the pivot branch of the protocol before confirmation, substantial compute or interface design. Remaining animals were never opened. No claim is made about transfer to fresh animals or scene libraries.

After removing each training scene's mean, the Spearman correlation between population count and running speed was 0.577, 0.458 and 0.480 in ascending session order. Corresponding correlations with session time were 0.212, −0.100 and 0.068. Movement and order therefore matter to interpretation. Replaying historical trials can compare decisions under a fixed bank of outcomes. Live recording would be needed to measure how rearranging stimuli changes those outcomes, and controlled surround manipulations would be needed to test mechanism.

**Decision requiring owner input.** The brief proposes IBL BrainWideBench as a different objective: assess whether a neural decoder flags unreliable behavioral predictions after contiguous channel loss, with equal-size random removal as the control. That study has not been started. The frozen pilot can be reproduced from README.md, research/pilot.md, research/config.json, the Allen release inventory, the lockfile and runs/. Animal and seed summaries are in animals.csv and each run's scores.csv.gz.
