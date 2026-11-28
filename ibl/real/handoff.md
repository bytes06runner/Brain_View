# When can scientists trust a mouse-choice decoder?

Vision Neuro replays measured neural activity and tests when a population decoder is likely to misread a mouse's next left/right choice. The [recording atlas](../viewer/index.html) connects the source event times, estimated anatomy and behavioral outcome for each held-out trial. The original hardware question is whether a real failure of adjacent recording channels makes predictions unreliable.

## Six-phase status

| Phase | Status and evidence |
|---|---|
| 1. Allen feasibility | Complete. Across 153 visual-cortex units from three mice, an oracle could improve the training-only choice by 0.00427 nats per unit per presentation, below the prespecified 0.01 threshold. This triggered the IBL pivot. |
| 2. Establish IBL choice decoding | Complete. Two fresh development animals passed the training-selected decoder's 60% balanced-accuracy criterion. A fourth independently scored animal reached 62.14%. Performance varied widely across animals. |
| 3. Confirm actual electrode incidents | Open. All five affected-candidate trial windows retained voltage variation on each of the 32 inspected sites. No severe attenuation candidate was found on the 31 probes with evaluable AP RMS among 45 evaluation probes. Event times and affected sites corroborated by acquisition evidence are still needed. |
| 4. Test warnings | Ordinary error study complete on real validation trials. Hardware-specific sensitivity and false-alarm measurements depend on phase 3. |
| 5. Independent verification | Complete for reported results. Raw-event reconstruction, matched controls, provenance and numerical tie handling were checked independently. |
| 6. Scientist interface | Complete for the IBL study. Six mice, 4,716 sorted units, 718 held-out trials, movement-aligned replay, unit export and the original voltage audit. |

Four phases are complete for their stated deliverables. Two have outstanding work on the original hardware question. Phase 3 is the blocking step.

## Prospective reliability comparison

IBL's visual task alternates blocks that favor one stimulus side. This creates a concrete control for neural confidence: when the neural decoder chooses the side that the block makes less likely, does that disagreement flag errors? We prespecified two previously unused mice and a training-only fit. The use of the experimenter's block prior assumes access to the task design. The published movement alignment makes this a retrospective decoding study. [IBL task and primary analyses](https://doi.org/10.1038/s41586-025-09235-0) · [Study protocol](../reliability/protocol.md)

| Mouse | Units | Held-out trials / mistakes | Confidence AUROC | Disagreement AUROC | Combined AUROC | Errors caught, confidence / disagreement / combined |
|---|---:|---:|---:|---:|---:|---:|
| CSHL053 | 489 | 111 / 52 | 0.500 | 0.771 | 0.760 | 10 / 22 / 23 at 28 flags |
| KS014 | 790 | 116 / 8 | 0.549 | 0.808 | 0.856 | 3 / 7 / 6 at 29 flags |

AUROC measures how often a mistake receives a higher risk score than a correct prediction, with ties given half credit. Adding disagreement to neural uncertainty raised mean AUROC from 0.524 to 0.808 with equal weight per mouse. Of the 57 retrospectively highest-risk trials, the combined model identified 29 mistakes (51% precision), versus 13 (23%) for confidence alone. The disagreement rule also caught 29. Only eight errors occurred in KS014, so a single decision noticeably changes its error-recall estimate. The results support including disagreement as a baseline for future neural-decoder warnings. They do not establish model superiority over that baseline, generalization to other tasks, or an outage detector.

The independent review found floating-point asymmetry in the signed log odds of symmetric block probabilities. Quantizing log odds at 12 decimal places restores mathematical ties before the prespecified trial-ID tie break. The table uses the corrected scores. A real-data spot check and full verification are reproducible from [the verification program](../reliability/verify.py) and [trial-level results](../reliability/verification.json).

## Reproduction and remaining evidence

The two session keys, byte sizes and multipart checksums are in [the frozen manifest](../reliability/selected.json). From the project root, run the commands below. Dependency versions and model-selection details are in [the lockfile](../../requirements.lock) and [methods](methods.md). The viewer's guide includes build, browser and atlas validation commands. All plots and choices come from recorded data and trained readouts.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python ibl/reliability/run.py
    OPENBLAS_NUM_THREADS=1 .venv/bin/python ibl/reliability/verify.py
    .venv/bin/python ibl/viewer/atlas_build.py

A hardware-specific study needs timestamped, channel-resolved acquisition evidence overlapping behavioral trials, plus comparable unaffected trials across independent animals. It would then be possible to freeze a warning threshold and measure errors caught and false alarms on unseen incidents. The present two-probe audit leaves that part open. [Raw-voltage audit](status.md) · [Fourth-mouse replication](independent_review.md) · [Atlas verification and replay](../viewer/README.md)

## Paper audit update

The new exact-window analysis covered 4,800,032 candidate-channel samples across five validation trials. There were zero whole-window flat channels. In a broader evaluation-cohort search, 31 of 45 probes had usable AP RMS time series, and zero met the severe sustained attenuation rule. Fourteen probes lacked that data product. These negatives constrain one failure signature; physical failure positives and a prospective alarm evaluation are still outstanding. [Independent hardware audit](hardware_audit.md)

At equal review coverage, the block-disagreement and combined rules each caught 29 ordinary errors, with 18 shared. Thresholds chosen on training scores gave different review burdens and false-alarm counts. [Per-mouse operating points](../reliability/results.md)

![Real-recording audit figure](paper-audit.png)

**Figure.** (a) Within-animal error ranking on two previously unused mice. (b) Each point represents one evaluable probe's minimum across admissible channel-group and adjacent time-window pairs. Each group's score is the largest channel RMS ratio in that group over both windows. The dashed line marks the prespecified severe attenuation criterion. (c) The first trial in the voltage audit supplies an illustrative 10-ms raw AP clip on its middle-index candidate channel. The quantitative audit used all sites throughout each complete trial window. Panels summarize separate populations and analysis units. Rebuild with `.venv/bin/python ibl/real/audit_figure.py`. [Vector figure](paper-audit.pdf)

The separate [MICrONS synapse explorer](../viewer/cell.html) displays an electron-microscopy reconstruction from another animal. Its detections are anatomical reference material and contribute no subjects, observations or labels to the IBL analyses. [MICrONS data documentation](https://www.microns-explorer.org/cortical-mm3)
