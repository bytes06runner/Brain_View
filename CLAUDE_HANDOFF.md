# Vision Neuro — continuation handoff

## Latest update · 29 November 2026: human speech BCI paper (`paper/`)

**Newest (29 Nov, ~09:40 UTC).**
- **E15 (A2 tuned recipe), T15 sessions 18–44:** frozen 0.615; supervised 0.300; sup20 0.459 (50% of the gap); selfcal −1.2%; selflex +0.2%; naive −13.5%, harming 22/24 sessions; ask20 44.6%, asking on 21/24 sessions (ran without its lexicon filter, a disclosed deviation now fixed). Results: `paper/results/t15_arms_v4_A2/`.
- **E16 (H2 replication), done:** Q1 drift 21.5×, replicated. Q2 criterion met, but only 3/150 sentences admitted because the decoder abstains. Q3 gated arms are safe but useless. Secondary (A2 recipe): supervised 0.463 → 0.234; naive harms 9/11; one accepted bad pseudo-label in selfcal worsened 7/11. Results: `paper/results/h2_run1/`.
- **Paper draft:** `paper/draft.md`, with Figures 1–2 (`fig_drift.py`, `fig_arms.py`).
- **Blocked:** the label-budget job (amendment A3, built in `paper/kaggle/kernel_experiments`, arms `supervised` + `bud{5,10,20,40}_every{1,2,4}`, A2 recipe fixed). Kaggle answered "Maximum weekly GPU quota of 30.00 hours reached". Push with `data/kaggle-cli/bin/kaggle kernels push -p paper/kaggle/kernel_experiments --accelerator NvidiaTeslaT4` when the quota resets, then `SKIP=3 .venv/bin/python -I paper/analyse_arms.py <dir>`. Check: bud20_every1 should reproduce sup20, 0.459.

**Earlier (29 Nov, ~06:40 UTC).**
- **E14, negative:** the label-free arms recovered ≤ 2.7% of the frozen→supervised gap. selflex never harmed a session; selfcal harmed 2 and naive 4. With 20 labels, 38% was recovered. Even the supervised reference was weak (about 15 Adam steps per session). Results: `paper/results/t15_arms_v3/`.
- **Amendment A2** (hash-stamped in `paper/chrono_amendment_A2.sha256`): the update recipe is tuned on sessions 15–17 with supervised labels (18-config grid) and the headline is reported on 18–44. It also adds an exploratory `ask20` arm, and caps jobs at two per GPU. Kaggle `t15-chrono-experiments` v4 was pushed ~06:20 UTC; download it to `data/t15_chrono/exp_v4`, then run `SKIP=3 .venv/bin/python -I paper/analyse_arms.py data/t15_chrono/exp_v4/vn/paper`.
- **Viewer:** `ibl/viewer/speech.html`, with data from `paper/speech_viewer_build.py <results_dir>`; preview screenshot taken with headless Chrome. The README leads with it.
- **Git:** commits and pushes go to `brainview` (public). **No Claude co-author trailers**: history was rewritten to remove them, and the local backup is `backup/before-attribution-rewrite`.

**Read first:** [plan](paper/PLAN.md), [lab notebook](paper/NOTEBOOK.md) (E0–E16), [T15 protocol](paper/chrono_protocol.md) with [amendments](paper/chrono_amendments.md), [H2 protocol](paper/h2_protocol.md), [prior art and patents](paper/landscape.md).

**Question.** Can an intracortical speech BCI keep itself calibrated from the patient's everyday attempts, with a guarantee it does no harm, and ask for a short recalibration only when it must?

**Data.** T15 (Card et al. NEJM 2024, Dryad CC0): 45 sessions over 611 days. Every file is SHA-verified (`paper/t15_hdf5.sha256`).

**Done:**
- **Chronological decoder.** The official GRU was trained on sessions 0–14 only (days 0–65), on Colab and then Kaggle. Val PER 0.107; checkpoint sha ffb61f3b, local copy at `data/t15_chrono/model/`.
- **Frozen through day 611.** PER rises from 0.108 to **0.575**.
  - Reproduced sentence-for-sentence locally.
  - Confirmed by an independent re-implementation (`paper/verify_frozen.py`, 1,426/1,426).
- **Confidence under drift.** The calibration-tuned confidence threshold admits 41% error against a 10% target.
- **Other label-free signals.** No per-sentence signal (entropy, CMU lexicality, emission rate) finds clean pseudo-labels after about 50% error.
- **Session monitor.** Session-level entropy flags 22 of 24 bad sessions with no false alarms.

**Pending on Kaggle.** Kaggle is shared with the user's other projects; run one job at a time and push with a retry loop.
1. **`srijeetbanerjee/t15-chrono-experiments`.** Arms naive, selfcal, selflex (exploratory, A1), supervised and sup20, run concurrently on 2×T4.
   - Outputs: `selfcal_<arm>.csv`, one row per session (frozen, before, after, admitted pseudo-label error, gate stats).
   - The first try crashed: cuDNN needs train mode for RNN backward. That is fixed and verified.
2. **`srijeetbanerjee/h2-chrono-replication`** (`paper/kaggle/kernel_h2`), the confirmatory replication on T5 handwriting.
   - It downloads and hash-checks DANDI 000950, trains 2 capacities, selects on calibration val only, then runs frozen plus 4 arms.
   - Smoke-tested locally on CPU.

**Rules kept.** Real data only. Protocols are hash-locked before each confirmatory run, with deviations recorded as amendments. Official test splits are unused. Nothing is pushed to the public GitHub without the user's OK.

## Earlier update · Claude session, 28 November 2026

**Read first:** [project review and rating](research/claude-review.md) · [decoder-trust results](trust/results.md) · [protocol](trust/protocol.md) · [amendment](trust/amendments.md) · [prior work and datasets](trust/prior-work.md) · viewer page `ibl/viewer/trust.html`.

**What changed.** Claude took over from Codex, reviewed the whole codebase, UI and literature, and rated the project. Rigor 9/10. Scientific novelty so far 3/10. Breakthrough potential on the mouse hardware-outage track 2/10, because there is no corroborated outage data. Recommendation: keep the infrastructure and decoder-reliability theme, park the mouse outage line, and move the question to chronic **human and monkey** arrays, where recording drift is routine and labelled data are open. A preregistered study was then run in `trust/` on FALCON H1 (one human participant, 176 ch) and M1 (one monkey, 64 ch):

- **Primary failed.** A label-free trust score (median per-channel rate shift) chosen in development (ρ = −0.88) did not predict held-out human accuracy (ρ = −0.015, p = 0.48). Elapsed days did not either. The development correlation was confounded by training-set size. This is a reportable methodological negative.
- **Robust positive.** Re-normalising inputs with the new day's own unlabeled statistics raised mean R² from 0.033 to 0.176 (human, 14/14 blocks, p = 0.00012) and from −1.81 to 0.42 (monkey, 3/3). This is a known technique, now replicated across species on open data.
- **Drifted-channel removal ≈ random removal.** Human +0.004 (p = 0.057); monkey −0.016. This answers the original brief's control on real drift.
- **Verification.** `trust/verify.py` (separate implementation) reproduces human numbers within 0.0005 R² and monkey within 0.009. It caught a real bug first: M1 stores unsorted spike times, which the main loader mis-binned. That was fixed under Amendment 1; no frozen choice changed and H1 was unaffected. The older Allen/IBL pipelines already guard sortedness.

**Reproduce (CPU, ~15 min):** `.venv/bin/python trust/fetch.py h1 m1`, then `trust/develop.py`, `trust/evaluate.py`, `trust/verify.py`, `trust/viewer_build.py` (prefix `OPENBLAS_NUM_THREADS=8 .venv/bin/python`). Raw data goes to `data/falcon/` (0.4 GB, git-ignored). Serve the viewer with `.venv/bin/python -m http.server 8765 --bind 127.0.0.1 --directory ibl/viewer` and open `/trust.html`.

**Next, in order.** (1) Scale the trust question: add FALCON H2 (human handwriting, many more days) and M2. Swap in a pretrained neural model (NDT2/POYO-style) trained on Kaggle GPU, and test whether model uncertainty succeeds where rate statistics failed. Freeze before scoring, as here. (2) Stronger label-free adaptation baselines: NoMAD/latent alignment and HMM recalibration. Submit to FALCON's blinded EvalAI split for an external score. (3) Human vision: DANDI 000004 / 000469 human MTL single neurons viewing images. Image-category decoding plus the same trust framework would bring the project back to vision with real human data.

**Housekeeping.** `transfer/check_snapshot.py`, cited below, does not exist in this checkout (`transfer/` is empty). The project, including the trust work, is pushed to the public GitHub repository https://github.com/bytes06runner/Brain_View (remote `brainview`, branch `main`) at the user's request. `data/` and `.venv/` stay local (git-ignored). `.claude/launch.json` holds the desktop viewer preview config.

---

## Codex-era handoff (history, still accurate for the mouse work)


**28 November 2026 · Scientific and software baseline** `3109033ea015a8741c86bdad8b1cd5afb12224d9` on local branch `main`. The original checkout is `~/Desktop/vision_neuro`. The portable archive contains a source snapshot and derived results. Paths below are relative to the project root.

## Start here

**Current decision.** Four of six IBL phases have delivered their stated outputs. Two remain open for the hardware question. We can reproduce when a neural choice decoder makes ordinary errors in the measured mice. We have zero corroborated hardware outages in the scored windows. A breakthrough, population-wide generalization, or an effective outage alarm would exceed the evidence. The best next use of effort is securing independent incident evidence. Additional model fitting on the same six mice cannot supply it.

**First session.** Read this file, run the quick audit below, and inspect the hardware audit. Then produce a channel-by-time evidence inventory for one genuinely new candidate source. Return a decision on whether it can support the next experiment, with the source and identifiers. Preserve the frozen baseline alongside new work. If only the handoff text is available, start with the protocol and evidence requirements and identify which artifacts you need to inspect.

**User's working requirements.** Use measured data, report missingness and contradictory outcomes, verify numbers independently, preserve downloadable provenance, and keep code and work products in the project folder. Use the published validation splits and keep the official test labels sealed. Use the private local workflow; the user has not requested public release or contact with outside labs. The original brief is design history. The user approved the IBL pivot and subsequently required real measurements for current research. The Allen acquisition UI specification and early artificial dropout masks belong to earlier branches of the work.

## What happened and why

1. **Allen visual-cortex pilot.** Three mice contributed 153 QC-passing VISp units (60, 52, 41). The question was whether acquiring additional natural-scene presentations would let us choose better encoding models. Perfect model selection offered mean headroom of 0.00427 nats/unit/presentation, below the 0.01 gate. The paired advantage of noise-weighted over uniform selection at ten presentations was about 0.000164 nat, with a descriptive three-mouse interval spanning zero. The team pivoted. The original ledger, fits, split-half checks and review are retained. [Pilot findings](research/results.md) · [Independent Allen audit](audit/independent.md)
2. **Early IBL engineering pilot.** A short adaptation of a released NDT Stitch checkpoint used 96 clean training trials in one session. The clean classifier chose the same side on 119/120 validation trials. The nearby-channel and random masks removed unequal numbers of spikes. These historical perturbations provide neither biological outage labels nor benchmark superiority. The project moved to clean, training-selected within-session neural readouts. [Historical experiment](ibl/results.md)
3. **Real-recording study.** We trained one balanced L2 logistic choice decoder per session. It predicts left/right from population spikes before the measured movement onset. Feature and regularization choices used training trials only, with three chronological folds and a 20-second exclusion margin. All six chose the last 100 ms over a whole-second count or ten consecutive bins. The one-second replay window in the UI is longer than the winning model's input. Known movement onset makes the analysis retrospective. Trials are repeated observations within animals. [Protocol](ibl/real/plan.md) · [Methods](ibl/real/methods.md)
4. **Hardware evidence and warnings.** We investigated candidate episodes with reduced sorted spiking, independently checked the synchronized raw voltage, and searched the wider evaluation inventory for severe sustained attenuation. A separate, prespecified comparison tested ordinary prediction errors in two unused animals. These experiments have distinct cohorts, labels, denominators and conclusions. [Exact hardware audit](ibl/real/hardware_audit.md) · [Warning protocol](ibl/reliability/protocol.md)
5. **Scientist interface.** We built a local offline replay and an anatomical reference viewer. The former uses measured IBL spike times and Allen reference meshes. The latter uses independently matched structural annotations from MICrONS. No neural transmission time was measured between the displayed EM contacts. [Viewer guide](ibl/viewer/README.md)

## Six-phase ledger

| Phase | Completion and evidence | What remains |
|---|---|---|
| 1. Feasibility | Complete. Allen pilot, independent rescore, decision to pivot. | Reopen only for a genuinely new hypothesis. |
| 2. Clean decoding | Complete for the declared development check. Both fresh development mice cleared 60% balanced accuracy and above-chance recall in both classes. | Wider generalization is a separate study. |
| 3. Actual acquisition incidents | Current available-data screen complete, scientific milestone open. Two flagged probes underwent exact trial-voltage inspection; 31/45 evaluation probes had analyzable AP RMS. | Corroborate a real, channel-resolved incident overlapping a choice trial, with clock alignment and a physical site map. |
| 4. Warning evaluation | Ordinary-error experiment complete. Hardware-specific experiment blocked by phase 3. | Freeze the hardware endpoint and threshold; evaluate on independently labeled affected and unaffected trials. |
| 5. Independent verification | Complete for reported results. Raw-event replay, probability reconstruction, voltage/chunk verification, threshold checks, viewer export and clean-checkout tests performed. | Independently audit any *new* cohort or endpoint. |
| 6. Research UI | Complete for the current scope. Atlas, recordings, raw clips, exports, paired synapse explorer and source-backed tests delivered. | Extend after verified new evidence changes the scientific views. |

A publication-ready manuscript, external biological replication and peer review remain outstanding. A percentage or a completion date for the hardware study is not defensible until an admissible incident dataset exists.

## Cohorts and measured results

| Role | Mouse | Train / validation | Sorted units | Validation balanced accuracy |
|---|---|---:|---:|---:|
| Initially inspected, development | NR_0024 | 255 / 120 | 1,208 | 53.67% |
| Fresh development | ZFM-02370 | 295 / 146 | 518 | 72.19% |
| Fresh development | NYU-11 | 211 / 98 | 898 | 70.34% |
| Independent, unchanged decoder procedure | NYU-30 | 250 / 127 | 813 | 62.14% |
| Prospective ordinary-error study | CSHL053 | 227 / 111 | 489 | 51.43% |
| Prospective ordinary-error study | KS014 | 283 / 116 | 790 | 92.71% |

Six mice, 4,716 units and 718 validation trials in the atlas. Each `ibl/real/<session-UUID>/results.json` maps subject to session, selected features, checksum, counts and confusion matrix. The four initial recordings have 491 validation trials; the two later recordings add 227. NYU-30's training-defined confidence warning caught 10/48 errors and flagged 11/79 correct predictions. Its behavioral-prior-only choice readout reached 73.24% balanced accuracy. Treat the animal as the replication unit. [Fourth-mouse verification](ibl/real/independent_review.md)

**Two-mouse error-ranking endpoint.** The base warning uses min(p, 1−p), where p is the neural probability of a left choice. The simple control tests whether the predicted side conflicts with the experimenter's block prior. A two-feature logistic model combines uncertainty and signed block log odds using out-of-fold training predictions. AUROC measures error ranking; balanced accuracy measures choice classification. Equal-mouse mean error AUROC rose from 0.524 for confidence to 0.808 combined. CSHL053 had 52 errors in 111 trials; KS014 had only eight in 116.

| Mouse | AUROC, confidence / disagreement / combined | Fixed review budget | Errors caught, same method order |
|---|---|---:|---|
| CSHL053 | 0.500 / 0.771 / 0.760 | 28 | 10 / 22 / 23 |
| KS014 | 0.549 / 0.808 / 0.856 | 29 | 3 / 7 / 6 |

Combined and disagreement each caught 29/60 errors within 57 reviewed trials; confidence caught 13. Only 18 errors were common to combined and disagreement, with 11 unique to each. The quarter-panel budget is retrospective and the discrete disagreement score has many ties. A post hoc training-percentile analysis gave different review burdens: confidence flagged 33 (13 errors, 20 false alarms), disagreement 82 (44 errors, 38 false alarms), combined 44 (28 errors, 16 false alarms). The experimenter knows the block schedule; an animal's internal belief is a different quantity. The results support a task-aware baseline. They leave incremental benefit over simple disagreement uncertain. [Per-trial results and interpretation](ibl/reliability/results.md) · [Operating points](ibl/reliability/operating_point.json)

**Hardware endpoint.** Both manually flagged evaluation probes had real reductions in detectable spiking. NR_0024 hardware trials 313, 314 and 316 and NYU-65 trials 303 and 304 overlapped candidate periods. Join on session UUID and probe ID: the NR_0024 hardware recording is a different session from its decoder recording. Exact-window checks covered 150,001 time samples per candidate channel across the five windows, or 4,800,032 channel samples across 32 sites. No candidate site stayed digitally flat for more than eight samples (0.267 ms at 30 kHz). The broader screen covered 31 probes in 20 sessions and 11 mice, with 67,068 AP RMS rows. Fourteen of 45 probes lacked usable AP RMS at the searched location. Zero qualifying groups met the existing rule: all 32 consecutive sites below 20% of their own median across two adjacent sampled windows while global relative amplitude exceeded 50%. The closest group maximum was 0.637. The 23.6 million overlapping group/time comparisons are dependent. Neither a negative screen nor persistent voltage variability proves healthy neural coupling. **Outage sensitivity and false-alarm rates are unestimated, not zero.** [Raw evidence](ibl/real/trial_voltage.json) · [Per-probe screen](ibl/real/eval_attenuation.json)

## Files and evidence boundaries

| Start here | Contents and use |
|---|---|
| [Original brief](Vision_Research_Desktop_Brief.md), [current handoff](ibl/real/handoff.md) | Original aims, latest scientific decisions and paper figure. Earlier README/status entries that call the fourth-mouse replication pending are historical. |
| `src/`, `pilot`, `research/`, `runs/`, `audit/` | Allen ingestion, stage runner, decisions, fits, ledgers, independent checks and provenance. |
| `ibl/eval_inventory.json`, `ibl/fetch.py`, `ibl/session_audit.json` | Benchmark object keys, sizes, multipart ETags, verified download implementation and pinned upstream revision. |
| `ibl/real/clean.py`, `replicate.py`, `verify.py` | Decoder training, cohort selection and independent raw-event probability reconstruction. Predictions and model arrays are stored under each session UUID. |
| `ibl/reliability/{selected.json,protocol.md,run.py,verify.py,verification.json}` | Frozen follow-up selection, fit and independent scoring. The session CSVs contain trial-level outcomes and scores. |
| `ibl/real/{trial_voltage.py,verify_trial_voltage.py,eval_attenuation.py,verify_attenuation.py}` | Exact trial join and raw sample decode, second implementation, cohort screen and separate verification. |
| [Paper figure](ibl/real/paper-audit.pdf), `ibl/real/audit_figure.py` | Rebuildable three-panel figure. The EM pair is illustrative anatomy, outside the IBL study denominator. |
| [Recording atlas](ibl/viewer/index.html), [synapse explorer](ibl/viewer/cell.html), [older evidence view](ibl/viewer/analysis.html) | Keep HTML, JS and CSS together. Open locally. Viewer supports unit selection, measured spikes, trial replay, CSV and five native voltage clips. Earlier evidence raster samples 32 units; atlas covers all units. |
| `ibl/viewer/{atlas_build.py,microns_build.py,verify_coordinates.py,contact_check.py}` | Anatomical acquisition/build and verification. MICrONS focal cell has 3,180 annotated contacts; 11 are matched on its displayed partner (9 incoming and 2 outgoing). Cells were selected to illustrate connectivity. |

The atlas's 3,111,145 displayed spike events were checked against HDF5 at microsecond rounding. Every exported waveform was checked against the stored spike template and every localized unit against the nearest Allen 25 µm atlas label. A marker is an estimated recording site. Multiple sorted units can share it. Waveforms are independently scaled templates; the five independent hardware clips show unfiltered ADC samples at native 30 kHz. The synapse view is static EM anatomy from a separate specimen. [Figma design reference](https://www.figma.com/design/DhIWKy8COiXIYmZ8nXJz1M?node-id=3-8) · [MICrONS source](https://tutorial.microns-explorer.org/examples/skeleton_load_and_generate.html)

## Verification and setup

**Portable first check.** From the extracted project root, run the following with standard Python 3. It reads saved artifacts and requires neither network nor scientific packages. Expect 6 recordings, 4,716 units, 718 trials, and warning catches of 13 / 29 / 29 with 18 shared between disagreement and combined. This checks derived records. Raw-source verification is the next level.

```bash
python3 transfer/check_snapshot.py
```

**Original Mac with cache.** The validated environment is Python 3.12 under `.venv`. The local `data/` cache currently occupies about 14 GB including staging and review copies. Do not discard it. From the original project root:

```bash
.venv/bin/python ibl/real/verify.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python ibl/reliability/verify.py
.venv/bin/python ibl/reliability/operating_point.py
PYTHONPATH=data/ibl/deps .venv/bin/python ibl/real/verify_trial_voltage.py
.venv/bin/python ibl/real/verify_attenuation.py
.venv/bin/python ibl/viewer/verify_coordinates.py
PYTHONPATH=data/ibl/browser-tools .venv/bin/python ibl/viewer/contact_check.py
PYTHONPATH=data/ibl/browser-tools .venv/bin/python ibl/viewer/atlas_check.py
PYTHONPATH=data/ibl/browser-tools .venv/bin/python ibl/viewer/browser_check.py
```

Some checks regenerate reports or screenshots; use a working copy when comparing the baseline. Browser checks use Playwright and installed Chrome. The four-mouse warning report and two-mouse follow-up have different cohort definitions. Preserve their manifests.

**New machine.** The ZIP includes project code, fitted outputs, ledgers, reports and working offline viewers. It omits raw caches, virtual environments, Git history, untracked run/install logs and account metadata. It is a snapshot, not a fully provisioned machine. First use the portable check. For raw-source work, copy the existing cache through an authorized private channel or rebuild the needed subset:

1. Set up Python 3.12 and the scientific packages in `requirements.lock`. The lock covers the core environment. QC libraries, atlas tools and browser tools were installed separately. See [real-recording setup](ibl/real/README.md) and [viewer setup](ibl/viewer/README.md). Resolve platform-specific wheel availability before assuming another OS reproduces the original environment.
2. For the benchmark metadata, place the upstream IBL repository at `data/ibl/upstream` using revision `a60f41fbeb192dc17690fa475884bb4b40790d86`. Use the cohort's six UUIDs from `ibl/real/*/results.json` and the matching entries from `ibl/eval_inventory.json`; download with `ibl/fetch.py`'s `session_file(*entry)`. The downloader checks byte size and multipart ETag. Do not select six new mice by sorting all files. [Benchmark code](https://github.com/brainbench-org/ibl-bwb)
3. For AP voltage and QC, retrieve the release aggregate, per-probe objects, channel map and clock sidecars recorded in the QC guides and JSON manifests. For anatomical work, follow the viewer build and Allen annotation download commands. The two MICrONS HDF5 URLs and SHA-256s are pinned in `microns_build.py`. Full raw replay requires these separate inputs even though the viewer opens offline.
4. To serve locally after extraction, run `python3 -m http.server 8000 --bind 127.0.0.1 --directory ibl/viewer` and open the local server. The original browser port is incidental. No Kaggle or API credential is required for the packaged artifacts or the public IBL and MICrONS checks described here.

## Next work, in order

**A. Close the hardware evidence gap (highest priority).** Start from `ibl/real/eval_attenuation.json`. Make a per-probe inventory of the 14 missing AP summaries and which lack timestamps, alternate release objects or usable raw AP data. Search independently documented acquisition faults or public synchronized channel-resolved evidence. Record the dataset release, session, probe, raw site list, physical shank/row/column, incident start/stop and clock, source hashes, contemporaneous unaffected channels, and exact overlap with behavioral trials. Keep adjudication independent of trial-choice labels and warning outputs. A newly found artifact or a quiet cell is a candidate until independently corroborated. Deliver a source-linked candidate ledger even if the search yields zero positives.

**B. Conditional hardware experiment.** Only after obtaining credible incidents, freeze cohort selection, biological units, incident definition, negative/control selection, analysis windows, warning scores, threshold and missing-data exclusions before scoring held-out animals. Align clocks, check geometry and reconstruct raw samples. Report number of incidents and independent animals, error counts, true and false alerts, missed events, sensitivity, precision, false-alarm denominator and per-animal uncertainty. Compare with confidence and simple block disagreement. Distinguish one acquisition incident spanning many trials from multiple independent incidents. If evidence stays insufficient, document that finding and leave the hardware claim open.

**C. Separately replicate ordinary-error ranking.** If pursued, identify previously unexamined mice and preferably labs without using validation outcomes. Prespecify a fixed alert policy and the control for tied block scores, use appropriate uncertainty at the animal level, reserve an untouched confirmation cohort, and report each animal including poor decoders. Test whether adding neural confidence improves on block disagreement at comparable review burden. The six analyzed sessions are already seen. More post hoc analyses there are sensitivity checks. Changing the primary scientific aim from equipment failure to ordinary reliability is a decision for the project owner.

**D. Prepare the paper around what survives verification.** Build a claims-to-evidence table, Methods and data availability sections, a flow diagram with missing probes, and figures regenerated from the saved code. Report the within-animal fitting, known movement alignment, convenience selection, limited animal count, eight errors in KS014, missing AP summaries and the gap between a low-spiking period and confirmed hardware failure. Keep modality, specimen and session identifiers on each visual. Have an independent reviewer reproduce a headline from raw data and review the manuscript wording before submission. [IBL primary study](https://doi.org/10.1038/s41586-025-09235-0) · [Prior representation study](https://www.nature.com/articles/s41586-025-09226-1) · [IBL release documentation](https://docs.internationalbrainlab.org/notebooks_external/2025_data_release_brainwidemap.html)

## Paste into the next Claude session

> Continue Vision Neuro from the attached CLAUDE_HANDOFF.md and the project snapshot, or from ~/Desktop/vision_neuro if you have authorized local access. Start by identifying which files and execution capabilities are actually available. Run transfer/check_snapshot.py if possible and report what you reproduced versus what comes from the handoff. Then work on phase 3, beginning with the 14 evaluation probes missing AP RMS and independently documented channel-resolved incidents. Produce a provenance-backed candidate ledger and verify actual trial overlap before making any hardware claim. Preserve the baseline, keep official test labels sealed, use measured data, and distinguish spike loss, ordinary decoding errors and confirmed hardware failures. Keep the MICrONS structural viewer separate from the IBL firing data. Continue into phase 4 only when appropriate evidence exists. Report progress, limitations, changed files and exact verification commands. If you have documents only, identify the specific missing input and do the evidence review you can support.
