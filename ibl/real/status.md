# Phase 3 milestone · 27 November 2026

Historical milestone. See [the current research handoff](handoff.md) for subsequent recordings, audits and the 3D atlas.

**Two phases complete; four remain including the current phase.** The clean decoder passed the development criterion on both fresh sessions. The next scientific requirement is event-level evidence that a group of recording channels actually failed during a behavioral trial. Neither inspected candidate has met that requirement.

| Phase | Evidence or deliverable | Status |
|---|---|---|
| 1 | Allen pilot, independent recomputation, decision to pivot | Complete |
| 2 | Clean behavior decoding on fresh recorded mice, including minority-class recall | Complete for development |
| 3 | Localize genuine incidents and corroborate them against raw voltage or acquisition logs | Active; no confirmed positive yet |
| 4 | Measure warning sensitivity, false alarms and calibration on real affected trials | Requires phase 3 positives |
| 5 | Independent biological replication, software audit and scientific report | Pending |
| 6 | Figma design and tested scientist-facing replay/analysis interface with accessible motion | Pending |

## Clean choice decoding

Each model had access to the same training/validation trials within a session. The published experiment supplied the 100-ms pre-movement window. Training-only selection preferred it in all three mice. The two fresh validation sessions both met the declared floor of 60% balanced accuracy and greater than 50% recall for each choice. The previously inspected session performed poorly. The table gives balanced accuracy in percent.

| Mouse | Train / validation | Full second | Selected neural | Task prior alone | Prior + neural, exploratory |
|---|---:|---:|---:|---:|---:|
| NR_0024, development | 255 / 120 | 61.9 | 53.7 | 79.9 | 78.2 |
| ZFM-02370, fresh | 295 / 146 | 57.9 | 72.2 | 76.6 | 77.1 |
| NYU-11, fresh | 211 / 98 | 61.3 | 70.3 | 76.9 | 82.6 |

The final two columns address whether brain activity adds information over the probability structure of the task. Adding the neural prediction improved on the task-only predictor by 0.4 and 5.7 percentage points on the fresh panels and decreased accuracy by 1.7 points in the development mouse. These are exploratory comparisons following inspection of development results. They establish neither population-level superiority nor online prediction. The decoder uses measured movement onset to align inputs. An independent calculation read real spike events and saved weights to reconstruct all 364 selected-model validation probabilities, with maximum absolute discrepancy below 0.000001.

![Choice decoding on three mice](choice-decoding.png)

## What the recording-quality evidence supports

* The public trial table has 295,920 rows across 459 sessions; 2,513 trials have the publisher's pre-movement saturation flag. The AP saturation sample tables contain start and stop samples. These columns provide timing, but no channel identities. The aggregate flag and the one-second choice windows have different definitions.
* The manually compiled benchmark QC manifest flags loss of spikes on 73 of 699 probe insertions. Two of 45 probe insertions in the 29 evaluation sessions have that flag. We inspected both. A separate static-label search retrieved channel labels for 61 of the 73 flagged insertions. The largest consecutive run of code-1 labels was two; the other 12 had no matching object at the searched path. Static annotations cannot exclude transient failures.
* For the two flagged evaluation probes, we downloaded full spike-time, cluster and peak-site arrays and scanned all 32-site groups across consecutive ten-second bins. We required a median of at least 100 spikes per group per bin and preserved activity elsewhere on the probe. This is an exploratory localization screen. Overlapping windows are dependent. In NR_0024 one group produced zero spikes across 20 seconds despite its median of 205 per ten seconds. In NYU-65 the strongest group produced 533 and 848 against a median of 7,745. Neither strongest window overlapped an official validation choice trial.
* We repeated the search restricted to intervals overlapping validation choice windows, without reading their labels. In NR_0024 a group produced 6 and 9 spikes against its median of 205; three validation choice windows overlapped. In NYU-65 a group produced 857 and 1,048 against 6,788; two validation windows overlapped. The inspected raw AP samples retained measurable voltage variation in all 32 sites in each case. Within the group, median absolute deviations were similar to those outside the group. No acquisition log establishing a hardware outage was supplied with those candidate labels.
* A separate RMS search examined published AP data where available and LF data in both flagged probes. No group of 32 site columns stayed below 20% of their individual recording medians for two consecutive sampled windows while overall amplitude remained above 50%. This severe-attenuation screen can miss briefer or subtler failures. A separate spot check in the three clean-decoder sessions read 12 one-second raw AP chunks; no channel was digitally flat for a whole inspected chunk.

**Decision.** These recordings support a study of real drops in detectable neural spiking. The sampled voltage and annotation evidence does not establish physical channel loss in the inspected trial windows. Measuring outage-alarm accuracy requires corroborated incident timestamps, affected site identities, and enough behavioral trials and mice. An alternative study of prediction reliability during observed spike loss would change the scientific endpoint and needs a separate decision. The historical artificial masks were excluded from every result in this milestone.

Exact session identifiers, matched trial IDs, raw object keys, ETags, raw-chunk hashes and per-site evidence are recorded alongside the analysis. See README.md for reproduction, plan.md for the phase criteria and methods.md for the primary literature.
