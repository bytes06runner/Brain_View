# IBL BrainWideBench channel-loss pilot

**Question.** Does a decoder's confidence flag erroneous choice predictions after a spatially contiguous set of channels disappears? Compare with the same number of random sites on the same probe. A high error rate measures damage. The ability to rank erroneous trials separately measures warning utility.

## First run, fixed before scoring

Select the smallest official all-units evaluation recording by object size for a local integration pilot. Use the published NDT Stitch backbone and position weights. Fit a new session input projection, token and binary readout using clean official TS1 training trials only. Use at most 96 training trials with a deterministic sampling seed, two passes, AdamW at 0.001, eight trials per update. Freeze the transformer. This is a short adaptation for an engineering pilot. The benchmark reference uses full fine-tuning. Use the official one-second pre-movement choice window in 50 bins. Evaluate on available public validation labels; leave the benchmark test labels sealed.

For the initial sanity check use one seeded block of 32 nearby raw sites and one seeded uniform set of 32 sites on the same probe. Remove all spikes of units whose peak falls in the masked sites. Confirm that the observed peak site coordinates follow the probe's physical row ordering. Distinct sites can host unequal numbers of units. This perturbation models loss of sorted unit signals, and cannot reproduce spike re-sorting, waveform changes or circuit adaptation. Report number of sites, affected units and spike counts.

An alarm ranks trials by one minus the largest predicted class probability. Report error-detection AUROC, average precision and error prevalence separately in each condition. Higher AUROC means mistaken predictions tend to receive higher alarm scores. Report balanced choice accuracy, actual mistakes and uncertainty in paired comparisons. A single held-out session with one seeded block cannot establish an advantage over random removal. Subsequent biological replication requires independently evaluated subjects, multiple physical blocks, an equal-unit-loss sensitivity and an alarm fixed without test labels.

## Reproduce

From the parent vision_neuro directory use the existing .venv Python. The pinned upstream repository and model card are recorded in session_audit.json and checkpoint.json. Clone brainbench-org/ibl-bwb into data/ibl/upstream and check out the recorded commit. Run ibl/start.py to audit live session metadata, then ibl/fetch.py session and ibl/fetch.py model to verify recording and checkpoint bytes. Install omegaconf==2.3.0 into data/ibl/deps, then run PYTHONPATH=data/ibl/deps .venv/bin/python ibl/pilot.py. The Allen environment and fitted models are separate. The first IBL run fits on a Mac; full fine-tuning and multi-session sweeps belong on Kaggle.

Sources: [IBL project](https://www.iblcore.org/resources/benchmarking/ibl-brainwidebench/), [official implementation](https://github.com/brainbench-org/ibl-bwb), [NDT Stitch checkpoint](https://huggingface.co/nerdslab/ibl-bwb-ndt_stitch).

After pilot.py, run ibl/check_results.py to rescore the saved predictions. Run ibl/baseline.py and ibl/calibrate.py with the same PYTHONPATH to reproduce the post-hoc diagnostics described in results.md.
