# Independent replay of NYU-30

The size-based selection rule yielded NYU-30. All 250 training trials and 127 validation trials were reconstructed from the released HDF5 spike timestamps and unit indexes. The replay checked the file size and multipart ETag, public split boundaries and nonoverlapping trial identities. It reproduced all nine cross-validation scores, the 100 ms feature choice and penalty of 0.01. The saved validation probabilities matched exactly in this environment.

The neural model reached 62.14% balanced accuracy. The training-only error-warning cutoff was 0.421278675896. It caught 10 of 48 wrong choices and flagged 11 of 79 correct choices. The task-prior control reached 73.24% balanced accuracy. Combining the neural readout and task prior reached 72.43%. Independent recomputation matched each combined-model probability and all four calibration bands. These are measurements of ordinary decoder errors in one mouse. Confirming the hardware-outage hypothesis requires an identified incident in a scored trial.

Run from the project root with `.venv/bin/python ibl/real/independent_replay.py "$PWD"`. The replay reads the archived HDF5 recording and does not access the published TS1 test choices.
