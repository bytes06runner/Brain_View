# Recording explorer

Open index.html in a browser. The page works offline and embeds its data. No account, package installation or server is required to inspect results. The trial inspector shows 32 evenly sampled units in file order, with observed spikes in the second preceding recorded movement onset. Trials, filters, session changes and CSV exports are local interactions. The incident evidence view corresponds to the validation-overlapping candidate windows in the source audit.

The editable [Figma design](https://www.figma.com/design/DhIWKy8COiXIYmZ8nXJz1M) contains three views. The browser implementation adds keyboard controls, narrow-screen layout and reduced-motion support.

## Rebuild

From the project root, run the following in order using the locked project Python environment. The replication command downloads and verifies the new session, then fits using official training trials only.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python ibl/real/replicate.py
    .venv/bin/python ibl/real/error_warnings.py
    .venv/bin/python ibl/real/warning_calibration.py
    .venv/bin/python ibl/real/controls.py
    .venv/bin/python ibl/real/combined.py
    .venv/bin/python ibl/real/verify.py
    .venv/bin/python ibl/viewer/build.py

For automated browser QA, install Playwright into a separate environment with Chrome available and run ibl/viewer/browser_check.py. The test exercises the file URL, session and trial selection, CSV export, warnings, incident evidence, responsive layout and reduced-motion mode. The included viewer was tested against the project machine's installed Chrome.
