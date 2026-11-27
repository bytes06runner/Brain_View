# Vision Neuro recording atlas

Open index.html in a browser with atlas-data.js, atlas.js and atlas.css alongside it. Drag the Allen CCF brain or focus it and use the arrow keys. Click a site to inspect a unit. Clicking again cycles through units with identical coordinates. The sorted-unit menu includes every recorded unit. Changing the mouse changes the entire recording. Use Play or scrub through the second before measured movement. Colored site flashes show a spike in the preceding 35 ms. The selected unit's strip shows its individual spike timestamps. Click a raster row to select that trial. Export unit spikes writes the displayed unit's real events across all held-out trials, in microseconds relative to movement onset.

The surface and internal reference structures are decimated Allen CCF 2017 meshes. The estimated peak recording sites use IBL bregma coordinates in millimeters. The waveform shows the shape of the stored spike-sorting template on its largest peak-to-peak channel, independently scaled to the display height. Scores refer to one animal's population decoder. Visualization of a unit on a correctly predicted trial does not establish its causal contribution. Identical site coordinates are kept intact.

The study evidence link opens analysis.html, the original four-mouse warning and voltage audit. Its overview raster shows a 32-unit sample. The recording atlas includes the two subsequent reliability-study mice. Its research results table reads their prespecified, held-out comparisons.

[Editable Figma design](https://www.figma.com/design/DhIWKy8COiXIYmZ8nXJz1M?node-id=3-8) · [IBL coordinates](https://docs.internationalbrainlab.org/notebooks_external/atlas_working_with_ibllib_atlas.html) · [Allen reference meshes](https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/annotation/ccf_2017/structure_meshes/) · [IBL release](https://docs.internationalbrainlab.org/notebooks_external/2025_data_release_brainwidemap.html)

## Rebuild and verify

After the four original real-recording runs and ibl/reliability/run.py, run the following from the project root. The browser checks require Playwright and locally installed Chrome. Mesh source URLs and SHA-256 digests are embedded in atlas-data.js. The verification uses the independent Allen 25 µm annotation volume.

    uv pip install --python .venv/bin/python --target data/ibl/atlas/deps --no-deps fast-simplification==0.2.0 pynrrd==1.1.4
    .venv/bin/python ibl/viewer/build.py
    .venv/bin/python ibl/viewer/atlas_build.py
    curl -fL https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/annotation/ccf_2017/annotation_25.nrrd -o data/ibl/atlas/annotation_25.nrrd
    .venv/bin/python ibl/viewer/verify_coordinates.py
    PYTHONPATH=data/ibl/browser-tools .venv/bin/python ibl/viewer/atlas_check.py
    PYTHONPATH=data/ibl/browser-tools .venv/bin/python ibl/viewer/browser_check.py
