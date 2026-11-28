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

## Measured anatomy and raw signals

The region-color control overlays five named Allen reference structures on the mouse-brain shell. Recording sites remain visible throughout the volume. The flash window includes the last 35 ms at the movement boundary. The raw electrode signal panel offers unfiltered 30 kHz voltage clips in ADC counts from two separately identified hardware-audit sessions. Each clip shows the measured samples at native spacing.

Open [Synapse explorer](cell.html) for one real MICrONS visual-cortex cell. Branches are the released version-661 skeleton edges. Input/output dots use annotated contact-center voxel coordinates multiplied by the resolution in the HDF5 release. The inset projects the three annotation points onto their plane, preserving their pairwise distances. Segment identifiers are strings to avoid JavaScript integer precision loss. The interface never assigns a spike or a behavioral trial to this cell. The selected reference file was the first in a lexicographic listing of the v661 meshworks (first 1,000 objects) with a size between 2 and 8 MB. This is a visualization example and carries no representative-cell claim.

Run `.venv/bin/python ibl/viewer/microns_build.py` to retrieve the pinned HDF5 file and regenerate the offline data. Run `PYTHONPATH=data/ibl/browser-tools .venv/bin/python ibl/viewer/contact_check.py` to check every exported skeleton edge, coordinate, contact identity, partner and annotation position, plus the raw-clip selector and responsive layout. [MICrONS skeleton and synapse documentation](https://tutorial.microns-explorer.org/examples/skeleton_load_and_generate.html)

The default synapse view also loads a reconstructed partner from the same version and coordinate space. The mauve branches belong to that partner. Both source files agree on 11 contact IDs, anatomical locations and directions, including nine inputs and two outputs relative to the focal cell. The connected partner was selected by descending shared-contact count among focal-cell partners with available v661 meshworks under 15 MB in the lookup. This selection favors connected pairs. Turn off the pair control to inspect all 3,180 focal-cell contacts. Zooming or selecting a contact changes only the view.
