# Vision Neuro

Open [the interactive recording atlas](ibl/viewer/index.html) to select a mouse, rotate the Allen reference brain, inspect a sorted unit and replay its measured spikes. Open the [synapse explorer](ibl/viewer/cell.html) to inspect a separate MICrONS neuron and its EM-detected contacts. Read [the current study report](ibl/real/handoff.md) for the phase status, held-out error analysis and outstanding hardware evidence.

## Original Allen feasibility pilot

This private local pilot replays natural-scene responses of simultaneously recorded mouse visual-cortex units. Start with research/results.md for the feasibility decision, research/pilot-cost.png for the figure, and research/decision.md for the literature comparison.

## Reproduce

Use Bash from this folder with uv and Python 3.12. Run `./pilot setup`. For each session ID below run `./pilot download ID`. This verifies the Allen template object digests, reads only the NWB ranges used by ingestion, and separates training, candidate and evaluation events. The frozen Allen release inventory in audit/bucket.xml pins the acquisition to specific objects.

Run `./pilot features` once, then for each ID run `./pilot fit ID`, `./pilot replay ID`, `./pilot score ID`, `./pilot diagnostics ID` and `./pilot verify ID` in order. Finally run `./pilot report`. Export a ledger with `./pilot export ID > ledger.csv`. Session IDs are 715093703, 719161530 and 721123822. Study decisions are in research/pilot.md.

The outputs in runs/ID have one frozen fit and one acquisition/scoring result per session. Join ledger rows to ingestion.json by their session directory to recover specimen and animal. The seed names the draw, order names the acquisition, and the presentation ID is the source NWB table row ID. Count a shared trial once for every distinct (session, policy, seed, order). fit.npz stores readout parameters, training indices, CV losses and frozen spike-count predictions. Units and stimulus IDs index these arrays through fit.npz and data/features.npz. decisions.npz contains every budget including zero. reference.npz is for offline analysis only. scores.csv.gz contains every per-seed, per-budget regret on all three reference sets. Raw images stay in the private local cache. The source images come from three third-party collections and redistribution rights have not been established.

Evaluation files are only needed for scoring and diagnostics. Restart a failed stage by rerunning its command. Run stages in order after changing inputs. The pilot has no external hosting, public repository or interactive service. The UI and confirmation are conditional on the feasibility gate.

Run `./pilot behavior ID` to reproduce the training running-speed analysis. The normal stage runner records code, configuration, inputs and output SHA-256 values under audit/provenance. It verifies upstream records and hashes before consuming their outputs. The raw reader fetches ETag-conditional byte ranges and verifies cached SHA-256 sidecars before HDF5 reads. A changed code or configuration hash requires rebuilding stages in the documented order. An interrupted stage without a matching manifest is rebuilt on retry. Full model fitting and analysis fit comfortably on the local CPU. The local checkout contains no configured Git remote.
