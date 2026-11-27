# Independent pilot review · 27 November 2026

Reviewed commit 889c305e92cf026bbeec451f177d9f1333d8c445 in a detached Git worktree under data/reviewer/tree with a newly created Python 3.12 environment. The installation resolved 43 locked packages. I reused the cached official source objects and model weights. The feature, fit, replay, scoring and reporting processes all ran afresh. Committed derived artifacts in the detached checkout were overwritten by these commands. The original project’s figure and animal table were subsequently compared with the recomputed files.

## Commands and observations

From the review worktree run `./pilot setup`, `./pilot download ID` for each of the three sessions, and `./pilot features`. For each session run `./pilot fit ID`, `./pilot replay ID`, `./pilot score ID`, and `./pilot verify ID`. Then run `./pilot report`. The independent scripts live alongside this review and accept a checkout argument. From the main project run the following using the fresh interpreter.

```sh
data/reviewer/tree/.venv/bin/python audit/independent_verify.py . audit/independent-traces.csv
data/reviewer/tree/.venv/bin/python audit/masked_check.py data/reviewer/tree 715093703
cmp research/animals.csv data/reviewer/tree/research/animals.csv
cmp research/pilot-cost.png data/reviewer/tree/research/pilot-cost.png
```

Both byte comparisons passed. The audit assigns every eligible spike to the most recent eligible presentation onset, tests its upper time limit and counts by bin. Production instead performs two searches per presentation. I checked all 5179 × 60, 5900 × 52 and 4598 × 41 eligible event-unit counts and the exact source presentation IDs. The pilot's counting function and scoring function were both bypassed in the independent trace calculation. I read the saved rates, reconstructed candidate evidence at each ledger reveal, used raw evaluation events to compute the equal-scene loss difference, and rebuilt each of the seven acquisition policies’ full traces. All per-draw and per-budget comparisons passed within 1e-12 nat. The eighth policy stopped at cost zero in every run. Its zero-cost choices and regret were verified by the separate clean CLI verification. The reproduced headline contrast was 0.0001636864584 nat per unit/presentation. Its descriptive three-animal t interval spanned −0.0003067069 to +0.0006340798.

| Session | Qualifying units | Shared acquisitions across seven policies and 24 seeds | Ledger unit rows |
|---|---:|---:|---:|
| 715093703 | 60 | 1,680 | 100,800 |
| 719161530 | 52 | 1,680 | 87,360 |
| 721123822 | 41 | 1,680 | 68,880 |

Single-run costs were ten shared acquisitions for these seven policies. Unique presentation IDs within a run, unit counts per acquisition, frame joins and eligibility were checked. The mask test perturbed every unit at presentation 2724 by +300 spikes and replayed all 192 policy/seed pairs in a scratch directory with no training or evaluation events. All decisions and schedules stayed identical before the affected reveal. All 11 affected pairs changed at least one subsequent or current post-reveal choice. This test also demonstrates a causal data dependency and detects constant-output shortcuts. src/fit.py lines 35–57 only use the train partition and refit RF location within outer CV folds. Training, candidate, and evaluation identity sets were disjoint. The evaluation oracle is first read in score.py after the saved replay, and all scored outputs trace to computed losses. The pipeline contains no literal headline metric. The near-duplicate grouping uses thumbnail distance with a threshold and cannot rule out all perceptual duplicates.

## Findings

1. **High, reproducibility.** Initial src/remote.py accepted a full NWB based on size alone and did not revalidate stored range bytes. A damaged cache could be consumed silently. Requested pinned versions and hash checking.
2. **Medium, reproducibility.** Initial fit/replay/score stages exchanged fixed filenames without binding existing outputs to upstream inputs or code. Requested fail-closed invalidation and a mutation test.
3. **Interpretation.** Training noise is estimated per unit and averaged over training scenes. Candidate rankings can favor different neurons, but the procedure does not infer an image-specific noise variance for a given neuron. The context representation substitutes an annulus for local spatial detail at fixed complexity. The pilot is conditional on this model comparison and these scenes.
4. **Scope.** The study has three mice and a finite 24-image evaluation set. The stop policy provides no empirical evidence about intermediate stopping in this pilot. The result cannot establish the utility of stopping in general, optimal scheduling, surround causality, or live order effects. No new animal was accessed for this review. The gate did not authorize confirmation, a UI, or the fallback experiment. Their API/browser/hosting paths were inapplicable.

The source-byte validation command is `python audit/verify_raw_cache.py . > audit/independent-ranges.sha256`. It requests each cached block again from the release object using a version-conditional HTTP range and compares the exact bytes. The resulting digest list records the files checked.

Fresh S3 revalidation passed on all 289 cached blocks in the snapshot. This covers the byte ranges used to reconstruct the raw spike and stimulus arrays. It is a partial-object verification. Whole multi-gigabyte NWB objects were not needed.

## Final implementation retest and signoff

Commit **d3df4e1e9b838ab7dacf5b88b3d905117b7f24f5** passed a second detached-checkout run in data/reviewer/final with a second new environment from the lockfile. I moved all copied stage manifests aside before execution and provided only source templates, the verified range cache, and the frozen model weights as cached inputs. All three sessions completed download, feature extraction, fitting, replay, score, verify, diagnostics, and behavior. The final report command passed. The recomputed animal table and figure were byte-identical to the main checkout. The raw-event trace reconstruction and 192-schedule masking test passed again. The command transcript is retained in final-verification.log.

The cache fault test was `data/reviewer/final/.venv/bin/python audit/cache_fault_check.py data/reviewer/final`. I added bytes to a fit artifact, then tried replay. The stage rejected the fit hash. I modified a scores file, then tried report. The report rejected the changed score hash. I modified src/ingest.py and tried replay. Recursive provenance checking rejected the changed ancestor recipe. Finally, I corrupted the contents of a same-length cached byte page in a scratch range store. The NWB reader detected and restored the page using the original version-pinned object. All scratch mutations were isolated or restored.

Both reproducibility findings are closed for the audited implementation. The three-animal pilot and proposed pivot accurately reflect the observed limited headroom for this fitted pair and fixed image panel. These checks cover the feasibility branch only. No confirmatory inference or prospective experiment is implied.
