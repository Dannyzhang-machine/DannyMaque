# Recovering the opponent composition experiments

Results and the analysis decisions are in the research folder (`../../docs/reports/20261217-composition/`). These scripts add independent experiments. No checkpoint updates, optimizer, project-wide configuration or paper edits are needed.

## Reproduce from aggregates

Use Python 3.12 or 3.13 with NumPy 2.x and SciPy 1.15 or later. Run a single process per analysis with one BLAS thread. The scripts resolve paths relative to this directory. On the original hosts the work directory itself holds the transferred archives, while the repository copy reads and writes the research folder.

```text
python -B test8.py
python -B test_repeat.py
python -B test_archives.py
python -B test_response.py
python -B test_discard.py
python -B test_validation.py
python -B signal_bound.py
python -B response_checks.py
python -B discard_analysis.py
python -B public_analysis.py
python -B verify_validation.py obs
python -B styles.py
python -B run_kuhn.py
python -B kuhn_mechanism.py
python -B kuhn_order3.py
python -B exact_checks.py
python -B kuhn_grid.py
python -B analyze_main.py
python -B ordering8.py
python -B batch_stability.py
python -B horizons.py
python -B analyze_repeat.py
python -B ordering8.py --repeat
python -B batch_stability.py --repeat
python -B verify8.py --repeat
python -B external_analysis.py
python -B verify_validation.py extra
```

Synthetic integration tests create their data in an isolated temporary directory. Each official archive is verified against the digest in its metadata. Keep LF endings on the protocol files. Run the exact Kuhn control on one CPU, with about half a gigabyte of memory available for the largest grid. The proofs in Composition.lean (`../../theory/Mahjong/Composition.lean`) and MarginalSignals.lean (`../../theory/Mahjong/MarginalSignals.lean`) require only the Lean standard library. Run `lean -j1 theory/Mahjong/Composition.lean` and `lean -j1 theory/Mahjong/MarginalSignals.lean` from the repository root with Lean 4.19.0.

The historical style diagnostic uses the four old matched opponent types (`../../docs/reports/20261217-composition/style.npz`). Only regenerating this small input with `pack_style.py` needs all original D1 and F1 wall chunks. The reference Kuhn matrices in `kuhn_benchmark.json` are the six existing matrices from G2, G2b and the later restricted-opening best response run. Each is reconstructed on every execution of `run_kuhn.py`.

## What each file does

- `common8.py` checks the compact match files and reconstructs ranks by sorting final scores with initial-seat priority for ties. Independent comparisons in `verify8.py` count beaten rivals directly from scores. One wall includes all four rotations and all contenders.
- `oracle8.py` evaluates every schedule of policies across up to four contexts. `diagnostics8.py` covers the error of substitution gains, ranking and information at fixed marginal exposure. `analyze_main.py` reports the primary estimates and sensitivity checks.
- `ordering8.py` checks the best common ordering by enumeration and directed cycles. It tests all 57 subsets with two or more candidates, and evaluates earlier Strong-10 ratings on the five available programs. The earlier input is read only when available for validation.
- `batch_stability.py` reports additional sensitivity analyses which permit arbitrary dependence within 25-wall batches and within complete 150- or 300-wall seat assignment groups. The largest cluster size leaves only 16 units, so its interval is a diagnostic.
- `analyze_repeat.py` evaluates the additional two-plus-one lineups. Only three such lineups are played per wall. Estimators of all 20 mean columns use inverse design weights and account for the block assignment when estimating variances.
- `horizons.py` distinguishes accumulating ranks across repeated wall blocks from changing the scoring objective by reranking cumulative points.
- `kuhn_exact.py` uses integer realization weights to optimize over all information-set responses against fixed opponents. No conditioning on a hidden assignment before maximization. `exact_checks.py` tests backward induction against enumeration and an independent forward tree.
- `signal_bound.py` uses exact enumeration to verify two tight constructions and numerical checks on arbitrary channels. `response_checks.py` uses archived replies to evaluate the same two pairs of roster distributions after discards. `test_response.py` compares the implementation with direct enumeration. `response_data.py` and `pack_response.py` regenerate the archive from old program game traces using CPU-only inference on the original host.
- `discard_analysis.py` compares every immediate legal discard after a draw in the same records. `test_discard.py` checks the two largest distances across each set of options and a sharp example. To regenerate the archive on the original host, use `discard_options.py` and then `pack_discard.py` after `response_data.py` completes.
- `public_analysis.py` fits the pre-specified classification rule on public counts from new games. `external_analysis.py` transfers the final order of the first four candidates in the original experiment to four other opponent trios. `verify_validation.py` checks the classifier, public observation times, test weights, opponent transfer and uncertainty calculations. `test_validation.py` runs on mock data.
- `test8.py`, `test_repeat.py`, and `test_archives.py` check algebra, data handling and inference on mock inputs. No statistical claim should use their synthetic outcomes.

## GPU generation on the original lab installations

The simulator and checkpoint paths are those of `v6_transfer/arena.py` and `v5_h_overnight/arena_h.py`. The guard scripts deliberately retain the hardware limits of the original installations. Archived data are sufficient without SSH or the simulation environment. Each new job only accepts the expected checkpoint and simulator identities. Model identifiers, rather than machine-specific private paths, are included in exported results.

Stage the scripts next to `v6_transfer`, copy the three protocol files, and run `pilot.py 0` on each node plus `pilot.py 1` on the dual device host. Review the identity and reference hashes before launching. The main generator is `start8.py`, with arguments job tag, number of inference processes per used device, Rayon threads per process, and optional comma-separated group indices per used device. Use a fresh tag to resume incomplete data. A local stop file in `logs/<tag>.stop` lets already started 100-match blocks complete. Never delete or change a completed game file to restart. The heartbeat and hardware checks operate only on the running experiment.

The initial 32 groups use 150 wall IDs each. On the shared host the initial run changed at a block boundary from 4 processes with 2 threads each to 2 processes with 3 threads each. Groups 26 and 29 were assigned to devices 0 and 1 of the dual host. `layout_repeat.py` describes this final assignment. `stage_repeat.py` prepares an isolated sibling directory for the extra lineups with the same pilot files and guarded runner. This manual is a record of the study. The runner contains a study-specific UTC deadline.

Collect on each host using `pack8.py main` and `pack8.py repeat` only after the respective designed samples are complete. The original-node scripts never emit interim payoffs. The packed score array axes are group, seat-order block, focal policy, lineup, wall within the block, rotation, and physical seat. Scores are losslessly stored in 100-point units. The separate JSON records identify all completed blocks, run configurations and checksums. Exchange only these compact files for the CPU analysis.

## Independent second-device validations

The additional work uses the second 3090 Ti only after the author confirmed its availability. It has a separate entry point, guard, deadline, CPU affinity, pilot and type assignment. See the plan (`../../docs/reports/20261217-composition/validation_plan.md`). On the original host, `validation_device.py` verifies the old replay and a new repeated trial. Run `validation_run.py run obs public1 2 3`, then `validation_run.py run extra external1 2 3` in sequence. Use `validation_run.py status` to read completion counts. The earlier tag `observe` emitted no valid cells because the Rust rank byte string was initially read as one object. The corrected reader decodes each of the four positions and compares them to the ordering of the scores before accepting the data.

`validation_pack.py obs` collects public action counts, without program names as features, hidden hands, final ranks or match scores. `validation_pack.py extra` collects scores in 100-point units, with all four rotations. Each stage must finish before packing. The analysis runs from the exported archives, independently of the original machine.
