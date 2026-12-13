# MR-13 evidence rebuild

Use a repository with Git history through d54372c and the existing LogXY Python environment with openpyxl, matplotlib and W&B. The inputs are historical reports, benchmarks, configuration files, registry, the original 81-sheet workbook, the December 8 catalog and the private run snapshot. Run from the repository root. Set LOGXY_ROOT to the existing external project root. Keep all scratch directories new. The source index hashes input bytes at the historical cutoff. To match those digests exactly after subsequent documentation edits, use an isolated clone at c183cc9. It contains the scripts and the unchanged historical d54372c input files. Leave the working repository intact.

The online command below is for a deliberate new retrospective record only. The published run is already complete. The input snapshot omits configs and nonnumeric summary payloads. Supplying a new snapshot filename fetches the then-current W&B catalog and changes the historical denominator. Use the existing snapshot for the December comparison.

```bash
export LOGXY_EXPERIMENT_TRACKING_ROOT="$LOGXY_ROOT/outputs/experiment_tracking"
export MR13_HISTORY="$LOGXY_ROOT/outputs/mr27b_camera_compatibility/LogXY_Benchmark_20261213_mr27b.xlsx"
export MR13_OUT="$PWD/docs/benchmarks/mr13_rebuild_$(date +%s)"
export MR13_SCRIPTS="$PWD/scripts/mr13"
export WANDB_CONSOLE=off
python scripts/mr13/run.py "$LOGXY_ROOT/outputs/mr13_consolidation/wandb_snapshot.jsonl"
python scripts/mr13/figures.py "$MR13_OUT/figures"
python -m pytest -q tests/test_mr13_consolidation.py
```

For the workbook use Node with @oai/artifact-tool resolvable in the new scratch directory. The workbook builder reads historical CSVs from the parent of MR13_OUT. It verifies all appended values before writing a fresh destination. The scratch folder must be on a path where Node can resolve the dependency.

```bash
mkdir "$MR13_OUT/work"
cd "$MR13_OUT/work"
cp "$MR13_SCRIPTS/append.mjs" .
python "$MR13_SCRIPTS/workbook.py"
node append.mjs
python "$MR13_SCRIPTS/workbook.py" "$MR13_OUT/LogXY_Benchmark_20261213_mr13.xlsx"
```

The published summary includes final workbook and panel counts after verification. The technical report records SHA-256 values for the delivered files. Newly exported XLSX archives may use different timestamps. The checks compare worksheet bytes for the originals and values for the additions. Run metadata, workbook, figures, predictions and model weights stay external. No evaluation or detector entry point is called.
