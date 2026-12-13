# Reproduce the selection

Use the repository Python environment and external LOGXY_ROOT with the original output tree. Run from the repository root. The following validation reads archived aggregate data and hashes local weights. It creates a temporary comparison copy, uses the recorded run identifier and does not launch a new W&B job.

```bash
PYTHONPATH=src:. python -m pytest -q tests/test_final_selection.py
PYTHONPATH=src:. python - <<'PY'
import os, tempfile
from pathlib import Path
from scripts.selection.build import generate
with tempfile.TemporaryDirectory() as work:
    root = Path(work)
    generate(Path(os.environ["LOGXY_ROOT"]), root/"exports", root/"profiles", "iyz4y6n0")
    for folder, saved in [("exports", "docs/benchmarks/final_selection_20261213"), ("profiles", "configs/final_selection")]:
        for f in (root/folder).iterdir():
            assert f.read_bytes() == (Path(saved)/f.name).read_bytes(), f.name
PY
```

For a new authorized aggregation only, run `python scripts/selection/build.py` from the implementation snapshot before the generated folders were added, with WANDB_ENTITY and LOGXY_EXPERIMENT_TRACKING_ROOT set. The writer requires online W&B and fresh destinations. Preserve existing exports. The [manifest](../../docs/benchmarks/final_selection_20261213/final_reproducibility_manifest.csv) gives historical experiment commands separately. Their NEW_OUTPUT and NEW_RUN variables denote fresh destinations and identifiers. Never run the historical commands to validate this selection.

For local workbook reproduction use a new temporary directory with Node and @oai/artifact-tool available. Set PS9 to an unused output directory. Set FS to the absolute export folder. The first command below for figures is optional and requires an export copy containing only CSV and JSON files. The workbook appender compares the original worksheet XML and checks every new data value. Use openpyxl for validation only.

```bash
export ROOT9="$PWD"
export MR13_HISTORY="$LOGXY_ROOT/outputs/mr13_consolidation/LogXY_Benchmark_20261213_mr13.xlsx"
mkdir -p "$PS9"
python scripts/selection/figures.py
cd "$(mktemp -d)"
sed "s/'13 '/'09 '/g" "$ROOT9/scripts/mr13/append.mjs" >append.mjs
python "$ROOT9/scripts/selection/workbook.py"
node append.mjs
python "$ROOT9/scripts/selection/workbook.py" "$PS9/LogXY_Benchmark_20261213_selection.xlsx"
```
