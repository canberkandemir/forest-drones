#!/usr/bin/env node
/** Append Phase 16A.12 aggregate evidence to the preserved benchmark workbook. */

import fs from "node:fs/promises";
import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const [basePath, benchmarkPath, outputPath, previewDir] = process.argv.slice(2);
if (!basePath || !benchmarkPath || !outputPath || !previewDir) {
  throw new Error("usage: update_phase16a12_benchmark_workbook.mjs BASE BENCHMARK_JSON OUTPUT PREVIEW_DIR");
}

const font = "Arial";
const input = await FileBlob.load(basePath);
const workbook = await SpreadsheetFile.importXlsx(input);
await fs.mkdir(previewDir, { recursive: true });

const before = await workbook.inspect({ kind: "sheet", include: "id,name", maxChars: 8000 });
await fs.writeFile(`${previewDir}/source_sheet_inventory.ndjson`, before.ndjson, "utf8");
const firstSheet = workbook.worksheets.getItemAt(0);
const sourcePreview = await workbook.render({ sheetName: firstSheet.name, autoCrop: "all", scale: 1, format: "png" });
await fs.writeFile(`${previewDir}/source_first_sheet.png`, new Uint8Array(await sourcePreview.arrayBuffer()));

const benchmark = JSON.parse(await fs.readFile(benchmarkPath, "utf8"));
const rows = benchmark.results;
const means = benchmark.mean_corruption_performance;

function styleTitle(sheet, range) {
  range.format = { font: { name: font, size: 15, bold: true, color: "#1F2937" } };
  sheet.showGridLines = false;
}

function styleHeader(range) {
  range.format = {
    fill: "#1F4E78",
    font: { name: font, size: 10, bold: true, color: "#FFFFFF" },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    borders: { preset: "inside", style: "thin", color: "#FFFFFF" },
  };
}

const summary = workbook.worksheets.add("Phase16A12 Summary");
summary.tabColor = "#1F4E78";
summary.getRange("A2").values = [["Phase 16A.12 environmental robustness"]];
styleTitle(summary, summary.getRange("A2:H2"));
summary.getRange("A4:H4").values = [["Dataset", "Model", "Mean AP", "Mean AP75", "AP retention", "AP75 retention", "Mean recall", "Mean FP/image"]];
styleHeader(summary.getRange("A4:H4"));
summary.getRange("A5:H8").values = means.map((row) => [
  row.dataset, `${row.dataset} / ${row.model}`, row.mean_AP, row.mean_AP75, row.mean_AP_retention,
  row.mean_AP75_retention, row.mean_recall, row.mean_FP_per_image,
]);
summary.getRange("C5:H8").format.numberFormat = "0.0000";
summary.getRange("A10:H13").values = [
  ["Protocol note", "One representative severity across six matched corruption families; clean and RGB-only haze excluded from means.", null, null, null, null, null, null],
  ["Primary threshold", "Unchanged clean-domain calibration threshold.", null, null, null, null, null, null],
  ["Secondary threshold", "Same corruption calibrated independently; actual val600 FP transfer retained.", null, null, null, null, null, null],
  ["Scientific limit", "Synthetic corruptions are controlled stress tests, not physical sensor or atmospheric models.", null, null, null, null, null, null],
];
summary.getRange("A10:A13").format.font = { name: font, bold: true, color: "#1F4E78" };
summary.getRange("B10:H13").format.font = { name: font, italic: true, color: "#374151" };
summary.getRange("B10:H13").format.wrapText = false;
summary.getRange("A1:H13").format.font = { name: font, size: 10 };
summary.getRange("A1:H13").format.verticalAlignment = "center";
summary.getRange("A4:H8").format.borders = { preset: "outside", style: "thin", color: "#CBD5E1" };
summary.getRange("A1:H13").format.autofitColumns();
summary.getRange("A:A").format.columnWidth = 18;
summary.getRange("B:B").format.columnWidth = 72;
summary.getRange("C:H").format.columnWidth = 16;
summary.freezePanes.freezeRows(4);
const chart = summary.charts.add("bar", [
  summary.getRange("B4:B8"),
  summary.getRange("C4:C8"),
  summary.getRange("D4:D8"),
]);
chart.title = "Mean performance across six matched corruptions";
chart.titleTextStyle.typeface = font;
chart.legend = { position: "top", textStyle: { typeface: font } };
chart.xAxis = { axisType: "textAxis", textStyle: { typeface: font, fontSize: 10 } };
chart.yAxis = { numberFormatCode: "0.00", numberFormatSourceLinked: false, textStyle: { typeface: font } };
chart.setPosition("J2", "Q18");

const resultColumns = [
  "dataset", "model", "configuration", "AP", "AP50", "AP75", "AR100", "precision", "recall",
  "R20", "R40", "FP_per_image", "recalibrated_threshold", "recalibrated_recall",
  "recalibrated_FP_per_image", "raw_IoU75_coverage", "post_IoU75_coverage", "small_GT",
  "small_recall", "transform_median_ms", "inference_median_ms", "wandb_run_id",
];
const results = workbook.worksheets.add("Phase16A12 Results");
results.getRange("A1:V1").values = [resultColumns];
styleHeader(results.getRange("A1:V1"));
results.getRange("A2").write(rows.map((row) => resultColumns.map((key) => row[key] ?? null)));
results.getRange(`D2:U${rows.length + 1}`).format.numberFormat = "0.0000";
results.getRange(`A1:V${rows.length + 1}`).format.font = { name: font, size: 9 };
results.getRange(`A1:V${rows.length + 1}`).format.verticalAlignment = "center";
results.getRange(`A1:V${rows.length + 1}`).format.autofitColumns();
results.getRange("C:C").format.columnWidth = 34;
results.freezePanes.freezeRows(1);
results.freezePanes.freezeColumns(3);

const meanColumns = Object.keys(means[0]);
const meanSheet = workbook.worksheets.add("Phase16A12 Means");
meanSheet.getRange("A1").write([meanColumns, ...means.map((row) => meanColumns.map((key) => row[key]))]);
styleHeader(meanSheet.getRange(`A1:${String.fromCharCode(64 + meanColumns.length)}1`));
meanSheet.getRange(`D2:${String.fromCharCode(64 + meanColumns.length)}${means.length + 1}`).format.numberFormat = "0.0000";
meanSheet.getUsedRange().format.font = { name: font, size: 10 };
meanSheet.getUsedRange().format.autofitColumns();
meanSheet.freezePanes.freezeRows(1);

const provenance = workbook.worksheets.add("Phase16A12 Provenance");
const provenanceRows = [
  ["Field", "Value"],
  ["Benchmark", benchmarkPath],
  ["Execution date", benchmark.date],
  ["Status", benchmark.status],
  ["W&B aggregate run", "y1mcipjb"],
  ["Valid model runs", "o0bz7enq; lzmfboxl; vbl78i99; 9mchhe8e"],
  ["Evaluation", "ForestPersons RGB val600 and ForestPersonsIR thermal val600"],
  ["Corrupted image cache", "none; transformations streamed in memory"],
  ["Uploaded media/data/models", "none"],
  ["Unexecuted", benchmark.unexecuted.join("; ")],
];
provenance.getRange("A1:B10").values = provenanceRows;
styleHeader(provenance.getRange("A1:B1"));
provenance.getRange("A1:B10").format.font = { name: font, size: 10 };
provenance.getRange("A:A").format.columnWidth = 28;
provenance.getRange("B:B").format.columnWidth = 110;
provenance.getRange("B2:B10").format.wrapText = false;
provenance.freezePanes.freezeRows(1);

workbook.recalculate();
const check = await workbook.inspect({
  kind: "table",
  range: "Phase16A12 Summary!A1:H13",
  include: "values,formulas",
  tableMaxRows: 20,
  tableMaxCols: 10,
});
await fs.writeFile(`${previewDir}/summary_inspect.ndjson`, check.ndjson, "utf8");
const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",
  options: { useRegex: true, maxResults: 300 },
  summary: "final formula error scan",
});
await fs.writeFile(`${previewDir}/formula_error_scan.ndjson`, errors.ndjson, "utf8");
for (const sheetName of ["Phase16A12 Summary", "Phase16A12 Results", "Phase16A12 Means", "Phase16A12 Provenance"]) {
  const preview = await workbook.render({ sheetName, autoCrop: "all", scale: 1, format: "png" });
  await fs.writeFile(`${previewDir}/${sheetName.replaceAll(" ", "_")}.png`, new Uint8Array(await preview.arrayBuffer()));
}
await fs.mkdir(outputPath.substring(0, outputPath.lastIndexOf("/")), { recursive: true });
const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(outputPath);
console.log(JSON.stringify({ outputPath, sheetsAdded: 4, rows: rows.length, previewDir }, null, 2));
