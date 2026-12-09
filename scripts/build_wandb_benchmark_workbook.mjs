#!/usr/bin/env node

import fs from "node:fs/promises";
import path from "node:path";
import { Workbook, SpreadsheetFile } from "@oai/artifact-tool";

const [exportRootArg, outputArg] = process.argv.slice(2);
if (!exportRootArg || !outputArg) {
  throw new Error("Usage: build_wandb_benchmark_workbook.mjs <export-root> <output.xlsx>");
}
const exportRoot = path.resolve(exportRootArg);
const outputPath = path.resolve(outputArg);
const trackingRoot = path.resolve(exportRoot, "../..");
const version = path.basename(exportRoot);
const fontFamily = "Arial";
const provenance = JSON.parse(
  await fs.readFile(path.join(exportRoot, "metric_provenance.json"), "utf8"),
);
const reportingRunId = provenance.retrospective_reporting?.run_id ?? "unavailable";

async function csvMatrix(filePath) {
  const text = await fs.readFile(filePath, "utf8");
  const imported = await Workbook.fromCSV(text, { sheetName: "Imported" });
  const sheet = imported.worksheets.getItemAt(0);
  const used = sheet.getUsedRange();
  return used ? used.values : [];
}

function columnName(index) {
  let result = "";
  let value = index + 1;
  while (value > 0) {
    value -= 1;
    result = String.fromCharCode(65 + (value % 26)) + result;
    value = Math.floor(value / 26);
  }
  return result;
}

function styleDataSheet(sheet, matrix) {
  if (!matrix.length || !matrix[0].length) return;
  const rows = matrix.length;
  const cols = matrix[0].length;
  const last = columnName(cols - 1);
  const range = sheet.getRange(`A1:${last}${rows}`);
  range.format.font = { name: fontFamily, size: 9, color: "#1F2937" };
  range.format.verticalAlignment = "center";
  sheet.getRange(`A1:${last}1`).format = {
    fill: "#1F4E78",
    font: { name: fontFamily, size: 9, bold: true, color: "#FFFFFF" },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    wrapText: true,
  };
  sheet.getRange(`A1:${last}1`).format.rowHeight = 34;
  sheet.freezePanes.freezeRows(1);
  sheet.showGridlines = false;
  const widths = matrix[0].map((header) => {
    const name = String(header ?? "").toLowerCase();
    if (name.includes("source_file") || name.includes("url") || name.includes("protocol")) return 34;
    if (name.includes("configuration") || name.includes("name")) return 24;
    if (name.includes("dataset") || name.includes("model")) return 20;
    return 13;
  });
  widths.forEach((width, index) => {
    sheet.getRange(`${columnName(index)}:${columnName(index)}`).format.columnWidth = width;
  });
  const headers = matrix[0].map((value) => String(value));
  for (const dateHeader of ["created_at", "updated_at", "retrieved_at"]) {
    const index = headers.indexOf(dateHeader);
    if (index >= 0 && rows > 1) {
      sheet.getRange(`${columnName(index)}2:${columnName(index)}${rows}`).format.numberFormat = "yyyy-mm-dd hh:mm:ss";
    }
  }
  for (const metric of ["AP", "AP50", "AP75", "AR100", "precision", "recall", "R20", "R40", "R70", "R100", "FP_per_image", "threshold"]) {
    const index = headers.indexOf(metric);
    if (index >= 0 && rows > 1) {
      sheet.getRange(`${columnName(index)}2:${columnName(index)}${rows}`).format.numberFormat = "0.0000";
    }
  }
}

const workbook = Workbook.create();
const summary = workbook.worksheets.add("Summary");
summary.showGridlines = false;
summary.getRange("A2:H2").merge();
summary.getRange("A2").values = [["LogXY W&B research evidence"]];
summary.getRange("A2").format = {
  font: { name: fontFamily, size: 16, bold: true, color: "#17365D" },
};
summary.getRange("A3:H3").merge();
summary.getRange("A3").values = [[`Historical recovery and benchmark export ${version}`]];
summary.getRange("A3").format = { font: { name: fontFamily, size: 10, italic: true, color: "#5B6573" } };
summary.getRange("A5:B11").values = [
  ["Measure", "Value"],
  ["W&B runs in recovered catalog", null],
  ["Finished runs", null],
  ["Failed, crashed or killed runs", null],
  ["Registry-accepted primary runs", null],
  ["Normalized benchmark rows", null],
  ["Metric discrepancies", null],
];
summary.getRange("B6").formulas = [["=COUNTA('Run Catalog'!A:A)-1"]];
summary.getRange("B7").formulas = [["=COUNTIF('Run Catalog'!D:D,\"finished\")"]];
summary.getRange("B8").formulas = [["=B6-B7"]];
summary.getRange("B9").formulas = [["=COUNTIF('Run Catalog'!F:F,TRUE)"]];
summary.getRange("B10").formulas = [["=COUNTA('Normalized Metrics'!A:A)-1"]];
summary.getRange("B11").formulas = [["=COUNTA('Discrepancies'!A:A)-1"]];
summary.getRange("A5:B5").format = {
  fill: "#1F4E78",
  font: { name: fontFamily, size: 10, bold: true, color: "#FFFFFF" },
};
summary.getRange("A6:A11").format.font = { name: fontFamily, size: 10, bold: true, color: "#1F2937" };
summary.getRange("B6:B11").format = {
  font: { name: fontFamily, size: 11, bold: true, color: "#17365D" },
  numberFormat: "#,##0",
};
summary.getRange("D5:H5").merge();
summary.getRange("D5").values = [["Evidence policy"]];
summary.getRange("D5").format = {
  fill: "#D9EAF7",
  font: { name: fontFamily, size: 10, bold: true, color: "#17365D" },
};
summary.getRange("D6:H10").merge();
summary.getRange("D6").values = [[
  "Primary comparisons include registry-accepted results only. Failed runs, smoke tests and superseded duplicates remain in the catalog for provenance. The retrospective W&B run uploads aggregate scalar tables only. Datasets, images, predictions, annotations, caches, checkpoints and credentials remain local."
]];
summary.getRange("D6").format = {
  font: { name: fontFamily, size: 10, color: "#1F2937" },
  wrapText: true,
  verticalAlignment: "top",
};
summary.getRange("A13:H13").merge();
summary.getRange("A13").values = [["Retrospective W&B run"]];
summary.getRange("A13").format = { fill: "#E2F0D9", font: { name: fontFamily, size: 10, bold: true, color: "#375623" } };
summary.getRange("A14:H14").merge();
summary.getRange("A14").values = [[`${reportingRunId}  |  aggregate tables and native W&B plots  |  no new training or inference`]];
summary.getRange("A14").format = { font: { name: fontFamily, size: 10, color: "#1F2937" } };
summary.getRange("A:A").format.columnWidth = 34;
summary.getRange("B:B").format.columnWidth = 15;
summary.getRange("C:C").format.columnWidth = 3;
for (const col of ["D", "E", "F", "G", "H"]) summary.getRange(`${col}:${col}`).format.columnWidth = 16;

const coreFiles = [
  ["Run Catalog", path.join(exportRoot, "wandb_runs.csv")],
  ["Normalized Metrics", path.join(exportRoot, "wandb_normalized_metrics.csv")],
  ["Discrepancies", path.join(exportRoot, "metric_discrepancies.csv")],
];
for (const [name, file] of coreFiles) {
  const matrix = await csvMatrix(file);
  const sheet = workbook.worksheets.add(name);
  if (matrix.length) sheet.getRange("A1").write(matrix);
  styleDataSheet(sheet, matrix);
}

const comparisonNames = [
  ["RGB Detection", "rgb_detection"],
  ["Thermal Detection", "thermal_detection"],
  ["Few Shot", "few_shot"],
  ["Few Shot Completion", "few_shot_completion"],
  ["Error Decomposition", "error_decomposition"],
  ["DINO-WM", "dino_wm_temporal"],
  ["RGB TTA", "rgb_tta"],
  ["Thermal TTA", "thermal_tta"],
  ["Domain Adaptation", "domain_adaptation"],
  ["Mixed Replay", "mixed_domain_replay"],
  ["Thermal YOLO", "thermal_yolo"],
  ["Occlusion Training", "occlusion_training"],
  ["Visibility Training", "visibility_training"],
  ["Scale Training", "scale_training"],
  ["Feature Representation", "feature_representation"],
  ["Uncertainty", "uncertainty_estimation"],
  ["Scene Disjoint", "scene_disjoint_evaluation"],
  ["Hard Negatives", "hard_negative_training"],
  ["Cross Dataset", "cross_dataset_generalization"],
  ["Multiview Temporal", "multiview_temporal"],
  ["Alt Detectors AD", "alternative_detectors_anomaly"],
  ["RGB Thermal Fusion", "rgb_thermal_fusion"],
];
for (const [sheetName, folder] of comparisonNames) {
  const file = path.join(trackingRoot, "comparisons", folder, `${folder}_${version}.csv`);
  const matrix = await csvMatrix(file);
  const sheet = workbook.worksheets.add(sheetName);
  if (matrix.length) sheet.getRange("A1").write(matrix);
  styleDataSheet(sheet, matrix);
  if (sheetName === "Scene Disjoint" && matrix.length > 1) {
    sheet.getRange("A:A").format.columnWidth = 45;
    sheet.getRange("C:C").format.columnWidth = 38;
    sheet.getRange("D:D").format.columnWidth = 34;
    sheet.getRange("E:E").format.columnWidth = 20;
    sheet.getRange("F:F").format.columnWidth = 24;
    sheet.getRange("G:G").format.columnWidth = 20;
    sheet.getRange("H:H").format.columnWidth = 48;
    sheet.getRange("X:X").format.columnWidth = 52;
    sheet.getRange(`A2:X${matrix.length}`).format.rowHeight = 32;
    sheet.getRange(`A2:A${matrix.length}`).format.wrapText = true;
    sheet.getRange(`H2:H${matrix.length}`).format.wrapText = true;
    sheet.getRange(`X2:X${matrix.length}`).format.wrapText = true;
  }
  if (sheetName === "Few Shot Completion" && matrix.length > 1) {
    sheet.getRange("A:A").format.columnWidth = 45;
    sheet.getRange("C:C").format.columnWidth = 38;
    sheet.getRange("D:D").format.columnWidth = 42;
    sheet.getRange("G:G").format.columnWidth = 34;
    sheet.getRange("X:X").format.columnWidth = 50;
    sheet.getRange(`A2:X${matrix.length}`).format.rowHeight = 32;
    for (const column of ["A", "C", "D", "G", "X"]) {
      sheet.getRange(`${column}2:${column}${matrix.length}`).format.wrapText = true;
    }
  }
  if (sheetName === "Error Decomposition" && matrix.length > 1) {
    sheet.getRange("A:A").format.columnWidth = 44;
    sheet.getRange("C:C").format.columnWidth = 36;
    sheet.getRange("D:D").format.columnWidth = 32;
    sheet.getRange("G:G").format.columnWidth = 28;
    sheet.getRange("X:X").format.columnWidth = 52;
    sheet.getRange(`A2:X${matrix.length}`).format.rowHeight = 32;
    for (const column of ["A", "C", "D", "G", "X"]) {
      sheet.getRange(`${column}2:${column}${matrix.length}`).format.wrapText = true;
    }
  }
}

workbook.recalculate();
const featureRepresentationCheck = await workbook.inspect({
  kind: "table",
  range: "'Feature Representation'!A1:X11",
  include: "values,formulas",
  tableMaxRows: 12,
  tableMaxCols: 24,
  maxChars: 12000,
});
const uncertaintyCheck = await workbook.inspect({
  kind: "table",
  range: "'Uncertainty'!A1:X23",
  include: "values,formulas",
  tableMaxRows: 24,
  tableMaxCols: 24,
  maxChars: 16000,
});
const sceneDisjointCheck = await workbook.inspect({
  kind: "table",
  range: "'Scene Disjoint'!A1:X10",
  include: "values,formulas",
  tableMaxRows: 10,
  tableMaxCols: 24,
  maxChars: 12000,
});
const fewShotCompletionCheck = await workbook.inspect({
  kind: "table",
  range: "'Few Shot Completion'!A1:X10",
  include: "values,formulas",
  tableMaxRows: 10,
  tableMaxCols: 24,
  maxChars: 12000,
});
const errorDecompositionCheck = await workbook.inspect({
  kind: "table",
  range: "'Error Decomposition'!A1:X10",
  include: "values,formulas",
  tableMaxRows: 10,
  tableMaxCols: 24,
  maxChars: 12000,
});
const formulaErrorCheck = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",
  options: { useRegex: true, maxResults: 300 },
  summary: "final formula error scan",
});
await fs.mkdir(path.dirname(outputPath), { recursive: true });
const previewDir = path.join(exportRoot, "workbook_previews");
await fs.mkdir(previewDir, { recursive: true });
for (const sheet of workbook.worksheets.items) {
  const preview = await workbook.render({ sheetName: sheet.name, autoCrop: "all", scale: 1, format: "png" });
  await fs.writeFile(path.join(previewDir, `${sheet.name.replace(/[^A-Za-z0-9]+/g, "_")}.png`), new Uint8Array(await preview.arrayBuffer()));
}
const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(outputPath);
console.log(JSON.stringify({
  outputPath,
  previewDir,
  sheets: workbook.worksheets.items.map((sheet) => sheet.name),
  featureRepresentationCheck: featureRepresentationCheck.ndjson,
  uncertaintyCheck: uncertaintyCheck.ndjson,
  sceneDisjointCheck: sceneDisjointCheck.ndjson,
  fewShotCompletionCheck: fewShotCompletionCheck.ndjson,
  errorDecompositionCheck: errorDecompositionCheck.ndjson,
  formulaErrorCheck: formulaErrorCheck.ndjson,
}, null, 2));
