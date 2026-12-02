#!/usr/bin/env node

import fs from "node:fs/promises";
import path from "node:path";
import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const [inputArg, benchmarkArg, outputArg, previewDirArg] = process.argv.slice(2);
if (!inputArg || !benchmarkArg || !outputArg || !previewDirArg) {
  throw new Error("Usage: update_phase16a11_benchmark_workbook.mjs <input.xlsx> <benchmark.json> <output.xlsx> <preview-dir>");
}
const inputPath = path.resolve(inputArg);
const benchmarkPath = path.resolve(benchmarkArg);
const outputPath = path.resolve(outputArg);
const previewDir = path.resolve(previewDirArg);
await fs.mkdir(previewDir, { recursive: true });

const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(inputPath));
const before = await workbook.inspect({ kind: "sheet", include: "id,name", maxChars: 6000 });
console.log(before.ndjson);
const firstSheet = workbook.worksheets.getItemAt(0);
const sourcePreview = await workbook.render({ sheetName: firstSheet.name, autoCrop: "all", scale: 1, format: "png" });
await fs.writeFile(path.join(previewDir, "source_first_sheet.png"), new Uint8Array(await sourcePreview.arrayBuffer()));

const benchmark = JSON.parse(await fs.readFile(benchmarkPath, "utf8"));
const sheetName = "Phase16A11 Thermal";
if (workbook.worksheets.items.some((sheet) => sheet.name === sheetName)) {
  throw new Error(`${sheetName} already exists; refusing to overwrite`);
}
const sheet = workbook.worksheets.add(sheetName);
sheet.showGridlines = false;
sheet.tabColor = "#1F4E78";
sheet.getRange("A2:N2").merge();
sheet.getRange("A2").values = [["Phase 16A.11 thermal preprocessing"]];
sheet.getRange("A2").format = { font: { name: "Arial", size: 15, bold: true, color: "#17365D" } };
sheet.getRange("A3:N3").merge();
sheet.getRange("A3").values = [["Calibration-only screening, fixed-threshold evaluation and matched train400 evidence — 2026-12-02"]];
sheet.getRange("A3").format = { font: { name: "Arial", size: 10, italic: true, color: "#5B6573" } };

const headers = ["Dataset", "Experiment", "AP", "AP50", "AP75", "AR100", "Precision", "Recall", "R20", "R40", "FP/image", "Threshold", "Latency ms", "Preprocess ms"];
const rows = [];
for (const row of benchmark.inference_and_matched_training) {
  rows.push([row.dataset, row.experiment, row.AP, row.AP50, row.AP75, row.AR100, row.precision, row.recall, row.R20, row.R40, row.FP_per_image, row.threshold, row.latency_ms, row.preprocessing_latency_ms]);
}
for (const row of benchmark.ForestPersonsIR_test1376) {
  rows.push([row.dataset, row.experiment, row.AP, row.AP50, row.AP75, row.AR100, row.precision, row.recall, row.R20, row.R40, row.FP_per_image, row.threshold, row.latency_ms, row.preprocessing_latency_ms]);
}
for (const row of benchmark.POP_calibration_development_test) {
  rows.push([row.dataset, row.experiment, row.AP, row.AP50, row.AP75, row.AR100, row.precision, row.recall, null, null, row.FP_per_image, row.threshold, null, null]);
}
sheet.getRange("A5:N5").values = [headers];
sheet.getRange("A6").write(rows);
sheet.getRange(`A5:N${5 + rows.length}`).format = { font: { name: "Arial", size: 9, color: "#1F2937" }, verticalAlignment: "center" };
sheet.getRange("A5:N5").format = { fill: "#1F4E78", font: { name: "Arial", size: 9, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", verticalAlignment: "center", wrapText: true };
sheet.getRange("A5:N5").format.rowHeight = 32;
sheet.getRange(`C6:N${5 + rows.length}`).format.numberFormat = "0.0000";
sheet.getRange("A:A").format.columnWidth = 28;
sheet.getRange("B:B").format.columnWidth = 28;
for (const col of ["C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N"]) sheet.getRange(`${col}:${col}`).format.columnWidth = 13;
sheet.freezePanes.freezeRows(5);

const notesRow = 8 + rows.length;
sheet.getRange(`A${notesRow}:N${notesRow}`).merge();
sheet.getRange(`A${notesRow}`).values = [["Notes"]];
sheet.getRange(`A${notesRow}`).format = { fill: "#D9EAF7", font: { name: "Arial", size: 10, bold: true, color: "#17365D" } };
sheet.getRange(`A${notesRow + 1}:N${notesRow + 3}`).merge();
sheet.getRange(`A${notesRow + 1}`).values = [["Gaussian radius 1.0 was selected only from ForestPersonsIR calibration100 and POP calibration200. Test1376 and POP test900 are historically exposed. POP visibility metrics are unavailable. Candidate coverage is post-NMS only; raw all-grid candidates were not regenerated. Thermal values are rendered 8-bit intensities, not radiometric temperature."]];
sheet.getRange(`A${notesRow + 1}`).format = { font: { name: "Arial", size: 9, color: "#1F2937" }, wrapText: true, verticalAlignment: "top" };

workbook.recalculate();
const inspect = await workbook.inspect({ kind: "table", sheetId: sheetName, range: `A2:N${notesRow + 3}`, include: "values,formulas", tableMaxRows: 30, tableMaxCols: 14, maxChars: 16000 });
console.log(inspect.ndjson);
const errors = await workbook.inspect({ kind: "match", searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!", options: { useRegex: true, maxResults: 300 }, summary: "Phase16A11 formula error scan" });
console.log(errors.ndjson);
const preview = await workbook.render({ sheetName, autoCrop: "all", scale: 1, format: "png" });
await fs.writeFile(path.join(previewDir, "phase16a11_thermal.png"), new Uint8Array(await preview.arrayBuffer()));
await fs.mkdir(path.dirname(outputPath), { recursive: true });
const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(outputPath);
console.log(JSON.stringify({ inputPath, outputPath, sheetName, rows: rows.length, previewDir }, null, 2));
