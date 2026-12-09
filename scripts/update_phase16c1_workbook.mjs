import fs from "node:fs/promises";
import path from "node:path";
import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const [base, directory, output] = process.argv.slice(2);
const book = await SpreadsheetFile.importXlsx(await FileBlob.load(base));
const read = async name => JSON.parse(await fs.readFile(path.join(directory, name), "utf8"));
const summary = await read("summary.json");
const final = await read("final_statistics.json");
function table(name, rows) {
  const sheet = book.worksheets.add(name);
  const columns = [...new Set(rows.flatMap(Object.keys))];
  const cells = [columns, ...rows.map(row => columns.map(key => row[key] ?? null))];
  sheet.getRangeByIndexes(0, 0, cells.length, columns.length).values = cells;
  sheet.getRangeByIndexes(0, 0, 1, columns.length).format.fill = "#B8DCE8";
  sheet.getUsedRange().format.autofitColumns();
  sheet.freezePanes.freezeRows(1);
}
table("16C1 Locked", Object.entries(summary.results).map(([model, data]) => ({model, ...data.point})));
table("16C1 Paired intervals", final.pairwise_all_metrics);
table("16C1 Matched FP", final.froc_operating_points);
table("16C1 Coverage", final.candidate_coverage);
await (await SpreadsheetFile.exportXlsx(book)).save(output);
