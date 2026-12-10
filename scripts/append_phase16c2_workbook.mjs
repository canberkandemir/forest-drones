import fs from "node:fs/promises";
import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const [previous, aggregate, output] = process.argv.slice(2);
const book = await SpreadsheetFile.importXlsx(await FileBlob.load(previous));
const data = JSON.parse(await fs.readFile(aggregate, "utf8"));
for (const [title, key] of [["AIResQ systems","metrics"],["AIResQ FROC","froc"],
                           ["AIResQ transfer","source_comparison"],["AIResQ size","size_recall"]]) {
  const rows = data[key], keys = Object.keys(rows[0]);
  const values = [keys, ...rows.map(row => keys.map(k => row[k]))];
  const sheet = book.worksheets.add(title);
  sheet.getRangeByIndexes(0,0,values.length,keys.length).values = values;
  sheet.getRangeByIndexes(0,0,1,keys.length).format.fill = "#BBDAEB";
  sheet.getUsedRange().format.autofitColumns();
  sheet.freezePanes.freezeRows(1);
}
await (await SpreadsheetFile.exportXlsx(book)).save(output);
