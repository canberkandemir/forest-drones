import {SpreadsheetFile,Workbook} from '@oai/artifact-tool'
import fs from 'node:fs/promises'

const tables=JSON.parse(await fs.readFile('tables.json'))
const wb=Workbook.create()
for(const [i,{name,note,headers,rows,widths}] of tables.entries()){
 const sh=wb.worksheets.add('13 '+name)
 function banner(n,str,bg,size){
   const r=sh.getRangeByIndexes(n,0,1,Math.min(5,headers.length))
   r.merge()
   r.values=[[str]]
   r.format={fill:bg,font:{color:'#FFFFFF',bold:true,size},rowHeight:27,verticalAlignment:'center'}
 }
 banner(0,'LOGXY     /     '+String(i+1).padStart(2,'0')+'     '+name.toUpperCase(),'#13344E',15)
 banner(1,note,'#12685F',11)
 sh.freezePanes.freezeRows(3)
 const head=sh.getRangeByIndexes(2,0,1,headers.length)
 head.values=[headers.map(x=>x.replaceAll('_',' '))]
 head.format={fill:'#CDE9E7',font:{bold:true,color:'#12324B'},wrapText:true,rowHeight:36}
 const body=sh.getRangeByIndexes(3,0,rows.length,headers.length)
 body.values=rows
 body.format={font:{size:10,color:'#142F41'},verticalAlignment:'center',wrapText:true,rowHeight:widths.some(x=>x>=365)?68:42}
 widths.forEach((v,j)=>{
   sh.getRangeByIndexes(0,j,1,1).format.columnWidthPx=v
   if(rows.some(r=>typeof r[j]==='number'&&!Number.isInteger(r[j])))
     sh.getRangeByIndexes(3,j,rows.length,1).setNumberFormat('0.0000')
 })
 for(let j=0;j<rows.length;j+=2)sh.getRangeByIndexes(3+j,0,1,headers.length).format.fill='#EFF6F9'
}
const file=await SpreadsheetFile.exportXlsx(wb)
await file.save('candidate.xlsx')
