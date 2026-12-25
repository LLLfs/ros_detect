from pathlib import Path
from openpyxl import load_workbook
import csv
root=Path('results/validated')
with open(root/'comparison.csv','w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f)
 w.writerow(['mode','file','reference','jetson','reference_area','jetson_area','reference_length','jetson_length'])
 for p in sorted(Path('Wheat_FHB_analytic_platform-1.15/Analysis_results').glob('*.xlsx')):
  def read(x):return {r[0]:r for r in list(load_workbook(x,data_only=True).active.values)[1:]}
  ref=read(p);res=read(root/p.name)
  print(p.name, len(ref),len(res))
  for k,r in res.items():
   c=ref[k];w.writerow([p.stem,k,c[6],r[6],c[2],r[2],c[4],r[4]])
   print(k,c[6],r[6],round(c[2],2),round(r[2],2),round(c[4],2),round(r[4],2))
