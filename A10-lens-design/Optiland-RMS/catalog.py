import csv,json,optiland,numpy as np
from pathlib import Path
from prescription import catalog_material,WAVELENGTHS_UM
items={}
for r in csv.DictReader((Path(optiland.__file__).parent/'database/catalog_nk.csv').open()):
 if r['group']!='glass':continue
 k=r['filename'].split('/')[1].upper()+':'+r['filename_no_ext']
 try:
  m=catalog_material(dict(catalog=r['filename'].split('/')[1].upper(),name=r['filename_no_ext']))
  a=m.n(np.array(WAVELENGTHS_UM)).tolist()
  if 1.3<a[1]<2.1 and .002<a[0]-a[2]<.09:items[k]=a
 except ValueError:pass
print(len(items))
json.dump(items,open('glass.json','w'))
