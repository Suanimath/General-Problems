"""Extend the optical catalogue while retaining every previous integer identifier."""
from pathlib import Path
import optiland, numpy as np,csv,json,warnings
from prescription import catalog_material,WAVELENGTHS_UM
warnings.filterwarnings('ignore',message='This pattern is interpreted.*')
old=json.load(open('glass.json')); bad=json.load(open('excluded.json'))
rows=csv.DictReader((Path(optiland.__file__).parent/'database/catalog_nk.csv').open())
tot=0;extra={}
for row in rows:
 if row['group']!='glass':continue
 tot+=1
 spec=dict(catalog=row['filename'].split('/')[1].upper(),name=row['filename_no_ext'])
 key=spec['catalog']+':'+spec['name']
 if key in old or key in bad:continue
 try:
  m=catalog_material(spec)
  n=m.n(np.asarray(WAVELENGTHS_UM,dtype=float))
  if not np.all(np.isfinite(n)) or abs(n[0]-n[2])<1e-8:raise ValueError('no dispersion')
  for wl in WAVELENGTHS_UM:
   if not np.all(np.isfinite(m.k(wl))):raise ValueError('nonfinite k')
 except Exception as e:
  bad[key]=str(e)[:130];continue
 extra[key]=n.tolist()
print('entries',tot,'before',len(old),'extra',len(extra),'rejected or out of range',len(bad))
print(list(extra.items())[:15])
old.update(extra);json.dump(old,open('glass.json','w'));json.dump(bad,open('excluded.json','w'),indent=2)
