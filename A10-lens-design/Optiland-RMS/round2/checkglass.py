from solve import *
from prescription import catalog_material,WAVELENGTHS_UM
import warnings
warnings.filterwarnings('ignore',message='This pattern is interpreted.*')
values=np.array(WAVELENGTHS_UM)
bad={}
for key in dict.fromkeys(load_keys:=json.load(open('models/choice3.json'))['ids']+names):
 try:
  cat,name=key.split(':')
  mat=catalog_material(dict(catalog=cat,name=name))
  n=mat.n(values)
  if not np.allclose(n,catalog[key],rtol=1e-12,atol=1e-12):raise ValueError('index mismatch')
  for w in WAVELENGTHS_UM:
   if not np.all(np.isfinite(mat.k(w))):raise ValueError('nonfinite extinction')
 except Exception as e:
  bad[key]=str(e)
  if len(bad)<15:print(key,str(e)[:125])
print('excluded',len(bad))
json.dump(bad,open('excluded.json','w'),indent=2)
