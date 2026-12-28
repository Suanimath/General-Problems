"""Collect unmodified catalog absorption coefficients for GPU pupil screening."""
from optical import *
def save_absorb(labels):
 keys=set()
 for tag in labels:
  fn=Path("models/"+tag+".npz")
  if fn.exists():keys.update(names[j] for j in np.unique(np.load(fn)['I']))
  else:keys.update(json.load(open("models/"+tag+".json"))['ids'])
 out=Path('runs/attenuation.json')
 data=json.loads(out.read_text()) if out.exists() else {}
 for key in sorted(keys-set(data)):data[key]=absorption(key).tolist()
 out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
 print('filters',len(data),'required',len(keys))
if __name__=='__main__':save_absorb(sys.argv[1:])
