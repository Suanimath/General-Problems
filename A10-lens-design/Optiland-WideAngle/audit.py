"""Compare locked Optiland with the independent pupil autocorrelation."""
from precheck import *
import hashlib
def fixed(report):
 p=report['prescription'];rows=[]
 tags=[]
 for s in p['surfaces']:
  mat=s['material_after'];g=np.ones(3);alpha=np.zeros(3)
  if mat!='AIR':
   key=mat['catalog']+':'+mat['name'];tags.append(key)
   g=np.asarray(report['geometry']['elements'][len(tags)-1]['refractive_indices_FdC'])
   assert np.max(abs(g-G[names.index(key)]))<1.e-12
   alpha=absorption(key)
  rows.append(np.r_[0. if s['radius_mm'] is None else 1./s['radius_mm'],s['thickness_after_mm'],g,alpha])
 return np.stack(rows),p['stop_surface'],p['stop_radius_mm']
def audit(tag):
 r=json.load(open('models/'+tag+'.report.json'))
 assert r['official'] and r['eligible']
 args=fixed(r)
 internal=get(tag)
 assert args[1]==internal[1] and abs(args[2]-internal[2])<1.e-10 and np.max(abs(args[0]-internal[0]))<1.e-10
 d=report(tag,256,args=args)
 ref=np.array([r['mtf'][k]for k in ('tangential','sagittal')]).T
 delta=float(abs(ref-np.array(d['mtf'])[:,:,0]).max())
 print('MTF max abs',delta,'score difference',d['score'][0]-r['score'])
 assert delta<5.e-7
 dense=report(tag,512,args=args)
 ref2=np.array([r['mtf_convergence'][k]for k in ('dense_tangential','dense_sagittal')]).T
 delta2=float(abs(ref2-np.array(dense['mtf'])[:,:,0]).max())
 assert delta2<5.e-7
 faces=json.loads(Path('models/'+tag+'.json').read_bytes()).get('fixed_face_radii_mm')
 if faces is not None:
  radii=[u['clear_radius_mm']for k,u in enumerate(r['prescription']['surfaces']) if k!=args[1]]
  assert np.max(abs(np.asarray(faces)-radii))<1.e-11
 check=precheck(args,np.linspace(0,30,121),720,fixed_faces=faces)
 # Midfields are diagnostics, without additional score weight.
 diag=report(tag,96,fields=tuple(range(31)),freq=(10.,20.,40.,80.,100.),args=args)
 m=np.array(diag['mtf'])
 with open('runs/'+tag+'_fields.csv','w') as fp:
  print('angle_deg,frequency_lpmm,mtf_t,mtf_s',file=fp)
  for j in range(31):
   for i,nu in enumerate(diag['freq']):print(f'{j},{nu},{m[j,0,i]:.9f},{m[j,1,i]:.9f}',file=fp)
 p=Path('models/'+tag+'.optiland.json')
 result=dict(submission=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),eligible=r['eligible'],official=r['official'],score=r['score'],autocorrelation=d['score'][0],max_mtf_difference=delta,max_mtf_difference_dense=delta2,independent_check={k:float(v)for k,v in check.items()},min_mtf_20_intermediate=float(m[:,:,1].min()))
 print(result);json.dump(result,open('runs/'+tag+'_audit.json','w'),indent=2)
if __name__=='__main__':audit(sys.argv[1])
