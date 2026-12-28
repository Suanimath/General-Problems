"""Serialize one design and run the independently locked official evaluator."""
from model import *
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.fileio import save_optiland_file
from prescription import catalog_material,WAVELENGTHS_UM
from examples.make_optiland_exports import _relative_glass_paths
from challenge_evaluator import evaluate_design

def build(label):
 p=json.load(open('models/'+label+'.json'))
 slot=p['slot'];face=slot-8 if slot>=8 else -1;gap=2*slot-1 if slot<8 else -1
 a=physical(*load(label),slot,p['efl'],p['fno'])
 assert np.max(abs(a-np.array(p['physical'])))<1.e-10
 radii=p.get('fixed_face_radii_mm')
 if radii is not None:
  assert gap>=0 and len(radii)==16 and np.all(np.isfinite(radii)) and min(radii)>0
 lens=Optic(name='Eight-element wide angle '+label)
 lens.surfaces.add(index=0,thickness=float('inf'))
 for i in range(16):
  cat,name=p['ids'][i//2].split(':',1)
  mat='air' if i%2 else catalog_material(dict(name=name,catalog=cat))
  ap=a[32] if i==face else radii[i] if radii is not None else None
  lens.surfaces.add(index=i+1+int(gap>=0 and i>gap),radius=1/a[i] if a[i]!=0 else float('inf'),thickness=a[16+i]*(a[33] if i==gap else 1),material=mat,is_stop=(i==face),**(dict(aperture=RadialAperture(r_max=ap)) if ap is not None else {}))
  if i==gap:lens.surfaces.add(index=i+2,thickness=a[i+16]*(1-a[33]),material='air',is_stop=True,aperture=RadialAperture(r_max=a[32]))
 lens.surfaces.add(index=18-int(face>=0),thickness=0.)
 lens.set_aperture(aperture_type='float_by_stop_size',value=2*a[32])
 lens.fields.set_type('angle')
 for t in [0,10,20,30]:lens.fields.add(y=t,x=0.,vx=0.,vy=0.,weight=.25)
 for w in WAVELENGTHS_UM:lens.wavelengths.add(value=w,is_primary=w==.5875618,weight=1/3)
 file='models/'+label+'.optiland.json'
 save_optiland_file(lens,file)
 data=json.load(open(file));_relative_glass_paths(data)
 json.dump(data,open(file,'w'),indent=2)
 return data
def run(label):
 if label=='base':data=json.load(open(Path(os.environ['RELEASE'])/'examples'/'wide_angle.noapertures.optiland.json'))
 else:data=build(label)
 start=time.time()
 report=evaluate_design(data,challenge='wide_angle')
 json.dump(report,open('models/'+label+'.report.json','w'),indent=2)
 print(label,report['status'],report['score'],report['official'],round(time.time()-start,2),str(report['violations'])[:500])
 if 'mtf' in report:print('T',report['mtf']['tangential'],'S',report['mtf']['sagittal'],report['mtf_convergence'])
if __name__=='__main__':run(sys.argv[1])
