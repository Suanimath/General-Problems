from solve import *
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.fileio import save_optiland_file
from prescription import catalog_material,WAVELENGTHS_UM
from examples.make_optiland_exports import _relative_glass_paths
from challenge_evaluator import evaluate_design
label=sys.argv[1]
z,I=load(label)
_,a=ev(z,G[I],3)
lens=Optic(name='Six-element RMS '+label)
lens.surfaces.add(index=0,thickness=float('inf'))
for i in range(12):
 cat,key=names[I[i//2]].split(':',1)
 mat='air' if i%2 else catalog_material(dict(name=key,catalog=cat))
 lens.surfaces.add(index=i+1+int(i>5),radius=1/a[i],thickness=a[12+i]*(a[25] if i==5 else 1),material=mat)
 if i==5:
  lens.surfaces.add(index=7,thickness=a[17]*(1-a[25]),material='air',is_stop=True,aperture=RadialAperture(r_max=a[24]))
lens.surfaces.add(index=14,thickness=0.)
lens.set_aperture(aperture_type='float_by_stop_size',value=2*a[24])
lens.fields.set_type('angle')
for t in [0,7,10,12,14]:lens.fields.add(y=t,x=0.,vx=0.,vy=0.,weight=.2)
for w in WAVELENGTHS_UM:lens.wavelengths.add(value=w,is_primary=w==.5875618,weight=1/3)
file=label+'.optiland.json'
save_optiland_file(lens,file)
data=json.load(open(file));_relative_glass_paths(data)
json.dump(data,open(file,'w'),indent=2)
report=evaluate_design(data,challenge='rms')
json.dump(report,open(label+'.report.json','w'),indent=2)
print(report['status'],report['score'],str(report['violations'])[:300])
