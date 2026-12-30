"""I/O contract for the three centered Optiland archives. Optical units are mm."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from o6host import cp, pulse

FLAGS = ('--std=c++17', '--fmad=false', '--prec-div=true', '--prec-sqrt=true')
WAVES = (.4861327, .5875618, .6562725)
FIELDS = {'wide': (0.,10.,20.,30.), 'rms': (0.,7.,10.,12.,14.), 'doublet': (0.,1.5,3.)}


def require(ok, message):
    if not isinstance(ok,cp.ndarray) or not cp.all(ok).item():
        raise ValueError(message)


def dump(v):
    return v.get().tolist()


@lru_cache(maxsize=8)
def module(*parts):
    source = '\n'.join(Path(__file__).with_name(f).read_text() for f in parts)
    return cp.RawModule(code=source, backend='nvrtc', options=FLAGS)


def launch(mod, key, blocks, threads, *args):
    # Only array pointers and integer layout parameters cross this boundary.
    mod.get_function(key)((blocks,), (threads,),
                          tuple(cp.int32(x) if type(x) is int else x for x in args))


@dataclass(frozen=True)
class Lens:
    # rows = curvature, distance to next vertex, limiting clear radius or -1,
    #        n_F, n_d, n_C. The nominal blank radius is kept separately.
    rows: cp.ndarray
    names: tuple
    stop: int
    declared: cp.ndarray
    radius: cp.ndarray
    fields: cp.ndarray

    def metadata(self):
        return dict(post_media=list(self.names), stop=self.stop,
                    stop_radius_mm=dump(self.radius), fields_deg=dump(self.fields),
                    declared_radii=dump(self.declared), clear_radii=dump(self.rows[:,2]),
                    unknown_aperture_indices=dump(cp.where(self.declared<0.)[0]))


def _homogeneous(material):
    if material['propagation_model']['class']!='HomogeneousPropagation':
        raise ValueError('only homogeneous media are supported')


def _frame(geo):
    cs=geo['cs']
    if geo['type'] not in ('StandardGeometry','Plane') or cs.get('reference_cs') is not None:
        raise ValueError('unsupported surface frame')
    return [cs[k] for k in ('x','y','rx','ry','rz')]+[geo.get('conic',0.)]


def _interaction(s):
    inter=s['interaction_model']
    if (s['type']!='Surface' or inter['type']!='RefractiveReflectiveModel'
            or inter.get('is_reflective') is not False
            or inter.get('bsdf') is not None or inter.get('coating') is not None):
        raise ValueError('only bare refracting interfaces are supported')


def prescription(data, glass, task=None):
    """Validate the declared apertures and wavelength convention before tracing."""
    if data.get('pickups') or data.get('apodization') is not None or data.get('solves',{}).get('solves'):
        raise ValueError('resolve auxiliary controls before import')
    if data['aperture']['type']!='float_by_stop_size':
        raise ValueError('expected a physical stop diameter')
    f=data['fields']
    if f['field_definition']['field_type']!='AngleField' or f['telecentric']:
        raise ValueError('expected angle fields at infinity')
    fields=f['fields']
    if not 1<=len(fields)<=64:
        raise ValueError('unexpected field count')
    waves=data['wavelengths']['wavelengths']
    if (len(waves)!=3 or any(w['unit']!='um' for w in waves) or
            [w['is_primary'] for w in waves]!=[False,True,False]):
        raise ValueError('expected F/d/C with d primary')
    if data['wavelengths'].get('polarization','ignore')!='ignore':
        raise ValueError('polarization unsupported')
    wl=cp.asarray([[w['value'],w['weight']] for w in waves],cp.float64)
    angles=cp.asarray([[v[k] for k in ('x','y','vx','vy','weight')] for v in fields],cp.float64)
    if wl.shape!=(3,2) or angles.shape!=(len(fields),5):
        raise ValueError('scalar wavelength and field properties required')
    require((cp.abs(wl[:,0]-cp.asarray(WAVES))<1.e-10)&(cp.abs(wl[:,1]*3.-1.)<1.e-10),
            'expected equal-weight F/d/C')
    require(cp.all(angles[:,[0,2,3]]==0.) & (cp.abs(angles[:,1])<90.).all()
            & (cp.abs(angles[:,4]*len(fields)-1.)<1.e-10).all(),
            'expected equal-weight meridional fields without vignetting factors')
    if task is not None:
        target=FIELDS[task]
        if len(fields)!=len(target):raise ValueError('wrong number of fields for task')
        require(cp.abs(angles[:,1]-cp.asarray(target))<1.e-10,'incorrect task field list')
    surfaces=data['surface_group']['surfaces']
    if not 3<=len(surfaces)<=66:raise ValueError('expected 1–64 interfaces')
    obj,sensor=surfaces[0],surfaces[-1]
    if (obj['type']!='ObjectSurface' or obj['geometry']['type']!='Plane' or
            sensor['geometry']['type']!='Plane' or sensor.get('is_stop') or sensor.get('aperture')):
        raise ValueError('expected planar object and bare planar sensor')
    _interaction(sensor)
    distance=cp.asarray([obj['thickness'],obj['geometry']['cs']['z']],cp.float64)
    if distance.shape!=(2,):raise ValueError('non-scalar object location')
    require(cp.isinf(distance).all()&(distance[0]>0.)&(distance[1]<0.),
            'expected an object at negative infinity')
    rows=[]; names=[]; stops=[]; air=[]; apertures=[]
    frames=[_frame(obj['geometry']),_frame(sensor['geometry'])]
    for endpoint in (obj,sensor):
        m=endpoint['material_post']
        _homogeneous(m)
        if m['type']!='IdealMaterial':raise ValueError('expected air object and image space')
        air.append([m['index'],m['absorp']])
    for i,s in enumerate(surfaces[1:-1]):
        _interaction(s)
        geo=s['geometry']; frames.append(_frame(geo))
        ap=s.get('aperture')
        if ap is not None:
            if ap['type']!='RadialAperture':raise ValueError('nonradial aperture')
            apertures.append([ap['r_min'],ap['r_max']])
        m=s['material_post']
        _homogeneous(m)
        if m['type']=='Material':
            key=m['catalog']+':'+m['name']
            if key not in glass:raise ValueError('glass missing or excluded: '+key)
            n=glass[key]
            if len(n)!=3:raise ValueError('expected three refractive indices')
        elif m['type']=='IdealMaterial':
            air.append([m['index'],m['absorp']])
            key=None;n=[1.,1.,1.]
        else:raise ValueError('unknown material type')
        names.append(key)
        if type(s['is_stop']) is not bool:raise ValueError('invalid stop flag')
        if s['is_stop']:stops.append(i)
        plane=geo['type']=='Plane'
        # Optiland serializes the plane radius as Infinity. Do not pass that
        # sentinel through the finite-radius checks for spherical interfaces.
        rows.append([1. if plane else geo['radius'],plane,s['thickness'],geo['cs']['z'],
                     ap['r_max'] if ap is not None else -1.,*n])
    if names[-1] is not None or len(stops)!=1:raise ValueError('expected air exit and one stop')
    stop=stops[0]
    require(cp.asarray(air,cp.float64)==cp.asarray([1.,0.]),'non-air ideal material')
    require(cp.asarray(frames,cp.float64)==0.,'decenter, tilt or conic')
    if apertures:
        ap=cp.asarray(apertures,cp.float64)
        require((ap[:,0]==0.)&(ap[:,1]>0.)&cp.isfinite(ap[:,1]),'invalid aperture or obscuration')
    a=cp.asarray(rows,cp.float64)
    if a.shape!=(len(rows),8):raise ValueError('scalar surface parameters required')
    require(cp.isfinite(a),'invalid surface data')
    require((a[:,2]>=0.)&(a[:,0]!=0.)&(a[:,5:]>=1.).all(1),'radius, index or thickness')
    z=cp.concatenate((a[:,3],cp.asarray([sensor['geometry']['cs']['z']],cp.float64)))
    require((cp.abs(z[0])<1.e-9)&(cp.abs(z[1:]-z[:-1]-a[:,2])<1.e-9),'vertex/thickness mismatch')
    c=cp.where(a[:,1]!=0.,0.,1./a[:,0])
    require(cp.isfinite(c),'unrepresentable curvature')
    radius=cp.asarray(data['aperture']['value'],cp.float64)*.5
    if radius.ndim!=0:raise ValueError('stop diameter must be scalar')
    declared=a[:,4].copy()
    require(cp.isfinite(radius)&(radius>0.)&
            ((declared[stop]<0.)|(declared[stop]>=radius)),'invalid diameter or undersized stop surface')
    clear=declared.copy()
    clear[stop]=radius
    out=cp.ascontiguousarray(cp.column_stack((c,a[:,2],clear,a[:,5:])))
    return Lens(out,tuple(names),stop,declared,radius,angles[:,1].copy())


def load_lens(data, glass):
    """Original three-return API with the actual limiting stop radius."""
    lens=prescription(data,glass)
    return lens.rows,list(lens.names),lens.stop


def trace(rows,rays,**options):
    from .rays import trace_seeds
    return trace_seeds(rows,rays,**options)


def __getattr__(name):
    # Compatibility for early workbench callers. Keep contrast independent
    # of the ray and glass kernel loaders.
    if name in ('LocalABCD','block'):
        from .paraxial import LocalABCD,block
        return {'LocalABCD': LocalABCD, 'block':block}[name]
    raise AttributeError(name)
