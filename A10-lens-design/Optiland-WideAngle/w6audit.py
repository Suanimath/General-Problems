"""GPU-only wide-angle re-read, physical verification and complex OTF audit.

This is a separate optical engine. It does not run the official CPU judge.
Run in a GPUQ CUDA allocation with o6host importable, from Optiland-WideAngle.
The host handles file structure, launches, pacing and device byte transfers.
"""
import argparse
import hashlib
from copy import deepcopy
from array import array
from pathlib import Path
import json
import re

from o6host import cp, ident, pulse


def read(path):
    return json.loads(Path(path).read_bytes())


def to_device(values):
    buf = array('d', values)
    data = cp.empty(len(buf), dtype=cp.float64)
    data.data.copy_from_host(buf.buffer_info()[0], data.nbytes)
    return data


def retrieve(data):
    buf = array('d')
    buf.frombytes(bytes(data.nbytes))
    data.data.copy_to_host(buf.buffer_info()[0], data.nbytes)
    return buf.tolist()


def check(cond, where):
    if not cond:
        raise ValueError(where)


def catalog(provenance=None):
    def snapshot(name):
        data=Path(name).read_bytes()
        if provenance is not None:
            provenance[name]=hashlib.sha256(data).hexdigest()
        return json.loads(data)
    return snapshot('glass.json'), snapshot('runs/bulk_power.json')['known'], snapshot('excluded.json')


def entry(key, cat):
    ns, al, excluded = cat
    check(key in ns and key in al and key not in excluded, 'Missing / excluded glass '+key)
    check(len(ns[key]) == len(al[key]) == 3, 'Expected 3 spectral samples')
    return ns[key], al[key]


def prescription(data,provenance=None):
    cat = catalog(provenance)
    a = data['aperture']
    check(a['type']=='float_by_stop_size', 'Expected aperture type float_by_stop_size')
    check(data.get('apodization') is None and not data.get('pickups') and
          not data.get('solves',{}).get('solves'), 'Unsupported auxiliary controls')
    all_surfaces = data['surface_group']['surfaces']
    surfaces = all_surfaces[1:-1]
    check(all_surfaces[0]['type']=='ObjectSurface' and all_surfaces[-1]['geometry']['type']=='Plane',
          'Non-standard object or sensor')
    ambient=all_surfaces[0]['material_post']
    sensor=all_surfaces[-1]['geometry']['cs']
    check(ambient['type']=='IdealMaterial' and sensor.get('reference_cs') is None,
          'Expected air object space and centered sensor')
    frame=[all_surfaces[0]['thickness'],ambient['index'],ambient['absorp'],sensor['x'],sensor['y'],
           sensor['rx'],sensor['ry'],sensor['rz']]
    check(1 <= len(surfaces) <= 17, 'Expected 1-17 surfaces')
    stop, = [i for i,s in enumerate(surfaces) if s['is_stop']]
    rows = [len(surfaces), stop, a['value'], all_surfaces[-1]['geometry']['cs']['z']]
    prev = None
    glass = []
    for i,s in enumerate(surfaces):
        g = s['geometry']
        cs, r, mat, im = g['cs'],s['aperture'],s['material_post'],s['interaction_model']
        check(s['type']=='Surface' and g['type'] in ('StandardGeometry','Plane') and cs.get('reference_cs') is None,
              'Expected centered spherical/plane interfaces')
        check(r and r['type']=='RadialAperture','Need explicit radial clear apertures')
        check(im['type']=='RefractiveReflectiveModel' and not im.get('is_reflective') and
              im.get('coating') is None and im.get('bsdf') is None,'Unexpected optical interaction')
        check(mat['propagation_model']['class']=='HomogeneousPropagation','Expected homogeneous propagation')
        if mat['type']=='Material':
            key = mat['catalog']+':'+mat['name']
            n,al = entry(key,cat)
            glass.append(key)
        else:
            check(mat['type']=='IdealMaterial','Unrecognized medium')
            key = None
            n = [mat['index']]*3
            al = [mat['absorp']]*3
        check(prev != key or (key is None and i == stop), 'Duplicate medium')
        prev = key
        radius = g['radius'] if g['type']=='StandardGeometry' else all_surfaces[0]['thickness']
        rows.extend([radius,s['thickness'],r['r_max'],cs['z'],key is not None,*n,*al,
                     g.get('conic',0.),cs['x'],cs['y'],cs['rx'],cs['ry'],cs['rz'],r['r_min']])
    check(prev is None, 'Image space must be air')
    return to_device(rows), glass, len(surfaces), to_device(frame)


class Engine:
    def __init__(self, fft_check=False, *, extra_kernels=''):
        self.fft_check = fft_check
        source=Path(__file__).with_suffix('.cu').read_text()
        if fft_check:
            source+='\n'+Path(__file__).with_name('w6audit_fft.cu').read_text()
        if extra_kernels:
            source+='\n'+extra_kernels
        self.fft_reports={}
        self.kernel = cp.RawModule(code=source,
                options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
        self.store = cp.empty(8192, dtype=cp.uint8)
        self.dist = cp.empty(3001,dtype=cp.float64)
        self.image = cp.empty(524288,dtype=cp.float64)
        self.block = cp.empty(24576,dtype=cp.float64)
        self.metrics = cp.empty(98,dtype=cp.float64)

    def call(self, name, grid, *args):
        self.kernel.get_function(name)(grid,(128,),args)

    def geometry(self, p, dense, export=False):
        d = self.store
        d.data.memset(0,d.nbytes)
        self.call('init',(1,),p,d)
        if not export:
            self.call('mechanical',(1,),p,d)
        self.call('references',(12,),d)
        self.call('distortion',(24,),d,self.dist)
        self.call('dist_max',(1,),d,self.dist)
        pulse()
        self.call('verify',(11,93),d,0)
        pulse()
        if dense:
            for offset in range(0,183,24):
                self.call('verify',(38,24),d,offset)
                pulse()
        pulse(force=True)

    def wave(self, n):
        grid = {256:(512,),512:(2048,)}[n]
        out = cp.empty(264,dtype=cp.float64)
        if self.fft_check:
            from w6audit_fft import FFTCheck
            fft=FFTCheck(self,n)
        for k in range(12):
            self.call('pupil',grid,self.store,self.image,k)
            self.call('correlate',grid,self.store,self.image,self.block,k)
            self.call('mono',(1,),self.store,self.block,out,k,n)
            if self.fft_check:
                fft.sample(k,out)
            pulse()
        self.call('score',(1,),self.store,out)
        if self.fft_check:
            delta = retrieve(fft.finish(out))
            self.fft_reports[str(n)]=dict(zip(('fft_score','fft_minus_direct','max_complex_otf_delta',
                                               'max_mtf_delta','max_throughput_delta','passed'),delta))
        pulse(force=True)
        return out

    def make_lens(self, payload, tag):
        """Convert a KWp3 contact or a physically separated E3 and E4."""
        g = payload['glass']
        cat = catalog()
        rows = list(payload['phys'][:33])
        check(len(rows)==33 and len(g)==len(payload['ns'])==len(payload['al'])==8,
              'Expected KWp3 optics, 8 glasses, ns and al')
        for key,n,a in zip(g,payload['ns'],payload['al']):
            cn,ca = entry(key,cat)
            check(len(n)==len(a)==3,'Expected F/d/C arrays')
            rows.extend([*cn,*ca,*n,*a])
        air = payload.get('air34',False)
        check(type(air) is bool,'Unknown E3/E4 topology')
        stop = payload.get('stop_surface',6 if air else 5)
        check(type(stop) is int and stop in range(16 if air else 15),'Unknown physical stop')
        check(payload.get('physical_stop', True) is True,'Cannot export an interpolated pupil')
        rows.extend([stop,int(air)])
        state = to_device(rows)
        p = cp.empty(4096,dtype=cp.uint8)
        flag = cp.empty(1,dtype=cp.float64)
        self.call('build',(1,),state,p,flag)
        pulse()
        check(bool(retrieve(flag)[0]),'Catalog indices, absorption or E3/E4 contact mismatch')
        self.geometry(p,True,export=True)
        out = cp.empty(66 if air else 62,dtype=cp.float64)
        self.call('cover',(1,),self.store,p,out)
        pulse()
        diam,z,*geometry=retrieve(out)
        data=read('models/s4ash.optiland.json')
        data['name']='Eight element wide-angle objective '+tag
        data['aperture']['value']=diam
        surf=data['surface_group']['surfaces']
        if air:
            # Reuse an uncoated glass-to-air boundary. Rebuild every
            # optical dimension from the device result immediately below.
            surf.insert(6,deepcopy(surf[2]))
        surf[-1]['geometry']['cs']['z']=z
        it=iter(geometry)
        glasses=iter(g)
        for idx,(s,(r,t,z,clear)) in enumerate(zip(surf[1:-1],zip(it,it,it,it),strict=True)):
            s['is_stop']=(idx==stop)
            s['geometry']['radius']=r
            s['geometry']['cs']['z']=z
            s['thickness']=t
            s['aperture']['r_max']=clear
            m=s['material_post']
            if m['type']=='Material':
                catalog_name,glass=next(glasses).split(':',1)
                if catalog_name=='MISC':
                    check(glass.startswith('Rubin-'),'Only MISC soda-lime Rubin entries supported')
                    path='misc/soda-lime'
                else:
                    path=catalog_name.lower()
                m.update(catalog=catalog_name,name=glass,
                         filename=f'optiland/database/data-nk/glass/{path}/{glass}.yml')
        check(not list(glasses),'Incompatible template')
        return json.dumps(data,indent=2).encode()

    def contrast(self, values):
        costs=cp.empty(45,dtype=cp.float64)
        self.call('contrast_budget',(1,),values,costs)
        pulse()
        vals=retrieve(costs)
        it=iter(vals[:36])
        labels=('amplitude_overlap','monochromatic_phase_loss','chromatic_registration_loss','score')
        terms=[dict(zip(labels,v)) for v in zip(it,it,it,it)]
        names=('pupil_boundary','amplitude_variation','monochromatic_phase','colour_registration')
        return dict(axis_TS=terms[:8],total=terms[-1],
                    weighted_loss_fraction=dict(zip(names,vals[36:40])),
                    lag_only_uniform_pupil=vals[40],
                    weighted_cost=dict(zip(names,vals[41:45])))

    def compare(self,path,a,b,pilot):
        ref=read(path)
        if ref.get('challenge')=='wide_angle':
            check(ref.get('evaluator_version')=='2.1.0' and ref.get('eligible'), 'Expected eligible v2.1.0 archive')
            rule='archived v2.1.0'
            m=ref['mtf']
            v=ref['mtf_convergence']
            raw=[ref['score'],*m['tangential'],*m['sagittal'],*v['dense_tangential'],*v['dense_sagittal']]
            split=1
        elif 'ind256' in ref:
            rule='W5 diagnostic'
            raw=[ref['ind256']['base'],*ref['ind256']['mtf'],*ref['ind512']['mtf']]
            split=0
        else:
            rule='W6 diagnostic'
            raw=[ref['grid256']['score'],*ref['grid256']['mtf_TS'],*ref['grid512']['mtf_TS']]
            split=0
        check(len(raw)==17,'Bad archived MTF dimensions')
        out=cp.empty(8,dtype=cp.float64)
        baseline=to_device(raw)
        self.call('compare_reference',(1,),baseline,a,b,out,split)
        pulse()
        vals=retrieve(out)
        names=('reference_score','score_minus_reference','max_abs_mtf_delta','reference_internal_roundoff')
        return dict(file=str(path),source=rule,
                    grid256=dict(zip(names,vals[:4])),grid512=None if pilot else dict(zip(names,vals[4:])))

    def audit(self, data, pilot=False, dense=False, compare=None):
        self.fft_reports={}
        provenance={}
        p, glasses, m, frame = prescription(data,provenance)
        self.geometry(p,dense)
        self.call('frames',(1,),self.store,frame)
        a = self.wave(256)
        b = a if pilot else self.wave(512)
        self.metrics.data.memset(0,self.metrics.nbytes)
        self.call('report',(1,),self.store,a,b,self.metrics,int(not pilot))
        pulse()
        r = retrieve(self.metrics)
        report = dict(engine='w6audit FP64 CUDA direct linear autocorrelation',hardware=ident(),
                      official_judge=False, catalog_sha256=provenance,
                      mode='pilot' if pilot else 'dense' if dense else 'dual',
                      cufft_crosscheck=self.fft_reports or None,
                      glass=glasses, surface_numbering='zero-based excluding object, including stop',
                      mechanical=dict(zip(('pass efl f_number epd exit_pupil_z bfd ttl elements min_center '
                          'min_edge edge_surface min_pair pair_front pair_back min_cap cap_surface '
                          'invalid_geometry stop_radius stop_surface sensor_edge_gap').split(),r[:20])),
                      mechanical_radius=r[20:37][:m],
                      distortion=dict(zip(('integer_signed','integer_degrees','fine_signed','fine_degrees'),r[37:41])),
                      rays=dict(zip(('failed total min_forward_walk max_sag_residual max_aim_residual min_cos_inc '
                                     'min_cos_trans min_dz min_bulk_intensity max_aim_steps min_nonstop_margin '
                                     'margin_surface').split(),r[41:53])),
                      ray_heights=r[64:81][:m], radial_margin=r[81:98][:m],
                      independent_pass=bool(r[54]) if not pilot else None,
                      independent_pass_with_fine_distortion=bool(r[55]) if not pilot else None,
                      rays_and_wave_valid=bool(r[56]), max_delta_mtf=r[53] if not pilot and r[56] else None,
                      grid256=None,grid512=None)
        if not report['rays_and_wave_valid']:
            # A clipped or missing ray must never be dropped from a ranked pupil.
            return report
        report['grid256']=grid_report(a)
        report['grid256']['contrast_budget']=self.contrast(a)
        if not pilot:
            report['grid512']=grid_report(b)
            report['grid512']['contrast_budget']=self.contrast(b)
        if compare:
            report['comparisons']=[self.compare(f,a,b,pilot) for f in compare]
        return report


def grid_report(q):
    t=retrieve(q)
    it=iter(t[24:216])
    return dict(score=t[0], mtf_TS=t[1:9], min_mean_bulk_intensity=t[9],
                free_color_phase_score=t[10], amplitude_envelope_score=t[11],
                mean_bulk_intensity_FdC=t[12:24],
                diagnostics_axis_order='angle 0/10/20/30, line F/d/C, direction T/S',
                diagnostics=[dict(zip(('real','imag','abs','envelope','width','lag','chief','rays'),row))
                             for row in zip(*[it]*8)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('-o','--output',type=Path)
    p.add_argument('--export',type=Path,help='Convert KWp3 state, write only on independent dual-grid pass')
    p.add_argument('--fft-check',action='store_true',help='Also propagate 4N-padded PSF via FP64 cuFFT')
    p.add_argument('--compare',type=Path,action='append',help='Compare on device with archived judge / W5 / W6 report')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--pilot',action='store_true')
    mode.add_argument('--dense',action='store_true')
    opt=p.parse_args()
    if opt.output:
        check(not opt.output.exists(),'Output report already exists')
    payload=opt.src.read_bytes()
    data=json.loads(payload)
    converted='phys' in data
    engine=Engine(fft_check=opt.fft_check)
    if 'phys' in data:
        if opt.export:
            check(not opt.pilot and opt.export.name.endswith('.optiland.json') and not opt.export.exists(),
                  'Need new .optiland.json output and full audit for --export')
        name=opt.export.name.removesuffix('.optiland.json') if opt.export else opt.src.stem
        check(re.fullmatch(r'[A-Za-z0-9_.-]+', name),'Invalid lens name')
        encoded=engine.make_lens(data,name)
        data=json.loads(encoded)
    else:
        check(not opt.export,'--export takes KWp3 raw state only')
    result=engine.audit(data,opt.pilot,opt.dense,opt.compare)
    result['input']=str(opt.src)
    result['input_kind']='converted_state' if converted else 'disk_lens'
    result['lens_sha256']=hashlib.sha256(encoded if converted else payload).hexdigest()
    if opt.export:
        result['exported']=None
        if result['independent_pass_with_fine_distortion']:
            with opt.export.open('xb') as lens:
                lens.write(encoded)
            check(opt.export.read_bytes()==encoded,'On-disk lens data mismatch')
            result['exported']=str(opt.export)
            print('New independently checked candidate (official judge pending)',opt.export,flush=True)
        else:
            print('Independent GPU checks failed, candidate withheld',flush=True)
    g256=result['grid256'] or {}
    g512=result['grid512'] or {}
    summary=dict(input=str(opt.src), score256=g256.get('score'), score512=g512.get('score'),
                 independent_pass=result['independent_pass'], mechanics=result['mechanical'],
                 rays=result['rays'], distortion=result['distortion'],
                 Tmin256=g256.get('min_mean_bulk_intensity'),fft=result['cufft_crosscheck'],
                 budget256=g256.get('contrast_budget',{}).get('total'),comparisons=result.get('comparisons'))
    print(json.dumps(summary),flush=True)
    if not result['independent_pass']:
        result=json.loads(json.dumps(result),parse_constant=lambda _:None)
    text=json.dumps(result,indent=2,allow_nan=False)
    if opt.output:
        with opt.output.open('x') as out:
            out.write(text+'\n')
    else:
        print(text)


if __name__=='__main__':
    main()
