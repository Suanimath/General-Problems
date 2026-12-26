"""Blind optical audit of immutable selected designs. No optimization here."""
from physical_psf import *
from argparse import ArgumentParser
import numpy_dg,numpy_field

def digest(v):
    import json,hashlib
    return hashlib.sha256(json.dumps(v,allow_nan=False,sort_keys=True).encode()).hexdigest()
def angles(n):
    return np.unique(np.round(np.r_[np.linspace(0.,14.,n),9.8],10))
def picked(root,table):
    # immutable keys permit appending other finalists later
    for f in ('candidates.json','subset.json'):
        p=root/f
        orig=read(p)if p.exists()else {}
        for k,y in table.items():
            if k in orig:require(y==orig[k],'changed candidate '+k)
            orig[k]=y
        save(p,orig)

def signed(row):
    d=[]
    for t in row['data']:
        d.append([t['real'][0][j][0]for j in (0,2)])
    return np.min(d,axis=0)
def run_piece(root,name,fingerprint,func):
    dest=root/f'{name}.json'
    if dest.exists():
        t=read(dest);require(t['fingerprint']==fingerprint,'stale audit')
        return t['result']
    a=perf_counter();b=process_time()
    try:q=func()
    except ArithmeticError as ex:q=dict(issue=str(ex))
    save(dest,dict(result=q,fingerprint=fingerprint,cpu=process_time()-b,wall=perf_counter()-a))
    return read(dest)['result']

def psf_case(z,h,radius,scale,guard,write=None):
    # n and dx define the same spatial window in both quadrature tests.
    n=200*scale
    peaks=[];images=[]
    for nr,nt in [(72*scale,272*scale),(112*scale,448*scale)]:
        it,y=image_at(z,h,radius,nr=nr,nt=nt,n=n,guard=guard)
        peaks.append(it);images.append(np.sum(y,axis=0))
    a,b=images;hi=peaks[-1]
    discrepancy=float(np.sum(abs(b-a))/np.sum(b))
    mass=hi['poly']['energy']
    if write is not None:
        # Spatial preview only. Full integrals use the 0.5 um grid.
        crop=(b/(3.*hi['area_mean']))[n//2-100:n//2+100,n//2-100:n//2+100]
        preview=crop.reshape(100,2,100,2).sum(axis=(1,3)).astype(np.float32)
        np.savez_compressed(write,image=preview,pixel_um=1.,center=[49.75,49.75])
    return dict(coarse=peaks[0],fine=hi,L1=discrepancy,energy=mass,
               converged=bool(discrepancy<.005 and .96<=mass<1.001),scale=scale)
def one(root,label,y,guard,extras=True):
    loc=root/'audit'/label
    loc.mkdir(exist_ok=True,parents=True)
    fp=digest(y)
    source=read(root/'author'/(label+'.json'))
    require(abs(y['F']-source['F'])<1.e-9*max(1.,source['F']),'author replay')
    z,g=point(y);actual(z,g)
    def piece(key,fn):
        guard.tick(0,1)
        return run_piece(loc,key,fp,fn)
    out=dict(F=source['F'],terms=source['terms'],name=label,box=source['feasible_box'])
    npy=piece('numpy',lambda:numpy_dg.compare(y,source))
    out['independent_F_error']=npy.get('delta',None)
    a=piece('grid41',lambda:dense(z,g,y['f'],18,72,41))
    if 'issue' in a:
        out.update(issue=a['issue']);save(loc/'summary.json',out);return out
    out.update({k:a[k]for k in ('efl','epd','max_poly_um','avg_poly_um','max_distortion','max_lateral_um',
                    'min_gap','common_gap','min_forward','max_d_um','length_mm','sensor')})
    out['valid']=bool(source['feasible_box'] and source['terms']['dropped_x10']==0.
                       and a['min_gap']>0. and a['min_forward']>0. and 'issue'not in npy)
    out['common_valid']=bool(out['valid'] and a['common_gap']is not None and a['common_gap']>0.)
    independent=piece('numpy_field41',lambda:numpy_field.grid(y,41,18,72,guard=guard))
    if 'issue' in independent:
        out.update(independent_issue=independent['issue'],valid=False,common_valid=False)
    else:
        error=numpy_field.compare(independent,a)
        out.update(field_delta_um=error['max_poly_um'],max_field_error=max(error.values()))
    high=piece('grid81',lambda:dense(z,g,y['f'],24,96,81))
    if 'issue'not in high:
        out['refined_max_poly_um']=high['max_poly_um']
        out['refined_common_gap']=high['common_gap']
    q=piece('real21',lambda:real_check(z,angles(21),guard=guard))
    if 'issue' in q:out['real_issue']=q['issue']
    else:
        out.update(real_max_poly_um=q['max_rms'],real_min_gap=q['min_gap'],real_common_gap=q['common_gap'],
            real_min_forward=q['min_forward'],real_radius=q['radius'],real_projected_flux=q['min_projected_flux'],
            real_radius_ratio=q['max_radius'])
        out['real_valid']=bool(out['common_valid'] and q['min_gap']>0. and q['common_gap']is not None and
                  q['common_gap']>0. and q['min_forward']>0.)
    wa=piece('transfer21',lambda:across(z,angles(21),32,104,guard=guard))
    if 'issue' in wa:out['transfer_issue']=wa['issue']
    else:
        m=np.asarray(wa['worst_mtf']);d=np.asarray(wa['worst_d'])
        out.update(mtf50=m[0,0],mtf100=m[1,0],clip50=m[0,1],clip100=m[1,1],
                   min_input_flux=wa['min_flux'],worst_d50=d[0,0],worst_d100=d[1,0],
                   signed_d100=signed(wa)[1])
        which=set([0.,9.8,14.])
        mat=np.array([t['mtf']for t in wa['data']])[:,:,0]
        for k in range(4):which.add(wa['data'][np.argmin(mat[:,k])]['h'])
        fine=piece('transfer_check',lambda:across(z,sorted(which),48,160,guard=guard))
        if 'issue'not in fine:
            diffs=[abs(np.asarray(f['mtf'])-t['mtf'])for f in fine['data']for t in wa['data']if t['h']==f['h']]
            out['transfer_quadrature']=np.max(diffs,axis=(0,1))
    if extras:
        for code,radius in [('input',0.),('stop',q.get('radius'))]:
            if radius is None:continue
            vals=[]
            for h in [0.,9.8,14.]:
                key=f'psf_{code}_{h:g}'
                spread=out['max_poly_um'] if not radius else out['real_max_poly_um']
                scale=1 if spread<13. else 2
                if spread>70.:
                    out[code+'_psf_issue']='RMS exceeds PSF sampling plan'
                    break
                t=piece(key,lambda:psf_case(z,h,radius,scale,guard,loc/(key+'.npz')))
                if 'issue'in t:
                    out[code+'_psf_issue']=t['issue']
                    break
                vals.append(t)
            if len(vals)==3:
                ok=all(x['converged'] for x in vals)
                out[code+'_psf_converged']=ok
                out[code+'_psf_l1']=max(x['L1']for x in vals)
                out[code+'_psf_energy']=min(x['energy']for x in vals)
                if ok:
                    out[code+'_ee5']=min(x['fine']['poly']['ee'][1]for x in vals)
                    out[code+'_ee10']=min(x['fine']['poly']['ee'][2]for x in vals)
                    if not radius and 'issue'not in wa:
                        match=[]
                        for t in vals:
                            b=next(x for x in wa['data'] if x['h']==t['fine']['h'])
                            match.append(abs(np.asarray(t['fine']['poly']['mtf']).T.ravel()-np.asarray(b['mtf'])[:,0]))
                        out['transfer_psf_delta']=np.max(match)
    audit=[read(f) for f in loc.glob('*.json') if f.name!='summary.json']
    out['audit_cpu']=sum(x['cpu']for x in audit)
    out['audit_wall']=sum(x['wall']for x in audit)
    save(loc/'summary.json',out)
    return out
def main():
    ap=ArgumentParser();ap.add_argument('name')
    ap.add_argument('--only',nargs='+')
    ap.add_argument('--geometric-and-wave',action='store_true')
    a=ap.parse_args()
    root=DATA/a.name;guard=Guard(root/'audit')
    items=read(root/'candidates.json')
    for key,row in items.items():
        if a.only and key not in a.only:continue
        q=one(root,key,row,guard,not a.geometric_and_wave)
        print(key,{k:q.get(k) for k in ('F','max_poly_um','real_max_poly_um','mtf100','real_valid','stop_ee5','issue')},flush=True)
    guard.tick(len(items),len(items),True)
if __name__=='__main__':main()

