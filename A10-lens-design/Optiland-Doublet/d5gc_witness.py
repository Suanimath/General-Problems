"""Replay exact conditional minimizers at finite aperture, with no search.

Each witness in d5gc_chrombound.json minimizes one proxy in a relaxation of
the mechanics. Replay both the same common image and one refitted image.
Do not promote a witness with missed constraints or clipping.
"""
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import sys,json,time
import audit
from d5gc_budget import decomposition,FIELDS
from d5gc_target import images,columns
from d5gc_chart import converter,frame,focus,key_data
from d5gc_chrombound import closure
from d5gc_match import check_runtime,save
import d5gc_meter as mt

def sampled(z,i):
    status,b=mt.call(z,i,10,16,64,full=True,fixed=True)
    d=dict(status=int(status))
    if status!=1:return d,None
    if not np.all(np.isfinite(b[:28])):return d,None
    d.update(score=float(b[26]),minimum=float(b[27]),eligible=bool(b[27]>=0.))
    sur=[dict(radius_mm=None,thickness_after_mm=0.,clear_radius_mm=6.25)]
    for j in range(4):
        sur.append(dict(radius_mm=1./b[j]if b[j]!=0. else None,
             thickness_after_mm=b[j+4],clear_radius_mm=b[12+j//2]))
    geom=dict(prescription=dict(surfaces=sur,stop_surface=0,stop_radius_mm=6.25),
          geometry=dict(elements=[dict(front_surface=1+2*j,refractive_indices_FdC=mt.G[i[j]])for j in range(2)]))
    obj=audit.System(geom)
    pu,w=audit.pupil(16,64)
    def where():return np.array([[obj.trace(a,k,pu)[0]for k in range(3)]for a in FIELDS])
    X=where();obj.z[-1]+=1.;V=where()-X
    vals=decomposition(X,V,w)
    assert abs(vals['score']-d['score'])<1.e-8
    d.update(total=vals['direct'],G=vals['G'],C=vals['C'])
    return d,(X,V,w)
def center(x,w):
    return x-((x@w).mean(1,keepdims=True))[...,None]
def dot(a,b,w):
    return np.sum((a*b)@w)*1.e6/3.
def sample(entry):
    key=entry['key'];recipe,axes,X,Y=closure(key)
    assert recipe==entry['recipe']
    datum=key_data(key)
    mats={k:np.array([[float(F(x))for x in r]for r in entry[k]])for k in ('G','C','paired_colour')}
    mats['total']=mats['G']+mats['C'];mats['chromatic']=mats['C']
    x0,v0,p0,w0,_,f=images(key,16,64)
    basis=columns(x0,v0,p0,f)
    reference=mats['total'][0,0];index=datum['i'];z0=datum['x']
    anchor,b=sampled(z0,index)
    assert anchor['eligible'] and abs(anchor['total']-reference)<1.e-7
    assert np.max(abs(b[0]-x0))<1.e-9
    # Each model optimizes the same one real detector coordinate, but using
    # different objectives. The exact witness is converted to binary64 here.
    rows=[]
    for kind,bound in entry['minima'].items():
        s,t=map(F,bound['witness'])
        den=axes[0](s,t)
        c=np.array([float(q(s,t)/den)for q in axes])
        m=mats[kind];dz=-(m[-1,:5]@c)/m[-1,-1]
        opt=np.r_[c,dz]
        value=opt@m@opt
        assert abs(value-bound['witness_value'])<1.e-7
        number=opt@mats['total']@opt
        proxy_images=np.einsum('i,ifkaq->fkaq',opt,basis)
        assert abs(decomposition(proxy_images,v0,w0)['direct']-number)<1.e-6
        z=converter(datum['f'],tuple(datum['frame']),np.array([float(X(s,t))]),np.array([float(Y(s,t))]),datum['L'][None])[0][0]
        z[6]=z0[6]+10.*dz
        a,b=sampled(z,index)
        note=dict(key=key,kind=kind,target=value,total_predicted=number,C_predicted=opt@mats['C']@opt,
           change=opt.tolist(),geometry=z.tolist(),direct=a)
        if b is not None:
            x,v,w=b
            actual=center(x,w);pred=center(proxy_images,w);diff=actual-pred;vc=center(v,w)
            shift=-dot(actual,vc,w)/dot(vc,vc,w);z[6]+=10.*shift
            d,_=sampled(z,index)
            gap=dot(diff,diff,w);mixed=2.*dot(pred,diff,w)
            note.update(error_energy=gap,cross_term=mixed,extra_defocus_mm=shift,refocused=d)
            assert abs(a['total']-number-gap-mixed)<1.e-6
            if 'total' in d:assert abs(d['total']-dot(actual+shift*vc,actual+shift*vc,w))<1.e-6
        print(key,kind,value,number,a,note.get('refocused'),flush=True)
        rows.append(note)
    return rows
def run(src='d5gc_chrombound',dst='d5gc_witness'):
    check_runtime();start=time.process_time()
    records=json.loads(Path('runs/'+src+'.json').read_bytes())
    if isinstance(records,dict):records=records['rows']
    rows=[sample(e)for e in records]
    save(Path('runs/'+dst+'.json'),dict(rows=rows,elapsed=time.process_time()-start))
if __name__=='__main__':run(*sys.argv[1:])
