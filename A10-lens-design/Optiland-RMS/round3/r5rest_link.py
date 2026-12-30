"""Crosswalk only. A RESTORE value, resampled field score and challenge score differ."""
import sys, json, os
from pathlib import Path
import numpy as np
import q4_core as qc
sys.path.insert(0,'../../Optiland-Doublet')
sys.path.insert(0,'../../L04/restore50')
from audit import System,pupil
import verify
BASE=Path('../../L04/restore50')
OUT=Path('r5rest_runs')
OUT.mkdir(exist_ok=True)
REF=json.loads((BASE/'mac-partial/initial.json').read_text())
GLASS={1.64769:'SCHOTT:SF2',1.6935:'HOYA:LAC13',1.69892:'SCHOTT:N-SF15',
       1.713:'SCHOTT:N-LAK8',1.6779:'SCHOTT:N-LAK12'}
def canon(n):
    g=GLASS.get(round(n,6))
    if g is None:
        j=qc.catalogue[np.argmin(abs(qc.G[qc.catalogue,1]-n))]
    else:
        j=qc.names.index(g)
    k=qc.catalogue[np.flatnonzero((qc.G[qc.catalogue]==qc.G[j]).all(axis=1))[0]]
    return int(k),g
def as_mono(r):
    s=r['prescription']['surfaces']
    n={e['front_surface']:e['refractive_indices_FdC'][1] for e in r['geometry']['elements']}
    return np.array([[1/a['radius_mm'] if a['radius_mm'] else 0.,a['thickness_after_mm'],n.get(j,1.),a['clear_radius_mm']]
                     for j,a in enumerate(s)])
def three(row,mono=False,reinsert=False):
    x=np.array(row['lens'])
    surf=[];els=[];mapping=[]
    mat=np.eye(2)
    # Set the stop at the physical face with the most restrictive paraxial
    # entrance cone, as in the author's aperture_from_transfer_matrix.
    limit=np.inf;stop=None
    for j,(c,t,n,rad) in enumerate(x):
        if mat[0,0]>0 and limit>rad/mat[0,0]:
            stop=j;limit=rad/mat[0,0]
        prev=1 if j==0 else x[j-1,2]
        mat[1]-=c*(n-prev)*mat[0]
        mat[0]+=t/n*mat[1]
        if n>1.001:
            k,g=canon(n)
            mapping.append(dict(name=qc.names[k],known_tag=g,orig_d=n,d_error=qc.G[k,1]-n))
            els.append(dict(front_surface=j,refractive_indices_FdC=[n]*3 if mono else qc.G[k].tolist()))
        surf.append(dict(radius_mm=1/c if c!=0. else None,thickness_after_mm=t,clear_radius_mm=rad))
    if reinsert:
        assert row==REF
        # Original US03560079 stop plane 7.50 mm behind the fifth face.
        stop=5
        surf[4]['thickness_after_mm']-=8.78
        surf.insert(stop,dict(radius_mm=None,thickness_after_mm=8.78,clear_radius_mm=20.))
        for e in els:
            if e['front_surface']>=stop:e['front_surface']+=1
    q=dict(stop_surface=stop,stop_radius_mm=1.,surfaces=surf)
    r=dict(prescription=q,geometry=dict(elements=els))
    s=System(r)
    scale=49.500001/s.efl
    if scale<=0:raise ValueError('negative focal length')
    for e in surf:
        if e['radius_mm']:e['radius_mm']*=scale
        e['thickness_after_mm']*=scale
        e['clear_radius_mm']*=scale
    q['stop_radius_mm']=abs(s.stop[1][0])*49.500001/(2*4.07999995)
    return r,mapping,scale
def common(r,nr=16,nt=64):
    s=System(r)
    v,w=pupil(nr,nt)
    z=System(r);z.z[-1]+=1.
    flds=[]
    for t in (0,7,10,12,14):
        rs=[s.trace(t,k,v) for k in range(3)]
        x,rad,mn,tir,aim=map(np.stack,zip(*rs))
        u=np.stack([z.trace(t,k,v)[0] for k in range(3)])-x
        d=x-(x@w).mean(axis=0)[None,:,None]
        y=u-(u@w).mean(axis=0)[None,:,None]
        inner=lambda a,b:float((np.sum(a*b,axis=1)@w).mean()*1e6)
        flds.append(dict(angle=t,S=inner(d,d),b=inner(d,y),a=inner(y,y),
                         min_clear_mm=np.min(s.clear-rad.max(axis=0)),min_travel_mm=mn.min(),
                         min_cos2=tir.min(),aim=aim.max(),
                         distortion_d=float(x[1,1,0]/(s.efl*np.tan(np.deg2rad(t)))-1) if t else 0.))
    a,b,c=[sum(f[k] for f in flds)/len(flds) for k in ('a','b','S')]
    shift=-b/a
    bfd=s.z[-1]-s.z[-2]
    lo,hi=10-bfd,80-s.z[-1]
    bounded=np.clip(shift,lo,hi) if hi>=lo else None
    def score(d):return float(c+2*d*b+a*d*d)/625
    return dict(rings=nr,azimuths=nt,S_fixed=score(0.),S_focus=score(shift),shift_mm=shift,
                S_bounded=score(bounded) if bounded is not None else None,min_clear_mm=min(q['min_clear_mm'] for q in flds),
                BFD=bfd,track=s.z[-1],efl=s.efl,F_number=s.efl/s.epd,stop=s.idx,fields=flds)
def assess(row,reference=False):
    x=np.array(row['lens'])
    rec=dict(source_loss=row['loss'],analytic=verify.score(x,np.array(REF['lens'])),
             geom=verify.geometry(x),eligible_claim=False)
    paths=[('spherical_aperture_mono',True,False),('spherical_aperture_colour',False,False)]
    if reference:paths.append(('zmx_stop_colour',False,True))
    for key,mono,air in paths:
        try:
            r,mapping,scale=three(row,mono,air)
            rec[key]=dict(indices=mapping,scale=scale,coarse=common(r),dense=common(r,32,128))
        except ValueError as exc:
            rec[key]=dict(error=str(exc))
    return rec
def compare(run=None):
    if run is not None:
        data=qc.read(BASE/'new_repro/runs'/run/'archive.json')
        res={'pool':assess(data['pool'][0]),'history':assess(min(data['history'],key=lambda t:t['loss']))}
        tag='link_'+run
    else:
        res={'initial':assess(REF,True)}
        tag='link_initial'
        for key in ('f4n1','f4c','f4gAlt','f4n5'):
            r=qc.read('models/'+key+'.report.json')
            z=as_mono(r)
            rec=dict(original=r['score'],coarse=common(r),author_d=verify.score(z,np.array(REF['lens'])))
            assert abs(rec['coarse']['S_fixed']-r['score'])<5e-13
            res[key]=rec
    qc.save(OUT/(tag+'.json'),res)
    for k,row in res.items():
        if 'author_d' in row:print(k,row['original'],row['author_d']['loss'])
        else:
            print(k,row['source_loss'],row['geom'])
            for view,t in row.items():
                if isinstance(t,dict) and 'coarse' in t:
                    print(view,t['coarse']['S_fixed'],t['dense']['S_focus'],t['dense']['min_clear_mm'])
if __name__=='__main__':compare(*sys.argv[1:])
